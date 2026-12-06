from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np


def _ascii_path(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def write_image(path: str | Path, image: np.ndarray) -> None:
    """한글 경로에서도 PNG/JPG를 저장한다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    extension = target.suffix if target.suffix else ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise RuntimeError(f"이미지를 저장할 수 없습니다: {target}")
    target.write_bytes(encoded.tobytes())


def read_image(path: str | Path) -> np.ndarray:
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"이미지를 읽지 못했습니다: {path}")
    return image


def ensure_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(frame)


class VideoSink:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp: Path | None = None
        target = self.path
        if not _ascii_path(self.path):
            self.tmp = Path(tempfile.gettempdir()) / f"sitewatch_{uuid.uuid4().hex}.mp4"
            target = self.tmp
        width, height = int(size[0]), int(size[1])
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(target), fourcc, float(fps), (width, height))
        self._closed = False
        if not self.writer.isOpened():
            raise RuntimeError(f"영상을 저장할 수 없습니다: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(ensure_bgr(frame))

    def close(self) -> None:
        if self._closed:
            return
        self.writer.release()
        self._closed = True
        if self.tmp is not None:
            if self.path.exists():
                self.path.unlink()
            shutil.move(str(self.tmp), str(self.path))

    def __enter__(self) -> VideoSink:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def ffmpeg_executable() -> str | None:
    """시스템 ffmpeg가 없으면 함께 설치한 실행 파일을 쓴다."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        return None
    try:
        return get_ffmpeg_exe()
    except RuntimeError:
        return None


def _already_h264(path: Path) -> bool:
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(2_000_000)
        tail = b""
        if size > 2_000_000:
            handle.seek(max(0, size - 2_000_000))
            tail = handle.read()
    sample = head + tail
    return b"avc1" in sample or b"avcC" in sample


def transcode_h264(path: str | Path, crf: int | None = None) -> bool:
    """브라우저에서 재생되도록 mp4v 영상을 H.264로 다시 담는다."""
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        return False
    target = Path(path)
    if not target.exists() or target.stat().st_size == 0:
        return False
    if _already_h264(target):
        return True
    source = target
    copied = None
    if not _ascii_path(target):
        copied = Path(tempfile.gettempdir()) / f"sitewatch_{uuid.uuid4().hex}.mp4"
        shutil.copy(target, copied)
        source = copied
    temporary = Path(tempfile.gettempdir()) / f"sitewatch_{uuid.uuid4().hex}.h264.mp4"
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-movflags",
        "+faststart",
    ]
    if crf is not None:
        command.extend(["-crf", str(int(crf)), "-tune", "animation"])
    command.append(str(temporary))
    try:
        result = subprocess.run(command, capture_output=True, check=False)
    except OSError:
        result = None
    if copied is not None and copied.exists():
        copied.unlink()
    if result is None or result.returncode != 0 or not temporary.exists() or temporary.stat().st_size == 0:
        if temporary.exists():
            temporary.unlink()
        return False
    try:
        os.replace(temporary, target)
    except OSError:
        try:
            if target.exists():
                target.unlink()
            shutil.move(str(temporary), str(target))
        except OSError:
            if temporary.exists():
                temporary.unlink()
            return False
    return True


class _FfmpegCapture:
    """유튜브 주소는 헤더가 없으면 OpenCV가 열지 못한다. ffmpeg로 프레임을 읽는다."""

    def __init__(self, url: str, headers: dict | None = None):
        ffmpeg = ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("영상을 열 수 없습니다: ffmpeg가 없습니다.")
        self.url = url
        self.headers = {str(key): str(value) for key, value in (headers or {}).items() if value}
        self.width, self.height = _stream_size(ffmpeg, url, self.headers)
        self.fps = 8.0
        self._stderr: list[bytes] = []
        command = _ffmpeg_read_command(ffmpeg, url, self.headers, self.width, self.height, self.fps)
        self._proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._pending = None
        threading.Thread(target=_drain_stderr, args=(self._proc.stderr, self._stderr), daemon=True).start()
        self._frame_bytes = self.width * self.height * 3
        ok, frame = self.read()
        if not ok or frame is None:
            reason = _stderr_text(self._stderr) or "재생 주소를 읽지 못했습니다."
            self.release()
            raise RuntimeError(f"영상을 열 수 없습니다: {reason}")
        self._pending = frame

    def read(self):
        if self._pending is not None:
            frame = self._pending
            self._pending = None
            return True, frame
        if self._proc.stdout is None:
            return False, None
        raw = self._proc.stdout.read(self._frame_bytes)
        if raw is None or len(raw) < self._frame_bytes:
            return False, None
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
        return True, frame

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        return 0

    def release(self) -> None:
        proc = self._proc
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        if proc.stdout is not None:
            proc.stdout.close()


def _is_url(source) -> bool:
    text = str(source)
    return text.startswith("http://") or text.startswith("https://")


def _header_args(headers: dict) -> list[str]:
    user_agent = headers.get("User-Agent") or "Mozilla/5.0"
    lines = "".join(f"{key}: {value}\r\n" for key, value in headers.items() if key.lower() != "user-agent")
    args = ["-user_agent", user_agent]
    if lines:
        args.extend(["-headers", lines])
    return args


def _stream_size(ffmpeg: str, url: str, headers: dict) -> tuple[int, int]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        command = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
            *_header_args(headers),
            url,
        ]
        try:
            result = subprocess.run(command, capture_output=True, check=False, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            result = None
        if result is not None and result.returncode == 0:
            text = result.stdout.decode("utf-8", "replace").strip().splitlines()
            if text and "x" in text[0]:
                width_text, height_text = text[0].split("x", 1)
                if width_text.isdigit() and height_text.isdigit():
                    return _fit_size(int(width_text), int(height_text))
    return 960, 540


def _fit_size(width: int, height: int, max_width: int = 960) -> tuple[int, int]:
    width = max(2, int(width))
    height = max(2, int(height))
    if width > max_width:
        height = max(2, int(round(height * max_width / width)))
        width = max_width
    return width - width % 2, height - height % 2


def _ffmpeg_read_command(ffmpeg: str, url: str, headers: dict, width: int, height: int, fps: float) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "5",
        *_header_args(headers),
        "-i",
        url,
        "-an",
        "-sn",
        "-vf",
        f"scale={width}:{height}",
        "-r",
        str(fps),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]


def _drain_stderr(pipe, bucket: list[bytes]) -> None:
    try:
        while True:
            line = pipe.readline()
            if not line:
                break
            bucket.append(line)
            if len(bucket) > 20:
                del bucket[:-20]
    except Exception:
        return


def _stderr_text(lines: list[bytes]) -> str:
    text = b"".join(lines).decode("utf-8", "replace").strip()
    if not text:
        return ""
    return text.splitlines()[-1][:240]


class Capture:
    def __init__(self, source, headers: dict | None = None):
        self.source = source
        self.headers = headers or {}
        self.tmp: Path | None = None
        self.cap = self._open(source)

    def _open(self, source):
        if _is_url(source) and ffmpeg_executable():
            return _FfmpegCapture(str(source), self.headers)
        if isinstance(source, int):
            capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(source)
            if not capture.isOpened():
                raise RuntimeError(f"카메라를 열 수 없습니다: {source}")
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture

        path = Path(str(source))
        capture = cv2.VideoCapture(str(source))
        if capture.isOpened():
            if str(source).startswith(("http://", "https://")):
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture
        capture.release()
        if path.exists() and not _ascii_path(path):
            self.tmp = Path(tempfile.gettempdir()) / f"sitewatch_in_{uuid.uuid4().hex}{path.suffix or '.mp4'}"
            shutil.copy(path, self.tmp)
            capture = cv2.VideoCapture(str(self.tmp))
            if capture.isOpened():
                return capture
            capture.release()
        raise RuntimeError(f"영상을 열 수 없습니다: {source}")

    def read(self):
        return self.cap.read()

    def get(self, prop):
        return self.cap.get(prop)

    def release(self) -> None:
        self.cap.release()
        if self.tmp is not None and self.tmp.exists():
            self.tmp.unlink()
            self.tmp = None

    def __enter__(self) -> Capture:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def parse_source(value):
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return text


def first_frame(source, headers: dict | None = None) -> np.ndarray:
    with Capture(parse_source(source), headers=headers) as capture:
        ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("첫 프레임을 읽지 못했습니다.")
    return ensure_bgr(frame)
