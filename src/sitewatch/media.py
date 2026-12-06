from __future__ import annotations

import os
import shutil
import time
import socket
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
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


def _even(value: int) -> int:
    value = max(2, int(value))
    return value - value % 2


class VideoSink:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp: Path | None = None
        self.target = self.path
        if not _ascii_path(self.path):
            self.tmp = Path(tempfile.gettempdir()) / f"sitewatch_{uuid.uuid4().hex}.mp4"
            self.target = self.tmp
        self.size = (_even(size[0]), _even(size[1]))
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self._sent = 0
        self._proc: subprocess.Popen | None = None
        self.writer = None
        self._closed = False
        ffmpeg = ffmpeg_executable()
        if ffmpeg:
            self._proc = _open_h264_writer(ffmpeg, self.target, fps, self.size)
        if self._proc is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(self.target), fourcc, float(fps), self.size)
            if not self.writer.isOpened():
                raise RuntimeError(f"영상을 저장할 수 없습니다: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        image = ensure_bgr(frame)
        if (image.shape[1], image.shape[0]) != self.size:
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        image = np.ascontiguousarray(image)
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(image.tobytes())
                self._sent += image.nbytes
                return
            except (BrokenPipeError, OSError):
                self._fall_back_to_mp4v()
        if self.writer is not None:
            self.writer.write(image)

    def _fall_back_to_mp4v(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if self._sent == 0 and self.target.exists():
            self.target.unlink()
        if self._sent:
            return
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.target), fourcc, self.fps, self.size)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        ok = True
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    ok = False
            try:
                code = self._proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                code = 1
            ok = ok and code == 0
        if self.writer is not None:
            self.writer.release()
        if self.tmp is None:
            return
        if not ok or not self.tmp.exists() or self.tmp.stat().st_size == 0:
            if self.tmp.exists():
                self.tmp.unlink()
            return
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


def _open_h264_writer(ffmpeg: str, target: Path, fps: float, size: tuple[int, int]) -> subprocess.Popen | None:
    width, height = size
    rate = f"{float(fps):.4f}".rstrip("0").rstrip(".")
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        rate or "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    try:
        return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None


def transcode_h264(path: str | Path, crf: int = 18) -> bool:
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
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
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


def finalize_browser_video(path: str | Path, crf: int = 18) -> str | None:
    """브라우저가 재생하는 H.264로 맞추고, 같은 이름을 다시 쓰지 않는다."""
    target = Path(path)
    if not target.exists() or target.stat().st_size < 32:
        return None
    if not _already_h264(target):
        transcode_h264(target, crf=crf)
    if not target.exists() or target.stat().st_size < 32 or not _already_h264(target):
        return None
    final = target.with_name(f"{target.stem}-{uuid.uuid4().hex[:8]}{target.suffix}")
    try:
        os.replace(target, final)
    except OSError:
        return str(target)
    return str(final)


def browser_video_path(path: str | Path) -> str:
    """한글 경로는 재생기가 열지 못하므로 영문 임시 파일로 복사한다."""
    target = Path(path)
    try:
        str(target).encode("ascii")
        return str(target)
    except UnicodeEncodeError:
        safe = Path(tempfile.gettempdir()) / f"sitewatch-play-{target.stat().st_mtime_ns}-{target.stat().st_size}.mp4"
        if not safe.exists():
            shutil.copy(target, safe)
        return str(safe)


class _FfmpegCapture:
    """유튜브 주소는 헤더가 없으면 OpenCV가 열지 못한다. ffmpeg로 프레임을 읽는다."""

    def __init__(self, url: str, headers: dict | None = None):
        ffmpeg = ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("영상을 열 수 없습니다: ffmpeg가 없습니다.")
        self.url = url
        self.headers = {str(key): str(value) for key, value in (headers or {}).items() if value}
        self.width, self.height = 640, 360
        self.fps = 4.0
        self._stderr: list[bytes] = []
        self._errors: list[str] = []
        self._stop = threading.Event()
        hls = _is_hls_playlist(url, self.headers)
        if hls:
            command = _ffmpeg_pipe_command(ffmpeg, self.width, self.height, self.fps)
            self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            threading.Thread(
                target=_pump_hls,
                args=(url, self.headers, self._proc.stdin, self._stop, self._errors),
                daemon=True,
            ).start()
        else:
            command = _ffmpeg_read_command(ffmpeg, url, self.headers, self.width, self.height, self.fps)
            self._proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._pending = None
        threading.Thread(target=_drain_stderr, args=(self._proc.stderr, self._stderr), daemon=True).start()
        self._frame_bytes = self.width * self.height * 3
        raw = _read_exact(self._proc.stdout, self._frame_bytes, timeout=25)
        if raw is None or len(raw) < self._frame_bytes:
            self.release()
            reason = _first_error(self._errors) or _stderr_text(self._stderr) or "재생 주소를 읽는 데 너무 오래 걸립니다."
            raise RuntimeError(f"영상을 열 수 없습니다: {reason}")
        self._pending = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()

    def read(self):
        if self._pending is not None:
            frame = self._pending
            self._pending = None
            return True, frame
        if self._proc.stdout is None:
            return False, None
        raw = _read_exact(self._proc.stdout, self._frame_bytes, timeout=8)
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
        self._stop.set()
        proc = self._proc
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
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


def _read_exact(pipe, size: int, timeout: float) -> bytes | None:
    box: dict = {}

    def worker() -> None:
        try:
            box["raw"] = pipe.read(size)
        except Exception as exc:
            box["err"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return None
    raw = box.get("raw")
    return raw if isinstance(raw, bytes) else None


def _ffmpeg_pipe_command(ffmpeg: str, width: int, height: int, fps: float) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-fflags",
        "nobuffer",
        "-probesize",
        "32768",
        "-analyzeduration",
        "0",
        "-f",
        "mpegts",
        "-i",
        "pipe:0",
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


def _ffmpeg_read_command(ffmpeg: str, url: str, headers: dict, width: int, height: int, fps: float) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-rw_timeout",
        "20000000",
        "-probesize",
        "32768",
        "-analyzeduration",
        "0",
        "-fflags",
        "nobuffer",
        "-live_start_index",
        "-1",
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


_DNS_LOCK = threading.Lock()


def _address_family(url: str) -> int:
    """재생 주소에 박힌 IP와 같은 쪽으로 붙어야 유튜브가 조각을 준다."""
    if "/ip/" not in url:
        return socket.AF_INET
    ip = urllib.parse.unquote(url.split("/ip/", 1)[1].split("/", 1)[0])
    return socket.AF_INET6 if ":" in ip else socket.AF_INET


@contextmanager
def _force_family(family: int):
    with _DNS_LOCK:
        original = socket.getaddrinfo

        def locked(host, port, _family=0, socktype=0, proto=0, flags=0):
            return original(host, port, family, socktype, proto, flags)

        socket.getaddrinfo = locked
        try:
            yield
        finally:
            socket.getaddrinfo = original


def _http_get(url: str, headers: dict, timeout: float = 15, limit: int = 8_000_000, family: int | None = None) -> bytes:
    request = urllib.request.Request(url, headers=headers)
    with _force_family(socket.AF_INET if family is None else family):
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(limit)


def _open_failure(exc: Exception) -> str:
    text = str(exc)
    blocked = ("403", "Forbidden", "No address associated", "Network is unreachable")
    if any(token in text for token in blocked):
        return "유튜브가 이 사이트 서버의 접속을 막아 영상을 받지 못했습니다."
    return text[:240]


def _is_hls_playlist(url: str, headers: dict) -> bool:
    try:
        body = _http_get(url, headers, timeout=12, limit=256, family=_address_family(url))
    except Exception as exc:
        raise RuntimeError(_open_failure(exc)) from exc
    return body.lstrip().startswith(b"#EXTM3U")


def _hls_targets(text: str, base: str) -> tuple[list[str], str | None]:
    """미디어 재생목록이면 조각 주소, 마스터 재생목록이면 360p에 가까운 변형 주소를 고른다."""
    if "#EXT-X-STREAM-INF" in text:
        best_url = None
        best_score = None
        height = None
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("#EXT-X-STREAM-INF"):
                height = None
                marker = "RESOLUTION="
                if marker in line:
                    resolution = line.split(marker, 1)[1].split(",", 1)[0]
                    if "x" in resolution:
                        height_text = resolution.split("x", 1)[1]
                        height = int(height_text) if height_text.isdigit() else None
            elif line and not line.startswith("#"):
                score = abs((height or 10000) - 360)
                if best_score is None or score < best_score:
                    best_score = score
                    best_url = urllib.parse.urljoin(base, line)
                height = None
        return [], best_url
    segments = [
        urllib.parse.urljoin(base, line.strip())
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return segments, None


def _pump_hls(url: str, headers: dict, stdin, stop: threading.Event, errors: list[str]) -> None:
    seen: set[str] = set()
    current = url
    family = _address_family(url)
    try:
        while not stop.is_set():
            body = _http_get(current, headers, family=family).decode("utf-8", "replace")
            segments, variant = _hls_targets(body, current)
            if variant:
                current = variant
                family = _address_family(variant)
                continue
            fresh = [item for item in segments if item not in seen]
            if not seen and len(fresh) > 1:
                fresh = fresh[-1:]
            for item in fresh:
                if stop.is_set():
                    break
                seen.add(item)
                stdin.write(_http_get(item, headers, family=family))
                stdin.flush()
            if not fresh and stop.wait(2):
                break
            elif fresh and stop.wait(1):
                break
    except Exception as exc:
        errors.append(_open_failure(exc))
    finally:
        try:
            stdin.close()
        except OSError:
            pass


def _first_error(errors: list[str]) -> str:
    return errors[0] if errors else ""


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


class _PreviewCapture:
    """영상 스트림이 막히면 유튜브 미리보기 이미지를 화면으로 쓴다."""

    def __init__(self, video_id: str):
        self.video_id = video_id
        self.fps = 0.2
        self._frame = self._fetch()
        self._fresh = self._frame is not None
        if self._frame is None:
            raise RuntimeError("방송 미리보기를 받지 못했습니다.")
        self.width = int(self._frame.shape[1])
        self.height = int(self._frame.shape[0])

    def _fetch(self):
        url = f"https://i.ytimg.com/vi/{self.video_id}/hqdefault_live.jpg?sqp={int(time.time())}"
        try:
            data = _http_get(url, {"User-Agent": "Mozilla/5.0"}, timeout=12, family=socket.AF_INET)
        except Exception:
            return None
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            return None
        return image

    def read(self):
        if self._fresh:
            self._fresh = False
            return True, self._frame.copy()
        time.sleep(8)
        fetched = self._fetch()
        if fetched is not None:
            self._frame = fetched
        return True, self._frame.copy()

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
        return None


def _preview_capture(url: str):
    from sitewatch.youtube import video_id

    found = video_id(url)
    if not found:
        return None
    try:
        return _PreviewCapture(found)
    except RuntimeError:
        return None


class Capture:
    def __init__(self, source, headers: dict | None = None):
        self.source = source
        self.headers = headers or {}
        self.tmp: Path | None = None
        self.preview = False
        self.cap = self._open(source)
        self.preview = isinstance(self.cap, _PreviewCapture)

    def _open(self, source):
        if _is_url(source) and ffmpeg_executable():
            try:
                return _FfmpegCapture(str(source), self.headers)
            except RuntimeError as exc:
                preview = _preview_capture(str(source))
                if preview is None:
                    raise exc
                return preview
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
        first_frame.used_preview = bool(getattr(capture, "preview", False))
        ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("첫 프레임을 읽지 못했습니다.")
    return ensure_bgr(frame)
