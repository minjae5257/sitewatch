from __future__ import annotations

import atexit
import hashlib
import math
import queue
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path

_CLIP_DIR = Path(__file__).resolve().parents[2] / "runs" / "voice-clips"

_FILE_LOOP = r"""
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding $false
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = 0
foreach ($voice in $synth.GetInstalledVoices()) {
  $info = $voice.VoiceInfo
  if ($info.Culture.Name -like 'ko*') {
    $synth.SelectVoice($info.Name)
    break
  }
}
while ($true) {
  $line = [Console]::In.ReadLine()
  if ($null -eq $line -or $line -eq '##quit') { break }
  $tab = $line.IndexOf([char]9)
  if ($tab -lt 1) { [Console]::Out.WriteLine('err'); [Console]::Out.Flush(); continue }
  $path = $line.Substring(0, $tab)
  $text = $line.Substring($tab + 1)
  try {
    $synth.SetOutputToWaveFile($path)
    $synth.Speak($text)
    $synth.SetOutputToNull()
    [Console]::Out.WriteLine('ok')
  } catch {
    try { $synth.SetOutputToNull() } catch {}
    [Console]::Out.WriteLine('err')
  }
  [Console]::Out.Flush()
}
"""

_bus = None
_bus_lock = threading.Lock()


def alert_phrase(event: dict) -> str:
    """위험 경보 한 줄을 한국어로 읽기 좋은 문장으로 만든다."""
    grade = str(event.get("등급") or "위험")
    if grade == "critical":
        grade = "위험"
    elif grade == "warning":
        grade = "경고"
    machine = str(event.get("장비") or "중장비")
    parts = [grade, machine]
    distance = event.get("거리_m")
    if _finite(distance):
        parts.append(f"간격 {_meters(float(distance))}")
    reason = str(event.get("이유") or "").strip()
    if reason:
        parts.append(reason)
    return ", ".join(parts)


def spoken_alerts(rows: list[dict]) -> list[str]:
    """저장된 경보 중 위험을 먼저, 없으면 경고를 최대 8줄 고른다."""
    critical = [alert_phrase(row) for row in rows if str(row.get("등급") or "") in ("위험", "critical")]
    warning = [alert_phrase(row) for row in rows if str(row.get("등급") or "") in ("경고", "warning")]
    return (critical or warning)[:8]


def queue_clip(kind: str, phrase: str) -> None:
    voice_bus().add(kind, phrase)


def play_event(event: dict) -> None:
    grade = str(event.get("등급") or "")
    if grade in ("위험", "critical"):
        queue_clip("critical", alert_phrase(event))
    elif grade in ("경고", "warning"):
        queue_clip("warning", "")


def play_phrases(phrases: list[str]) -> None:
    pending = False
    for phrase in phrases:
        text = " ".join(str(phrase).split())
        if text:
            queue_clip("say", text)
            pending = True
    if pending:
        wait_voice(20)


def warm_voice() -> None:
    voice_bus().warm()


def stop_voice() -> None:
    current = _bus
    if current is not None:
        current.stop()


def drain_voice_files() -> list[Path]:
    current = _bus
    if current is None:
        return []
    return current.drain()


def wait_voice(timeout: float) -> None:
    current = _bus
    if current is not None:
        current.wait(timeout)


def replay_clips(rows: list[dict]) -> list[tuple[float, Path]]:
    """영상 시각에 맞춰 다시 재생할 경보 파일이다. 경고는 짧은 소리, 위험은 소리 뒤에 한국어다."""
    timed = []
    for row in rows or []:
        moment = row.get("시각_초")
        if _finite(moment):
            timed.append((float(moment), row))
    if not timed:
        return []
    bus = voice_bus()
    clips: list[tuple[float, Path]] = []
    for moment, row in timed:
        grade = str(row.get("등급") or "")
        if grade in ("경고", "warning"):
            clips.append((moment, bus.warning_path()))
        elif grade in ("위험", "critical"):
            clips.append((moment, bus.alarm_path()))
            spoken = bus.cached_phrase(alert_phrase(row))
            if spoken is not None:
                clips.append((moment, spoken))
    clips.sort(key=lambda item: item[0])
    return clips


def voice_bus():
    global _bus
    with _bus_lock:
        if _bus is None:
            _bus = _VoiceBus()
            atexit.register(_bus.close)
        return _bus


class _VoiceBus:
    def __init__(self) -> None:
        self._dir = _CLIP_DIR
        self._dir.mkdir(parents=True, exist_ok=True)
        self._warning = self._dir / "warning.wav"
        self._alarm = self._dir / "alarm.wav"
        _write_tone(self._warning, 880, 120, repeats=1)
        _write_tone(self._alarm, 1320, 150, repeats=2, gap_ms=70)
        self._jobs: queue.Queue = queue.Queue()
        self._ready: list[Path] = []
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._gen = 0
        self._pending = 0
        self._proc: subprocess.Popen | None = None
        self._write_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="sitewatch-voice", daemon=True)
        self._thread.start()

    def add(self, kind: str, phrase: str) -> None:
        text = " ".join(str(phrase).split())
        with self._cv:
            if kind == "warning":
                self._ready.append(self._warning)
                self._cv.notify_all()
                return
            if kind == "critical":
                self._ready.append(self._alarm)
                self._pending += 1
                self._jobs.put((self._gen, text))
                self._cv.notify_all()
                return
            if kind == "say" and text:
                self._pending += 1
                self._jobs.put((self._gen, text))
                self._cv.notify_all()

    def drain(self) -> list[Path]:
        with self._cv:
            items = self._ready
            self._ready = []
            return list(items)

    def wait(self, timeout: float) -> None:
        deadline = time.time() + max(0.0, timeout)
        with self._cv:
            while self._pending > 0 and time.time() < deadline:
                self._cv.wait(timeout=0.1)

    def warning_path(self) -> Path:
        return self._warning

    def alarm_path(self) -> Path:
        return self._alarm

    def cached_phrase(self, phrase: str) -> Path | None:
        text = " ".join(str(phrase).split())
        if not text:
            return None
        path = self._phrase_path(text)
        if path.exists() and path.stat().st_size > 44:
            return path
        if self._speak_file(path, text) and path.exists() and path.stat().st_size > 44:
            return path
        return None

    def warm(self) -> None:
        self._ensure()

    def stop(self) -> None:
        with self._cv:
            self._gen += 1
            self._pending = 0
            self._ready = []
            self._cv.notify_all()
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        self.stop()
        proc = self._proc
        self._proc = None
        if proc is None or proc.stdin is None:
            return
        try:
            proc.stdin.write("##quit\n".encode("utf-8"))
            proc.stdin.flush()
        except Exception:
            pass

    def _run(self) -> None:
        while True:
            gen, phrase = self._jobs.get()
            path = self._phrase_path(phrase) if phrase else self._dir / f"phrase-{gen}-{time.time_ns()}.wav"
            ok = bool(phrase) and path.exists() and path.stat().st_size > 44
            if phrase and not ok:
                ok = self._speak_file(path, phrase)
            with self._cv:
                if gen == self._gen and ok and path.exists() and path.stat().st_size > 44:
                    self._ready.append(path)
                if gen == self._gen and self._pending > 0:
                    self._pending -= 1
                self._cv.notify_all()

    def _speak_file(self, path: Path, phrase: str) -> bool:
        proc = self._ensure()
        if proc is None or proc.stdin is None or proc.stdout is None:
            return False
        line = f"{path}\t{phrase}\n".encode("utf-8")
        try:
            with self._write_lock:
                proc.stdin.write(line)
                proc.stdin.flush()
                answer = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        except Exception:
            self._close_proc()
            return False
        return answer == "ok" and path.exists()

    def _ensure(self) -> subprocess.Popen | None:
        with self._write_lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc
            log_path = self._dir / "synth.log"
            try:
                log_handle = open(log_path, "ab")
                self._proc = subprocess.Popen(
                    ["powershell", "-NoProfile", "-STA", "-Command", _FILE_LOOP],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log_handle,
                )
            except Exception:
                self._proc = None
            return self._proc

    def _phrase_path(self, phrase: str) -> Path:
        digest = hashlib.sha1(" ".join(phrase.split()).encode("utf-8")).hexdigest()[:16]
        return self._dir / f"line-{digest}.wav"

    def _close_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass


def _finite(value) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and abs(number) != float("inf")


def _meters(number: float) -> str:
    if abs(number - round(number)) < 0.05:
        return f"{int(round(number))}미터"
    return f"{number:.1f}미터"


def _write_tone(path: Path, frequency: int, duration_ms: int, repeats: int = 1, gap_ms: int = 80) -> None:
    rate = 44100
    frames = bytearray()

    def add_tone(ms: int) -> None:
        count = int(rate * ms / 1000)
        fade = max(1, int(rate * 0.008))
        for index in range(count):
            envelope = 1.0
            if index < fade:
                envelope = index / fade
            elif index > count - fade:
                envelope = max(0.0, (count - index) / fade)
            sample = int(32767 * 0.45 * envelope * math.sin(2 * math.pi * frequency * index / rate))
            frames.extend(struct.pack("<hh", sample, sample))

    def add_silence(ms: int) -> None:
        frames.extend(b"\x00\x00" * (int(rate * ms / 1000) * 2))

    for index in range(repeats):
        add_tone(duration_ms)
        if index + 1 < repeats:
            add_silence(gap_ms)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)
