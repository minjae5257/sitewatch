from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_ANALYSIS_LAG_S = 5.0


@dataclass
class LiveView:
    live: np.ndarray | None = None
    analyzed: np.ndarray | None = None
    minimap: np.ndarray | None = None
    level: str = "safe"
    lag_s: float | None = None
    infer_s: float | None = None
    alerts: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    error: str | None = None
    waiting_video: bool = False
    waiting_analysis: bool = False


def live_imgsz(device: str, configured: int) -> int:
    """실시간은 한 장 분석이 5초를 넘지 않도록 CPU에서 입력 크기를 낮춘다."""
    configured = int(configured)
    if str(device).startswith("cuda"):
        return configured
    return min(configured, 416)


def adapt_imgsz(current: int, configured: int, elapsed: float) -> int:
    current = int(current)
    configured = int(configured)
    if elapsed > 3.5 and current > 320:
        reduced = max(320, (int(current * 0.75) // 32) * 32)
        return reduced
    if elapsed < 1.2 and current < configured:
        return min(configured, current + 32)
    return current


class LiveSession:
    """영상은 최신 프레임만 남기고, 분석은 그 화면을 5초 안에 따라간다."""

    def __init__(self, capture, pipeline, max_lag_s: float = MAX_ANALYSIS_LAG_S, output_dir=None, fps: float = 4.0):
        self.capture = capture
        self.pipeline = pipeline
        self.max_lag_s = float(max_lag_s)
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.fps = float(fps) if fps and fps > 0 else 4.0
        self._events: list[dict] = []
        self._levels: list[str] = []
        self._frames = 0
        self._sink = None
        self._map_sink = None
        self._summary: dict | None = None
        self._lock = threading.Lock()
        self._latest: tuple[float, np.ndarray] | None = None
        self._analyzed: np.ndarray | None = None
        self._analyzed_at: float | None = None
        self._minimap: np.ndarray | None = None
        self._last_token: float | None = None
        self._alerts: list = []
        self._gaps: list[str] = []
        self._level = "safe"
        self._infer_s: float | None = None
        self._error: str | None = None
        self._running = False
        self._reader: threading.Thread | None = None
        self._analyzer: threading.Thread | None = None
        self.analyzed_count = 0
        self._t0 = time.perf_counter()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, name="sitewatch-read", daemon=True)
        self._analyzer = threading.Thread(target=self._analyze_loop, name="sitewatch-analyze", daemon=True)
        self._reader.start()
        self._analyzer.start()

    def stop(self) -> None:
        self._running = False
        self.capture.release()
        if self._reader is not None:
            self._reader.join(timeout=2.0)
        if self._analyzer is not None:
            self._analyzer.join(timeout=2.0)

    def snapshot(self) -> LiveView:
        with self._lock:
            latest = None if self._latest is None else (self._latest[0], self._latest[1].copy())
            analyzed = None if self._analyzed is None else self._analyzed.copy()
            analyzed_at = self._analyzed_at
            minimap = None if self._minimap is None else self._minimap.copy()
            alerts = list(self._alerts)
            gaps = list(self._gaps)
            self._alerts.clear()
            error = self._error
            level = self._level
            infer_s = self._infer_s

        if error:
            return LiveView(error=error, level=level)
        if latest is None:
            return LiveView(waiting_video=True, level=level, infer_s=infer_s)

        now, live = latest
        lag = None if analyzed_at is None else max(0.0, now - analyzed_at)
        return LiveView(
            live=live,
            analyzed=analyzed,
            minimap=minimap,
            level=level,
            lag_s=lag,
            infer_s=infer_s,
            alerts=alerts,
            gaps=gaps,
            waiting_analysis=analyzed is None,
        )

    def _read_loop(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                if not self._running:
                    return
                failures += 1
                if failures >= 30:
                    with self._lock:
                        self._error = "프레임을 읽지 못했습니다. 방송이 끝났거나 주소가 만료되었을 수 있습니다."
                    self._running = False
                    return
                time.sleep(0.05)
                continue
            failures = 0
            with self._lock:
                self._latest = (time.perf_counter(), frame.copy())

    def _analyze_loop(self) -> None:
        while self._running:
            with self._lock:
                latest = self._latest
            if latest is None:
                time.sleep(0.02)
                continue
            token, frame = latest
            if token == self._last_token:
                time.sleep(0.02)
                continue
            age = time.perf_counter() - token
            if age > self.max_lag_s:
                self._last_token = token
                continue
            started = time.perf_counter()
            try:
                result = self.pipeline.process(frame.copy(), started - self._t0)
            except Exception as exc:
                with self._lock:
                    self._error = f"분석을 끝내지 못했습니다: {exc}"
                self._running = False
                return
            elapsed = time.perf_counter() - started
            self._tune(elapsed)
            self._record(result)
            with self._lock:
                self._last_token = token
                self.analyzed_count += 1
                self._infer_s = elapsed
                self._analyzed = result.frame
                self._analyzed_at = token
                self._minimap = None if result.minimap is None else result.minimap.copy()
                self._level = result.level
                self._gaps = list(result.gaps)
                self._alerts.extend(result.new_alerts)

    def _record(self, result) -> None:
        if self.output_dir is None:
            return
        from sitewatch.media import VideoSink

        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self._sink is None:
            self._sink = VideoSink(self.output_dir / "annotated.mp4", self.fps, (result.frame.shape[1], result.frame.shape[0]))
        self._sink.write(result.frame)
        if result.minimap is not None:
            if self._map_sink is None:
                self._map_sink = VideoSink(
                    self.output_dir / "minimap.mp4",
                    self.fps,
                    (result.minimap.shape[1], result.minimap.shape[0]),
                )
            self._map_sink.write(result.minimap)
        self._events.extend(result.new_events)
        self._levels.append(result.level)
        self._frames += 1

    def report(self) -> dict | None:
        """분석을 멈춘 뒤 평면도, 해설, 다운로드 파일을 만든다."""
        if self._summary is not None:
            return self._summary
        if self.output_dir is None or self._frames <= 0:
            return None
        if self._sink is not None:
            self._sink.close()
        if self._map_sink is not None:
            self._map_sink.close()
        from sitewatch.media import transcode_h264
        from sitewatch.pipeline import _write_report

        video_path = self.output_dir / "annotated.mp4"
        if video_path.exists():
            transcode_h264(video_path)
        map_path = self.output_dir / "minimap.mp4"
        if map_path.exists():
            transcode_h264(map_path, crf=16)
        calibration = self.pipeline.calibration
        if calibration is not None:
            from sitewatch.geometry import save_calibration

            save_calibration(calibration, self.output_dir / "calibration.json")
        self._summary = _write_report(
            self.output_dir,
            self.pipeline,
            self._events,
            self._levels,
            calibration,
            self._frames,
        )
        return self._summary

    def _tune(self, elapsed: float) -> None:
        detector = getattr(self.pipeline, "detector", None)
        if detector is None or not hasattr(detector, "imgsz"):
            return
        configured = int(self.pipeline.config.get("model", {}).get("imgsz", detector.imgsz))
        detector.imgsz = adapt_imgsz(detector.imgsz, configured, elapsed)
