from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from sitewatch.config import load_config
from sitewatch.detector import Detection, ScriptedDetector
from sitewatch.live import LiveSession, adapt_imgsz, live_imgsz
from sitewatch.pipeline import Pipeline


class QueueCapture:
    def __init__(self):
        self.frames = []
        self.pos = 0
        self.lock = threading.Lock()
        self.released = False

    def push(self, frame):
        with self.lock:
            self.frames.append(frame)

    def read(self):
        while not self.released:
            with self.lock:
                if self.pos < len(self.frames):
                    frame = self.frames[self.pos]
                    self.pos += 1
                    return True, frame
            time.sleep(0.01)
        return False, None

    def release(self):
        self.released = True


class SlowDetector(ScriptedDetector):
    def __init__(self, delay: float):
        super().__init__()
        self.delay = delay
        self.calls = 0

    def track(self, frame):
        self.calls += 1
        time.sleep(self.delay)
        return super().track(frame)


def test_live_imgsz_shrinks_when_analysis_is_slow():
    assert live_imgsz("cpu", 640) == 416
    assert live_imgsz("cuda:0", 640) == 640
    assert adapt_imgsz(640, 640, 4.0) == 480
    assert adapt_imgsz(320, 640, 4.0) == 320
    assert adapt_imgsz(480, 640, 0.8) == 512


def test_live_skips_frames_and_keeps_analysis_near_the_video():
    detector = SlowDetector(0.25)
    pipeline = Pipeline(load_config(), detector=detector, realtime=True, sound=False)
    capture = QueueCapture()
    session = LiveSession(capture, pipeline)
    session.start()
    frame = np.zeros((80, 120, 3), np.uint8)
    try:
        for _ in range(10):
            capture.push(frame.copy())
            time.sleep(0.04)
        time.sleep(0.7)
        view = session.snapshot()
        assert detector.calls < 10
        assert view.live is not None
        assert view.lag_s is None or view.lag_s <= 5.0
        if view.analyzed is not None:
            assert view.lag_s <= 5.0
    finally:
        session.stop()


def test_live_keeps_minimap_from_analysis():
    detector = ScriptedDetector()
    detector.set_frame(
        [
            Detection(1, "person", 0.95, np.array([20, 30, 48, 110], dtype=float)),
            Detection(2, "excavator", 0.95, np.array([30, 24, 110, 120], dtype=float)),
        ]
    )
    pipeline = Pipeline(load_config(), detector=detector, realtime=True, sound=False, overlay_heatmap=True)
    capture = QueueCapture()
    session = LiveSession(capture, pipeline)
    session.start()
    try:
        capture.push(np.zeros((140, 240, 3), np.uint8))
        view = None
        deadline = time.perf_counter() + 3
        while time.perf_counter() < deadline:
            view = session.snapshot()
            if view.minimap is not None and view.analyzed is not None:
                break
            time.sleep(0.05)
        assert view is not None and view.minimap is not None and view.analyzed is not None
    finally:
        session.stop()


def test_analysis_lag_is_visible_with_the_latest_frame():
    pipeline = Pipeline(load_config(), detector=ScriptedDetector(), realtime=True, sound=False)
    session = LiveSession(QueueCapture(), pipeline)
    now = time.perf_counter()
    session._latest = (now, np.zeros((8, 8, 3), np.uint8))
    session._analyzed = np.full((8, 8, 3), 40, np.uint8)
    session._analyzed_at = now - 1.2
    view = session.snapshot()
    assert view.analyzed is not None
    assert view.live is not None
    assert view.lag_s == pytest.approx(1.2, abs=0.05)
    assert view.waiting_analysis is False
