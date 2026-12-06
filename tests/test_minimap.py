from __future__ import annotations

from pathlib import Path

import numpy as np

from sitewatch.config import load_config
from sitewatch.detector import Detection, ScriptedDetector
from sitewatch.geometry import calibration_homography, calibration_scale
from sitewatch.pipeline import Pipeline, run_frames


def test_minimap_shows_feet_on_the_floor():
    calibration = calibration_homography([[20, 20], [180, 20], [180, 100], [20, 100]], 8, 4)
    detector = ScriptedDetector()
    detector.set_frame(
        [
            Detection(1, "person", 1.0, np.array([40, 30, 60, 90], dtype=float)),
            Detection(2, "excavator", 1.0, np.array([90, 40, 150, 100], dtype=float)),
        ]
    )
    pipeline = Pipeline(load_config(), calibration=calibration, detector=detector, sound=False)
    frame = np.zeros((120, 200, 3), np.uint8)
    result = pipeline.process(frame, 0.0)
    assert result.minimap is not None
    assert result.minimap.shape[0] >= 160 and result.minimap.shape[1] >= 160
    assert result.minimap.shape[0] % 2 == 0 and result.minimap.shape[1] % 2 == 0
    assert float(result.minimap.std()) > 1.0

    detector.set_frame([])
    later = pipeline.process(frame, 1.0)
    assert later.minimap is not None
    assert later.minimap.shape == result.minimap.shape


def test_minimap_video_moves_with_the_frames(tmp_path):
    calibration = calibration_homography([[20, 20], [180, 20], [180, 100], [20, 100]], 8, 4)
    detector = ScriptedDetector()
    pipeline = Pipeline(load_config(), calibration=calibration, detector=detector, sound=False)

    def frames():
        for index in range(4):
            shift = index * 25
            detector.set_frame(
                [
                    Detection(1, "person", 1.0, np.array([30 + shift, 24, 52 + shift, 96], dtype=float)),
                    Detection(2, "excavator", 1.0, np.array([90 + shift, 30, 150 + shift, 100], dtype=float)),
                ]
            )
            yield np.zeros((120, 200, 3), np.uint8)

    summary = run_frames(frames(), 8, pipeline, tmp_path / "map", total=4, calibration=calibration)
    video = Path(summary["minimap_video"])
    assert video.exists()
    assert b"avc1" in video.read_bytes()
    assert summary["frames"] == 4


def test_scale_and_uncalibrated_frames_still_draw_a_plan():
    frame = np.zeros((120, 200, 3), np.uint8)
    people = [
        Detection(1, "person", 1.0, np.array([40, 30, 60, 90], dtype=float)),
        Detection(2, "excavator", 1.0, np.array([90, 40, 150, 100], dtype=float)),
    ]
    scale = calibration_scale([30, 80], [130, 80], 4.0)
    detector = ScriptedDetector()
    detector.set_frame(people)
    scaled = Pipeline(load_config(), calibration=scale, detector=detector, sound=False).process(frame, 0.0)
    assert scaled.minimap is not None
    assert float(scaled.minimap.std()) > 1.0

    detector = ScriptedDetector()
    detector.set_frame(people)
    plain = Pipeline(load_config(), calibration=None, detector=detector, sound=False).process(frame, 0.0)
    assert plain.minimap is not None
    assert plain.minimap.shape[0] >= 160 and plain.minimap.shape[1] >= 160
    assert float(plain.minimap.std()) > 1.0
