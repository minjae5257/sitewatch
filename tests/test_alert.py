import numpy as np

from sitewatch.alert import build_danger_alert


def test_alert_marks_only_when_a_warning_exists():
    risk = np.zeros((80, 120), np.float32)
    risk[30:55, 40:80] = 8.0
    quiet = build_danger_alert(risk, [])
    assert quiet.image is None
    assert "없습니다" in quiet.headline
    assert quiet.lines == []

    event = {
        "시각_초": 4.2,
        "등급": "위험",
        "근로자ID": 3,
        "장비": "덤프트럭",
        "거리_m": 2.4,
        "충돌예상_초": 1.1,
        "진입예상_초": None,
        "이유": "위험반경 안",
    }
    plan = build_danger_alert(risk, [event])
    assert plan.image is not None
    assert plan.image.shape[:2] == risk.shape
    assert plan.headline == "위험 경보가 있습니다."
    assert "덤프트럭" in plan.lines[0]
    assert "2.4m" in plan.lines[0]
    assert "보행" not in plan.reading
    assert int(plan.image[:, :, 2].max()) > 200


def test_alert_without_overlap_stays_text_only():
    event = {
        "시각_초": 1.0,
        "등급": "경고",
        "근로자ID": 1,
        "장비": "굴착기",
        "거리_m": 6.0,
        "충돌예상_초": None,
        "진입예상_초": None,
        "이유": "정지거리 범위 안",
    }
    plan = build_danger_alert(np.zeros((60, 90), np.float32), [event])
    assert plan.image is None
    assert plan.headline == "경고 경보가 있습니다."
    assert "굴착기" in plan.lines[0]
    assert "보행로" not in plan.limit
    assert "추천" not in plan.reading
