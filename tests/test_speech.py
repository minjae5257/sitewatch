from sitewatch.speech import alert_phrase, play_event, replay_clips, spoken_alerts


def test_alert_phrase_is_korean():
    phrase = alert_phrase(
        {
            "등급": "위험",
            "장비": "덤프트럭",
            "거리_m": 2.4,
            "이유": "위험반경 안",
        }
    )
    assert phrase == "위험, 덤프트럭, 간격 2.4미터, 위험반경 안"


def test_warning_is_a_tone_and_critical_is_spoken(monkeypatch):
    calls = []
    monkeypatch.setattr("sitewatch.speech.queue_clip", lambda kind, phrase: calls.append((kind, phrase)))
    play_event({"등급": "경고", "장비": "굴착기", "거리_m": 6, "이유": "정지거리 범위 안"})
    play_event({"등급": "위험", "장비": "덤프트럭", "거리_m": 2, "이유": "위험반경 안"})
    assert calls[0] == ("warning", "")
    assert calls[1][0] == "critical"
    assert calls[1][1] == "위험, 덤프트럭, 간격 2미터, 위험반경 안"


def test_replay_clips_follow_video_time(monkeypatch, tmp_path):
    warning = tmp_path / "warning.wav"
    alarm = tmp_path / "alarm.wav"
    warning.write_bytes(b"w" * 64)
    alarm.write_bytes(b"a" * 64)
    spoken = {}

    class Bus:
        def warning_path(self):
            return warning

        def alarm_path(self):
            return alarm

        def cached_phrase(self, text):
            path = tmp_path / f"line-{len(spoken)}.wav"
            path.write_bytes(b"p" * 64)
            spoken[text] = path
            return path

    monkeypatch.setattr("sitewatch.speech.voice_bus", lambda: Bus())
    rows = [
        {"시각_초": 4.2, "등급": "위험", "장비": "덤프트럭", "거리_m": 2.4, "이유": "위험반경 안"},
        {"시각_초": 1.0, "등급": "경고", "장비": "굴착기", "거리_m": 6.0, "이유": "정지거리 범위 안"},
        {"시각_초": None, "등급": "위험", "장비": "크레인"},
    ]
    clips = replay_clips(rows)
    assert [item[0] for item in clips] == [1.0, 4.2, 4.2]
    assert clips[0][1] == warning
    assert clips[1][1] == alarm
    assert "덤프트럭" in next(iter(spoken))


def test_spoken_alerts_prefer_critical():
    rows = [
        {"등급": "경고", "장비": "굴착기", "거리_m": 6, "이유": "정지거리 범위 안"},
        {"등급": "위험", "장비": "덤프트럭", "거리_m": 2.4, "이유": "위험반경 안"},
    ]
    phrases = spoken_alerts(rows)
    assert phrases == ["위험, 덤프트럭, 간격 2.4미터, 위험반경 안"]
