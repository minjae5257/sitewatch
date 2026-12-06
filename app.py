from __future__ import annotations

import base64
import html
import json
import sys
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sitewatch.config import load_config, level_label
from sitewatch.geometry import calibration_homography, calibration_plane, calibration_scale, segment_meters
from sitewatch.live import LiveSession, live_imgsz
from sitewatch.media import Capture, first_frame
from sitewatch.pipeline import Pipeline, analyze_source
from sitewatch.speech import drain_voice_files, play_phrases, replay_clips, spoken_alerts, stop_voice, wait_voice, warm_voice
from sitewatch.youtube import is_youtube, prepare_source

CONFIG = load_config()
POINT_NAMES = ["좌상", "우상", "우하", "좌하"]
CALIBRATION_MODES = ("네 점 호모그래피", "두 점 간 길이", "보정 안 함")
CALIBRATION_SUMMARY = {
    "네 점 호모그래피": "바닥 사각형의 상대 위치",
    "두 점 간 길이": "아는 길이가 하나 있을 때",
    "보정 안 함": "거리 보정을 하지 않을 때",
}
CALIBRATION_DETAIL = {
    "네 점 호모그래피": "바닥에서 직사각형으로 보이는 곳의 좌상, 우상, 우하, 좌하를 끌어 맞춥니다. 가로·세로를 적으면 그 실측으로 평면도와 위험 반경을 그립니다. 비우면 상대 위치만 보여 주고 절대 좌표는 계산하지 않습니다.",
    "두 점 간 길이": "두 점을 바닥 위에 두면 그 사이 픽셀을 기준으로 삼습니다. 바닥 실측이 없으므로 결과에는 미터 길이를 적지 않습니다.",
    "보정 안 함": "거리 없이 상자와 궤적만 봅니다. 미터 위험도는 계산하지 않습니다.",
}
RELATIVE_FLOOR = "찍어 둔 바닥 사각형 안의 상대 위치입니다. 바닥 실측이 없어 절대 좌표는 계산하지 않습니다."
BOARD = components.declare_component(
    "calibration_board",
    path=str(ROOT / "components" / "calibration_board"),
)


def main() -> None:
    st.set_page_config(page_title="현장 히트맵·위험판단", layout="wide")
    _style()
    st.title("건설현장 객체 인식 히트맵·위험판단")
    st.write(
        "검출이 끝난 영상을 같은 화면 비율로 재생합니다. "
        "사람과 중장비가 겹치거나 맞닿은 자리는 히트맵으로 쌓이며, 재생이 지나도 그 장소는 지워지지 않습니다."
    )
    _init_state()
    _install_voice()

    with st.sidebar:
        st.header("입력")
        source_mode = st.segmented_control(
            "입력",
            ["영상 파일", "유튜브"],
            default="영상 파일",
            label_visibility="collapsed",
            width="stretch",
        )
        if source_mode is None:
            source_mode = "영상 파일"
        st.header("바닥 보정")
        with st.container(border=True, key="side-floor"):
            calibration_mode = st.radio(
                "방식",
                CALIBRATION_MODES,
                label_visibility="collapsed",
            )
            _floor_size_inputs(calibration_mode)
        _render_calibration_inputs()
        note = (
            f'<p class="side-note-title">{CALIBRATION_SUMMARY[calibration_mode]}</p>'
            f"<p>{CALIBRATION_DETAIL[calibration_mode]}</p>"
        )
        st.markdown(f'<div class="side-note">{note}</div>', unsafe_allow_html=True)
        st.header("기타 옵션")
        with st.container(border=True, key="side-options"):
            overlay = st.checkbox("히트맵 표시", value=True)
            sound = _voice_toggle()
        with st.expander("위험거리 기준", expanded=False):
            st.markdown(_criteria_markdown())

    if source_mode == "영상 파일":
        _video_page(calibration_mode, overlay, sound)
        if st.session_state.get("show_video_result") and st.session_state.get("last_result"):
            st.divider()
            _show_result(st.session_state.last_result)
    else:
        _youtube_page(calibration_mode, overlay, sound)
        if st.session_state.get("show_youtube_result") and st.session_state.get("youtube_result"):
            st.divider()
            _show_result(st.session_state.youtube_result)


def _style() -> None:
    st.markdown(
        """
        <style>
        html, body, [class*="css"] { font-family: "Malgun Gothic", "Apple SD Gothic Neo", sans-serif; }
        .block-container { padding-top: 1.4rem; max-width: 1180px; }
        h1 { font-size: 1.85rem; letter-spacing: -0.03em; }
        h2, h3 { letter-spacing: -0.02em; }
        div[data-testid="stMetric"] {
            background: #f3f6fb;
            border: 1px solid #d5deea;
            border-radius: 14px;
            padding: 0.7rem 0.9rem;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 1.2rem;
        }
        section[data-testid="stSidebar"] h2 {
            margin: 0.35rem 0 0.45rem;
            font-size: 1.05rem;
        }
        section[data-testid="stSidebar"] .st-key-side-floor {
            background: #ffffff;
            border: 1px solid #d5deea;
            border-radius: 14px;
            padding: 0.7rem 0.8rem 0.25rem;
            margin-bottom: 0.35rem;
        }
        section[data-testid="stSidebar"] .st-key-side-options {
            background: #ffffff;
            border: 1px solid #d5deea;
            border-radius: 14px;
            padding: 0.85rem 0.8rem;
            margin-bottom: 0.35rem;
        }
        section[data-testid="stSidebar"] .st-key-side-options [data-testid="stElementContainer"] {
            margin-bottom: 0.55rem;
        }
        section[data-testid="stSidebar"] .st-key-side-options [data-testid="stElementContainer"]:last-child {
            margin-bottom: 0;
        }
        section[data-testid="stSidebar"] .st-key-voice-toggle button {
            width: 100%;
            min-height: 2.75rem;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] .st-key-side-floor [data-testid="stElementContainer"] {
            margin-bottom: 0.15rem;
        }
        section[data-testid="stSidebar"] .st-key-side-floor [role="radiogroup"] > label {
            margin: 0.15rem 0 0.85rem;
            min-height: 1.7rem;
        }
        section[data-testid="stSidebar"] .st-key-side-floor [role="radiogroup"] > label:last-child {
            margin-bottom: 0.35rem;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
        section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p {
            line-height: 1.45;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"],
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] [data-testid="stElementContainer"] {
            width: 100%;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button {
            flex: 1 1 0 !important;
            width: 50%;
            min-height: 2.75rem;
            justify-content: center;
            font-size: 1.02rem;
            font-weight: 700 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button * {
            font-weight: 700 !important;
        }
        section[data-testid="stSidebar"] .side-note {
            background: #f3f6fb;
            border-radius: 10px;
            padding: 0.7rem 0.75rem;
            margin: 0 0 0.55rem;
        }
        section[data-testid="stSidebar"] .side-note p {
            margin: 0;
            line-height: 1.55;
            font-size: 0.92rem;
            color: #31333f;
        }
        section[data-testid="stSidebar"] .side-note .side-note-title {
            font-weight: 500;
            margin-bottom: 0.35rem;
        }
        div[data-testid="stCaptionContainer"] { color: #d5deea; }
        .result-label {
            margin: 1.15rem 0 0.4rem;
            font-size: 1.2rem;
            font-weight: 700;
            color: #1f2933;
            letter-spacing: -0.02em;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span { font-size: 0 !important; line-height: 0 !important; }
        [data-testid="stFileUploaderDropzoneInstructions"] div::before {
            content: "영상 파일을 여기에 놓으세요";
            display: block;
            font-size: 1rem;
            line-height: 1.4;
            color: #e8eef6;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] div::after {
            content: "mp4, avi, mov, mkv";
            display: block;
            font-size: 0.85rem;
            line-height: 1.4;
            color: #b7c3d4;
            margin-top: 0.2rem;
        }
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] { font-size: 0 !important; }
        [data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"]::after {
            content: "파일 선택";
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


_voice_hold = None
_voice_seq = 0

_VOICE_PAGE = """
<script>
const parent = window.parent;
function beep() {
  const Ctx = parent.AudioContext || parent.webkitAudioContext;
  if (!Ctx) return;
  if (!parent.__swCtx) parent.__swCtx = new Ctx();
  const ctx = parent.__swCtx;
  if (ctx.state === "suspended") ctx.resume();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.frequency.value = 880;
  osc.connect(gain);
  gain.connect(ctx.destination);
  const now = ctx.currentTime;
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(0.45, now + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);
  osc.start(now);
  osc.stop(now + 0.17);
}
if (!parent.__swClick) {
  parent.__swClick = true;
  parent.document.addEventListener("pointerdown", (event) => {
    let node = event.target;
    let text = "";
    for (let depth = 0; node && depth < 6; depth += 1) {
      const sample = (node.innerText || "").trim();
      if (sample && sample.length <= 24) {
        text = sample;
        if (sample.indexOf("소리 듣기") >= 0 || sample.indexOf("경보 듣기") >= 0 || sample.indexOf("듣지 않기") >= 0) break;
      }
      node = node.parentElement;
    }
    if (text.indexOf("소리 듣기") >= 0 || text.indexOf("경보 듣기") >= 0) {
      parent.__swStop = false;
      beep();
    } else if (text.indexOf("듣지 않기") >= 0) {
      parent.__swQueue = [];
      parent.__swStop = true;
    }
  }, true);
}
parent.__swQueue = parent.__swQueue || [];
parent.__swSeq = parent.__swSeq || "";
parent.__swPlaying = !!parent.__swPlaying;
parent.__swToken = (parent.__swToken || 0) + 1;
const token = parent.__swToken;
async function playNext() {
  if (parent.__swToken !== token || parent.__swStop || parent.__swPlaying || !parent.__swQueue.length) return;
  const ctx = parent.__swCtx;
  if (!ctx) return;
  parent.__swPlaying = true;
  const url = parent.__swQueue.shift();
  try {
    if (ctx.state === "suspended") await ctx.resume();
    const response = await parent.fetch(url);
    const raw = await response.arrayBuffer();
    const buffer = await ctx.decodeAudioData(raw);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.onended = () => {
      if (parent.__swSource === source) parent.__swSource = null;
      parent.__swPlaying = false;
      playNext();
    };
    parent.__swSource = source;
    source.start();
  } catch (err) {
    parent.__swPlaying = false;
  }
}
function pump() {
  if (parent.__swToken !== token) return;
  const flag = parent.document.getElementById("sw-voice-on");
  if (flag && flag.textContent.trim() !== "1") {
    parent.__swQueue = [];
    parent.__swStop = true;
  } else if (flag) {
    parent.__swStop = false;
  }
  const box = parent.document.getElementById("sw-voice");
  if (box) {
    const lines = box.textContent.split("|").map((item) => item.trim()).filter(Boolean);
    const seq = lines[0] || "";
    if (seq && seq !== parent.__swSeq) {
      parent.__swSeq = seq;
      if (!parent.__swStop) parent.__swQueue.push(...lines.slice(1));
    }
  }
  playNext();
}
parent.setInterval(pump, 200);
</script>
"""


def _install_voice() -> None:
    global _voice_hold
    components.html(_VOICE_PAGE, height=1, scrolling=False)
    _voice_hold = st.empty()


def _publish_voice() -> None:
    global _voice_seq
    files = drain_voice_files()
    if not files or _voice_hold is None:
        return
    _voice_seq += 1
    urls = [
        _audio_url(path, f"{_voice_seq}-{index}-{path.name}")
        for index, path in enumerate(files)
    ]
    payload = html.escape("|".join([str(_voice_seq), *urls]))
    _voice_hold.markdown(
        f'<div id="sw-voice" style="display:none">{payload}</div>',
        unsafe_allow_html=True,
    )


def _audio_url(path: Path, coordinates: str) -> str:
    from streamlit import runtime

    return runtime.get_instance().media_file_mgr.add(str(path), "audio/wav", coordinates, file_name=path.name)


def _voice_toggle() -> bool:
    listening = bool(st.session_state.get("voice_on"))
    label = "듣지 않기" if listening else "소리 듣기"
    icon = ":material/volume_up:" if listening else ":material/volume_off:"
    if st.button(label, icon=icon, key="voice-toggle", width="stretch", type="primary" if listening else "secondary", help="켜면 위험 경보를 한국어로 읽습니다."):
        st.session_state.voice_on = not listening
        if listening:
            stop_voice()
        else:
            warm_voice()
        st.rerun()
    st.markdown(
        f'<div id="sw-voice-on" style="display:none">{1 if listening else 0}</div>',
        unsafe_allow_html=True,
    )
    if listening:
        st.caption("이 페이지를 연 기기에서 들립니다. 위험은 한국어로 읽고, 경고는 짧은 소리만 납니다.")
    else:
        st.caption("소리 듣기를 누르면 이 기기로 확인 소리가 납니다.")
    return bool(st.session_state.get("voice_on"))


def _init_state() -> None:
    if "px0" not in st.session_state:
        for index, (x, y) in enumerate(_default_points(960, 540)):
            st.session_state[f"px{index}"] = float(x)
            st.session_state[f"py{index}"] = float(y)
    st.session_state.setdefault("live_on", False)


def _default_points(width: float, height: float) -> list[list[float]]:
    return [
        [0.23 * width, 0.22 * height],
        [0.77 * width, 0.22 * height],
        [0.94 * width, 0.90 * height],
        [0.06 * width, 0.90 * height],
    ]


def _criteria_markdown() -> str:
    risk = CONFIG["risk"]
    profiles = CONFIG["profiles"]
    speed = 10 / 3.6
    reaction = speed * float(risk["reaction_time_s"])
    braking = (speed * speed) / (2 * float(risk["braking_decel_m_s2"]))
    lines = [
        "산업안전보건기준에 관한 규칙은 차량계 건설기계에 부딪힐 장소와 굴착기 선회 위험 장소의 출입을 금지합니다.",
        f"이동 장비의 적색 반경은 지면 윤곽 반지름 + {risk['static_buffer_m']:g}m 입니다.",
        f"황색 반경은 적색에 정지거리를 더한 값입니다. 정지거리 = 속력 × {risk['reaction_time_s']}초 + 속력² / (2 × {risk['braking_decel_m_s2']}). 시속 10km이면 반응 약 {reaction:.1f}m, 제동 약 {braking:.1f}m입니다.",
        f"충돌예상시간이 {risk['critical_ttc_s']}초 미만이거나 그 안에 예측 동선이 적색으로 들어오면 위험, {risk['warning_ttc_s']}초 기준이면 경고입니다.",
        f"굴착기 작업반경 {profiles['excavator']['swing_radius_m']:.0f}m (인지 {profiles['excavator']['awareness_radius_m']:.0f}m), 크레인 {profiles['crane']['swing_radius_m']:.0f}m (인지 {profiles['crane']['awareness_radius_m']:.0f}m).",
        "사람 키는 170cm로 두고, 중장비는 제원표의 길이·높이로 배율을 구합니다. 두 발밑 사이의 간격은 그 비율로 표시합니다.",
    ]
    return "\n\n".join(lines)


def _render_calibration_inputs() -> None:
    frame = st.session_state.get("snap")
    if frame is not None:
        token = f"{st.session_state.get('snap_id', '')}:{frame.shape[1]}x{frame.shape[0]}"
        if st.session_state.get("snap_token") != token:
            st.session_state.snap_token = token
            for index, (x, y) in enumerate(_default_points(frame.shape[1], frame.shape[0])):
                st.session_state[f"px{index}"] = float(round(x))
                st.session_state[f"py{index}"] = float(round(y))


def _floor_size_inputs(mode: str) -> None:
    if mode != "네 점 호모그래피":
        return
    st.caption("아는 가로·세로만 적습니다. 비우면 상대 위치만 봅니다.")
    width, height = st.columns(2)
    width.number_input("가로 (m)", min_value=0.0, step=0.5, value=None, key="floor_width_m", placeholder="비움")
    height.number_input("세로 (m)", min_value=0.0, step=0.5, value=None, key="floor_height_m", placeholder="비움")


def _known_floor_m() -> tuple[float | None, float | None]:
    def positive(value):
        if value is None:
            return None
        number = float(value)
        if number <= 0:
            return None
        return number

    return positive(st.session_state.get("floor_width_m")), positive(st.session_state.get("floor_height_m"))


def _points(count: int) -> list[list[float]]:
    return [[float(st.session_state[f"px{index}"]), float(st.session_state[f"py{index}"])] for index in range(count)]


def _build_calibration(mode: str, detections):
    if mode == "보정 안 함":
        return None
    if mode == "네 점 호모그래피":
        width_m, height_m = _known_floor_m()
        if width_m is None and height_m is None:
            return calibration_plane(_points(4))
        if width_m is None or height_m is None:
            raise ValueError("가로와 세로를 둘 다 적거나, 둘 다 비워 주세요.")
        return calibration_homography(_points(4), width_m, height_m)
    if mode == "두 점 간 길이":
        points = _points(2)
        distance_m = segment_meters(points[0], points[1], detections, CONFIG)
        return calibration_scale(points[0], points[1], distance_m)
    return None


def _floor_message(calibration) -> str:
    if calibration is None or calibration.mode != "homography":
        return ""
    if getattr(calibration, "metric", True):
        return f"바닥 가로 {calibration.width_m:.1f}m, 세로 {calibration.height_m:.1f}m. 입력한 실측으로 평면도와 위험 반경을 그립니다."
    return RELATIVE_FLOOR


def _detector():
    from sitewatch.detector import YoloeDetector

    detector = st.session_state.get("detector")
    if detector is None:
        detector = YoloeDetector(CONFIG)
        st.session_state.detector = detector
    return detector


def _frame_data_url(frame: np.ndarray) -> str:
    height, width = frame.shape[:2]
    scale = min(1.0, 1280 / float(width))
    shown = frame
    if scale < 1:
        shown = cv2.resize(
            frame,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".jpg", shown, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("보정 미리보기 이미지를 만들지 못했습니다.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def _apply_board_value(value, count: int) -> None:
    if not isinstance(value, dict):
        return
    raw = value.get("points")
    if not isinstance(raw, list) or len(raw) < count:
        return
    for index in range(count):
        pair = raw[index]
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            return
        st.session_state[f"px{index}"] = float(pair[0])
        st.session_state[f"py{index}"] = float(pair[1])


def _show_calibration_board(source: str, mode: str) -> None:
    if mode not in ("네 점 호모그래피", "두 점 간 길이"):
        return
    snap = st.session_state.get("snap")
    if snap is None or st.session_state.get("snap_source") != source:
        st.info("영상을 준비하면 첫 화면에 빨간 점이 나타납니다. 점을 잡아 바닥으로 끌어 옮기세요.")
        return
    count = 4 if mode == "네 점 호모그래피" else 2
    labels = ["시작", "끝"] if count == 2 else POINT_NAMES[:count]
    points = [
        {
            "name": labels[index],
            "x": float(st.session_state[f"px{index}"]),
            "y": float(st.session_state[f"py{index}"]),
        }
        for index in range(count)
    ]
    height, width = snap.shape[:2]
    hint = (
        "점을 잡아 끌어 옮기세요. 순서는 좌상, 우상, 우하, 좌하입니다."
        if count == 4
        else "두 점을 알고 있는 길이의 양 끝으로 끌어 옮기세요."
    )
    token = st.session_state.get("snap_token", f"{width}x{height}")
    value = BOARD(
        image=_frame_data_url(snap),
        imageWidth=int(width),
        imageHeight=int(height),
        points=points,
        closed=count == 4,
        hint=hint,
        imageId=f"{token}:{count}",
        key=f"calib-{source}-{token}-{count}",
        default=None,
    )
    _apply_board_value(value, count)


def _video_page(calibration_mode: str, overlay: bool, sound: bool) -> None:
    st.subheader("영상 파일")
    st.caption("분석을 시작하면 인식이 끝난 프레임 위에 겹침 히트맵이 쌓입니다. 위험이 있던 자리는 재생이 지나도 남습니다.")
    uploaded = st.file_uploader("영상", type=["mp4", "avi", "mov", "mkv"], label_visibility="collapsed")
    if uploaded is not None:
        token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("upload_token") != token:
            dest = ROOT / "runs" / "uploads" / uploaded.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(uploaded.getvalue())
            st.session_state.upload_token = token
            st.session_state.video_path = str(dest)
            st.session_state.snap_source = "file"
            st.session_state.snap_id = token
            try:
                st.session_state.snap = first_frame(dest)
            except RuntimeError as exc:
                st.error(str(exc))
            else:
                st.rerun()
    _show_calibration_board("file", calibration_mode)
    if st.button("분석 시작", type="primary", disabled=not st.session_state.get("video_path")):
        snap = st.session_state.get("snap")
        try:
            message = "검출 모델을 준비합니다." if calibration_mode == "보정 안 함" else "사람과 중장비 크기로 바닥을 계산하는 중"
            with st.spinner(message):
                detector = _detector()
                if calibration_mode == "보정 안 함":
                    calibration = None
                else:
                    if snap is None:
                        raise ValueError("바닥을 계산할 첫 화면이 없습니다.")
                    calibration = _build_calibration(calibration_mode, detector.detect(snap))
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"모델을 불러오지 못했습니다: {exc}")
            return
        if calibration is not None:
            st.info(_floor_message(calibration))
        bar = st.progress(0.0, text="분석을 준비하는 중")
        screen = st.empty()
        _prepare_voice(sound)

        def progress(index, total):
            if total:
                bar.progress(min(1.0, index / total), text=f"{index} / {total} 프레임")
            else:
                bar.progress(0.0, text=f"{index} 프레임")

        def on_frame(image, _index, _total, minimap=None):
            _show_watch(screen, image, minimap)
            _publish_voice()

        try:
            summary = analyze_source(
                st.session_state.video_path,
                ROOT / "runs" / "ui-video",
                CONFIG,
                calibration=calibration,
                detector=detector,
                sound=sound,
                overlay_heatmap=overlay,
                progress=progress,
                on_frame=on_frame,
            )
        except Exception as exc:
            st.error(f"분석을 끝내지 못했습니다: {exc}")
            return
        wait_voice(8)
        _publish_voice()
        st.session_state.last_result = summary
        st.session_state.show_video_result = True
        st.session_state.snap_source = "file"


def _youtube_page(calibration_mode: str, overlay: bool, sound: bool) -> None:
    st.subheader("유튜브")
    st.caption("실시간 방송은 분석을 멈추면 결과가 저장됩니다. 일반 영상은 끝까지 분석한 뒤 평면도, 해설, 다운로드가 나옵니다.")
    url = st.text_input("유튜브 주소", placeholder="https://www.youtube.com/watch?v= 또는 /live/")
    left, right = st.columns(2)
    with left:
        if st.button("첫 화면으로 보정"):
            _grab_youtube_frame(url)
    with right:
        if st.button("실시간 분석 시작", type="primary"):
            _start_youtube(url, calibration_mode, overlay, sound)
    _show_calibration_board("youtube", calibration_mode)
    if st.session_state.get("live_on"):
        _live_view(calibration_mode)


def _grab_youtube_frame(url: str) -> None:
    text = url.strip()
    if not is_youtube(text):
        st.error("유튜브 주소를 넣어 주세요.")
        return
    try:
        with st.spinner("유튜브 영상을 확인하는 중"):
            source, info = prepare_source(text)
            st.session_state.snap = first_frame(source)
            st.session_state.snap_source = "youtube"
            st.session_state.snap_id = text
            st.session_state.youtube_title = info["title"] if info else ""
    except RuntimeError as exc:
        st.error(str(exc))
        return
    st.rerun()


def _start_youtube(url: str, calibration_mode: str, overlay: bool, sound: bool) -> None:
    text = url.strip()
    if not is_youtube(text):
        st.error("유튜브 주소를 넣어 주세요.")
        return
    _stop_live()
    st.session_state.show_youtube_result = False
    try:
        with st.spinner("유튜브 재생 주소를 받는 중"):
            source, info = prepare_source(text)
        if not (info and info.get("is_live")):
            _analyze_youtube(source, calibration_mode, overlay, sound)
            return
        capture = Capture(source)
    except RuntimeError as exc:
        st.error(str(exc))
        return
    frame = st.session_state.get("snap") if st.session_state.get("snap_source") == "youtube" else None
    if frame is None:
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            st.error("첫 화면을 읽지 못했습니다.")
            return
    try:
        with st.spinner("검출 모델을 준비합니다." if calibration_mode == "보정 안 함" else "사람과 중장비 크기로 바닥을 계산하는 중"):
            detector = _detector()
            if calibration_mode == "보정 안 함":
                calibration = None
            else:
                calibration = _build_calibration(calibration_mode, detector.detect(frame))
            if hasattr(detector, "imgsz"):
                detector.imgsz = live_imgsz(getattr(detector, "device", "cpu"), detector.imgsz)
    except ValueError as exc:
        capture.release()
        st.error(str(exc))
        return
    except Exception as exc:
        capture.release()
        st.error(f"모델을 불러오지 못했습니다: {exc}")
        return
    if calibration is not None:
        st.info(_floor_message(calibration))
    _prepare_voice(sound)
    pipeline = Pipeline(
        CONFIG,
        calibration=calibration,
        detector=detector,
        realtime=True,
        sound=sound,
        overlay_heatmap=overlay,
    )
    try:
        pipeline.process(np.zeros((360, 640, 3), np.uint8), 0.0)
        pipeline.reset()
    except Exception as exc:
        capture.release()
        st.error(f"모델을 불러오지 못했습니다: {exc}")
        return
    session = LiveSession(capture, pipeline, output_dir=ROOT / "runs" / "ui-youtube", fps=4.0)
    session.start()
    st.session_state.live_session = session
    st.session_state.live_on = True
    title = info["title"] if info else "유튜브"
    live = "실시간 방송" if info and info.get("is_live") else "영상"
    st.session_state.live_device = f"{title} · {live} · {detector.device} · {detector.weights}"


def _analyze_youtube(source: str, calibration_mode: str, overlay: bool, sound: bool) -> None:
    frame = st.session_state.get("snap") if st.session_state.get("snap_source") == "youtube" else None
    if frame is None:
        try:
            frame = first_frame(source)
        except RuntimeError as exc:
            st.error(str(exc))
            return
    try:
        message = "검출 모델을 준비합니다." if calibration_mode == "보정 안 함" else "사람과 중장비 크기로 바닥을 계산하는 중"
        with st.spinner(message):
            detector = _detector()
            calibration = None if calibration_mode == "보정 안 함" else _build_calibration(calibration_mode, detector.detect(frame))
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"모델을 불러오지 못했습니다: {exc}")
        return
    if calibration is not None:
        st.info(_floor_message(calibration))
    bar = st.progress(0.0, text="분석을 준비하는 중")
    screen = st.empty()
    _prepare_voice(sound)

    def progress(index, total):
        if total:
            bar.progress(min(1.0, index / total), text=f"{index} / {total} 프레임")
        else:
            bar.progress(0.0, text=f"{index} 프레임")

    def on_frame(image, _index, _total, minimap=None):
        _show_watch(screen, image, minimap)
        _publish_voice()

    try:
        summary = analyze_source(
            source,
            ROOT / "runs" / "ui-youtube",
            CONFIG,
            calibration=calibration,
            detector=detector,
            sound=sound,
            overlay_heatmap=overlay,
            progress=progress,
            on_frame=on_frame,
        )
    except Exception as exc:
        st.error(f"분석을 끝내지 못했습니다: {exc}")
        return
    wait_voice(8)
    _publish_voice()
    st.session_state.youtube_result = summary
    st.session_state.show_youtube_result = True


def _finish_live() -> None:
    session = st.session_state.get("live_session")
    summary = None
    if session is not None:
        session.stop()
        try:
            summary = session.report()
        except Exception as exc:
            st.error(f"결과를 저장하지 못했습니다: {exc}")
    capture = st.session_state.get("live_cap")
    if capture is not None:
        capture.release()
    st.session_state.live_session = None
    st.session_state.live_cap = None
    st.session_state.live_pipeline = None
    st.session_state.live_on = False
    if summary:
        st.session_state.youtube_result = summary
        st.session_state.show_youtube_result = True


def _stop_live() -> None:
    session = st.session_state.get("live_session")
    if session is not None:
        session.stop()
    capture = st.session_state.get("live_cap")
    if capture is not None:
        capture.release()
    st.session_state.live_session = None
    st.session_state.live_cap = None
    st.session_state.live_pipeline = None
    st.session_state.live_on = False


@st.fragment(run_every=timedelta(milliseconds=200))
def _live_view(calibration_mode: str) -> None:
    if not st.session_state.get("live_on"):
        return
    session = st.session_state.get("live_session")
    if session is None:
        st.warning("유튜브 영상이 연결되어 있지 않습니다.")
        return
    _apply_live_voice(session)
    _publish_voice()
    view = session.snapshot()
    if view.error:
        st.error(view.error)
        _finish_live()
        st.rerun()
        return
    st.caption(_live_caption(view))
    if view.waiting_video or view.live is None:
        st.info("실시간 영상을 받는 중")
    else:
        video_col, analysis_col = st.columns(2)
        _put_bgr(video_col, view.live, "실시간 영상")
        if view.analyzed is None:
            analysis_col.info("첫 분석을 하는 중. 5초 안에 표시됩니다.")
        else:
            behind = 0.0 if view.lag_s is None else view.lag_s
            caption = f"분석 · {behind:.1f}초 뒤"
            if behind > 5:
                caption = f"분석 · {behind:.1f}초 뒤 · 최신 화면을 따라가는 중"
            _put_bgr(analysis_col, view.analyzed, caption)
        if view.minimap is not None:
            width_m, height_m = _known_floor_m()
            measured = calibration_mode == "네 점 호모그래피" and width_m is not None and height_m is not None
            _put_bgr(st, view.minimap, "위에서 본 평면도" if measured else "위에서 본 상대 위치")
            if calibration_mode == "네 점 호모그래피":
                if measured:
                    st.caption(f"바닥 가로 {width_m:.1f}m, 세로 {height_m:.1f}m. 입력한 실측으로 평면도와 위험 반경을 그립니다.")
                else:
                    st.caption(RELATIVE_FLOOR)
        _show_gaps(view.gaps)
    st.write(f"현재 등급: {level_label(CONFIG, view.level)}")
    for alert in view.alerts:
        st.toast(f"위험 {alert.distance_m:.1f}m · {alert.reason}")
    if st.button("분석 중지"):
        _finish_live()
        st.rerun()


def _prepare_voice(sound: bool) -> None:
    stop_voice()
    if sound:
        warm_voice()


def _apply_live_voice(session) -> None:
    listening = bool(st.session_state.get("voice_on"))
    pipeline = getattr(session, "pipeline", None)
    if pipeline is not None:
        pipeline.sound = listening
    if st.session_state.get("voice_applied") and not listening:
        stop_voice()
    st.session_state.voice_applied = listening


def _show_gaps(gaps) -> None:
    st.subheader("거리")
    if not gaps:
        st.caption("사람과 중장비가 함께 보이면 간격이 표시됩니다.")
        return
    for line in gaps:
        st.write(line)


def _live_caption(view) -> str:
    base = st.session_state.get("live_device", "")
    if view.waiting_video or view.lag_s is None:
        return f"{base} · 영상은 바로 재생되고, 분석은 5초 안에 따라옵니다."
    infer = "" if view.infer_s is None else f" · 분석 {view.infer_s:.1f}초"
    return f"{base} · 실시간보다 {view.lag_s:.1f}초 뒤{infer}"


def _event_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in ("시각_초", "근로자ID", "장비ID", "거리_m", "충돌예상_초", "진입예상_초"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _show_result(summary: dict) -> None:
    st.subheader("결과")
    c1, c2, c3 = st.columns(3)
    c1.metric("최고 등급", summary.get("max_level_ko", "-"))
    c2.metric("위험 프레임", summary.get("critical_frames", 0))
    c3.metric("경고 이상 사건", summary.get("event_count", 0))
    if summary.get("relative_floor"):
        st.caption(RELATIVE_FLOOR)
    elif summary.get("floor_width_m"):
        st.caption(f"바닥 가로 {summary['floor_width_m']:.1f}m, 세로 {summary['floor_height_m']:.1f}m. 입력한 실측으로 평면도와 위험 반경을 그립니다.")
    video = summary.get("video")
    map_video = summary.get("minimap_video")
    has_video = bool(video and Path(video).exists())
    has_map_video = bool(map_video and Path(map_video).exists())
    cues = _replay_cues(summary) if has_video else []
    if has_video and has_map_video:
        _show_synced(Path(video), Path(map_video), _plan_caption(summary), cues)
    else:
        if has_video:
            _show_synced(Path(video), None, "", cues)
        _show_section(summary.get("minimap"), "평면도", _plan_caption(summary))
        if summary.get("minimap") and not has_map_video:
            st.caption("지금 보이는 평면도는 분석이 끝난 마지막 장면입니다. 점이 영상과 함께 움직이려면 분석을 다시 실행해 주세요.")
    if has_video and not cues and (summary.get("event_rows") or []):
        st.caption("소리 듣기를 켜면 분석 영상을 재생할 때 이 기기에서 경보가 납니다.")
    _show_section(summary.get("heatmap_overlap"), "히트맵", "겹침 히트맵")
    _show_alert(summary)
    _section("사건 목록")
    rows = summary.get("event_rows") or []
    if rows:
        st.dataframe(_event_frame(rows), width="stretch")
    else:
        st.write("경고 이상으로 올라간 사건이 없습니다.")
    files = [
        ("annotated.mp4", summary.get("video"), "인식 영상 받기"),
        ("events.csv", summary.get("events"), "사건 목록 받기"),
        ("heatmap_overlap.png", summary.get("heatmap_overlap"), "겹침 히트맵 받기"),
        ("alert.png", summary.get("alert"), "위험 경보 받기"),
        ("minimap.mp4", summary.get("minimap_video"), "평면도 영상 받기"),
        ("minimap.png", summary.get("minimap"), "평면도 받기"),
    ]
    columns = st.columns(len(files))
    for column, (name, path, label) in zip(columns, files):
        if path and Path(path).exists():
            column.download_button(label, Path(path).read_bytes(), file_name=name, key=f"dl-{name}-{path}")


def _show_alert(summary: dict) -> None:
    headline = summary.get("alert_headline")
    if not headline:
        return
    path = summary.get("alert")
    if path and Path(path).exists():
        _show_section(path, "위험 경보", "빨간 테두리는 경고나 위험이 히트맵에 쌓인 자리입니다.")
    else:
        _section("위험 경보")
    st.markdown("**경보**")
    st.write(headline)
    for line in summary.get("alert_lines") or []:
        st.write(line)
    _hear_alert(summary)
    st.markdown("**설명**")
    st.write(summary.get("alert_reading", ""))
    st.markdown("**한계**")
    st.write(summary.get("alert_limit", ""))


def _hear_alert(summary: dict) -> None:
    phrases = spoken_alerts(summary.get("event_rows") or [])
    if not phrases:
        return
    listening = bool(st.session_state.get("voice_on"))
    if st.button("경보 듣기", icon=":material/volume_up:", key="hear-alert", disabled=not listening):
        play_phrases(phrases)
        _publish_voice()
    if not listening:
        st.caption("소리 듣기를 켜면 이 기기에서 저장된 경보를 한국어로 읽습니다.")


def _media_url(path: Path, coordinates: str) -> str:
    from streamlit import runtime

    return runtime.get_instance().media_file_mgr.add(str(path), "video/mp4", coordinates, file_name=path.name)


def _video_ratio(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    if width <= 0 or height <= 0:
        return 0.56
    return height / width


def _plan_caption(summary: dict) -> str:
    if summary.get("relative_floor"):
        return "위에서 본 상대 위치입니다. 점은 발 위치이고, 색이 쌓인 곳은 위험이 있던 자리입니다. " + RELATIVE_FLOOR
    if summary.get("floor_width_m"):
        return "위에서 본 평면도입니다. 점은 발 위치이고, 원은 입력한 실측 거리의 위험 반경입니다."
    return "위에서 본 평면도입니다. 점은 발 위치이고, 색이 쌓인 곳은 위험이 있던 자리입니다."


def _replay_cues(summary: dict) -> list[dict]:
    rows = summary.get("event_rows") or []
    if not rows or not st.session_state.get("voice_on"):
        return []
    with st.spinner("영상과 함께 들을 경보를 준비합니다."):
        clips = replay_clips(rows)
    return [
        {"t": round(moment, 3), "url": _audio_url(path, f"replay-{index}-{path.name}")}
        for index, (moment, path) in enumerate(clips)
    ]


def _show_synced(video: Path, plan: Path | None, plan_caption: str, cues: list[dict] | None = None) -> None:
    cues = cues or []
    main_url = _media_url(video, f"sync-main-{video}")
    plan_url = _media_url(plan, f"sync-plan-{plan}") if plan is not None else ""
    ratio = _video_ratio(video) + (_video_ratio(plan) if plan is not None else 0)
    height = int(740 * ratio + (280 if plan is not None else 140) + (56 if cues else 0))
    cue_json = json.dumps(cues, ensure_ascii=False)
    hold = '<button id="hold" type="button">경보 일시정지</button>' if cues else ""
    note = "인식이 끝난 영상과 같은 비율입니다. 위험이 있던 자리는 영상 끝까지 남아 쌓입니다."
    if cues:
        note += " 재생하면 그 시각의 경보가 이 기기에서 나고, 경보 일시정지로 그 소리만 멈춥니다."
    plan_block = ""
    if plan is not None:
        plan_block = (
            f'<h2>평면도</h2><video id="plan" src="{plan_url}" muted playsinline></video><p>{plan_caption}</p>'
        )
    page = f"""
<style>
  html, body {{ margin: 0; background: transparent; font-family: "Malgun Gothic", sans-serif; }}
  h2 {{ margin: 0 0 8px; font-size: 1.2rem; font-weight: 700; color: #1f2933; letter-spacing: -0.02em; }}
  h2 + h2, video + h2 {{ margin-top: 8px; }}
  video {{ width: 100%; display: block; border-radius: 8px; background: #111; }}
  #plan {{ background: #f6f4ef; }}
  p {{ margin: 8px 2px 18px; color: #31404a; font-size: 15px; line-height: 1.45; }}
  #hold {{
    margin: 0 0 10px; border: 1px solid #c5d0dc; background: #fff; color: #1f2933;
    border-radius: 8px; padding: 8px 14px; font: inherit; font-weight: 700; cursor: pointer;
  }}
  #hold[data-paused="1"] {{ background: #b42318; color: #fff; border-color: #b42318; }}
</style>
{hold}
<h2>분석 영상</h2>
<video id="main" src="{main_url}" controls playsinline></video>
<p>{note}</p>
{plan_block}
<script>
const main = document.getElementById("main");
const plan = document.getElementById("plan");
const parent = window.parent;
const cues = {cue_json};
const fired = new Set();
function voiceOn() {{
  const flag = parent.document.getElementById("sw-voice-on");
  return !!(flag && flag.textContent.trim() === "1");
}}
function retarget() {{
  for (let i = 0; i < cues.length; i += 1) {{
    if (cues[i].t < main.currentTime - 0.35) fired.add(i);
    else fired.delete(i);
  }}
}}
function stopAlert() {{
  parent.__swQueue = [];
  const current = parent.__swSource;
  parent.__swSource = null;
  parent.__swPlaying = false;
  if (current) {{
    current.onended = null;
    try {{ current.stop(); }} catch (err) {{}}
  }}
}}
function align() {{
  if (!plan) return;
  if (Math.abs(main.currentTime - plan.currentTime) > 0.08) plan.currentTime = main.currentTime;
}}
main.addEventListener("play", () => {{
  if (plan) {{ plan.playbackRate = main.playbackRate; align(); plan.play(); }}
  retarget();
}});
main.addEventListener("pause", () => {{ if (plan) plan.pause(); }});
main.addEventListener("seeking", align);
main.addEventListener("seeked", () => {{ align(); retarget(); }});
main.addEventListener("timeupdate", () => {{
  if (plan && !main.paused && plan.paused) plan.play();
  if (plan && Math.abs(main.currentTime - plan.currentTime) > 0.2) align();
  if (main.paused || parent.__swAlertPaused || !voiceOn()) return;
  parent.__swQueue = parent.__swQueue || [];
  cues.forEach((cue, index) => {{
    const late = main.currentTime - cue.t;
    if (!fired.has(index) && late >= 0 && late < 1) {{
      fired.add(index);
      parent.__swQueue.push(cue.url);
    }}
  }});
}});
main.addEventListener("ratechange", () => {{ if (plan) plan.playbackRate = main.playbackRate; }});
main.addEventListener("ended", () => {{ if (plan) plan.pause(); }});
const hold = document.getElementById("hold");
if (hold) {{
  if (parent.__swAlertPaused) {{
    hold.textContent = "경보 이어 듣기";
    hold.setAttribute("data-paused", "1");
  }}
  hold.addEventListener("click", () => {{
    parent.__swAlertPaused = !parent.__swAlertPaused;
    if (parent.__swAlertPaused) {{
      stopAlert();
      hold.textContent = "경보 이어 듣기";
      hold.setAttribute("data-paused", "1");
    }} else {{
      hold.textContent = "경보 일시정지";
      hold.removeAttribute("data-paused");
      retarget();
    }}
  }});
}}
</script>
"""
    components.html(page, height=height, scrolling=False)


def _show_watch(slot, frame, minimap) -> None:
    _put_bgr(slot, frame, "인식 영상 위 겹침 히트맵")
    if minimap is not None:
        _put_bgr(slot, minimap, "위에서 본 평면도")


def _section(title: str) -> None:
    st.markdown(f'<p class="result-label">{title}</p>', unsafe_allow_html=True)


def _show_section(path, title: str, caption: str) -> None:
    if path and Path(path).exists():
        _section(title)
        _show_bgr(_imread(path), caption)


def _imread(path):
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _show_bgr(image, caption: str | None = None) -> None:
    _put_bgr(st, image, caption)


def _put_bgr(slot, image, caption: str | None = None) -> None:
    if image is None:
        return
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    try:
        slot.image(rgb, caption=caption, width="stretch")
    except TypeError:
        slot.image(rgb, caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()
else:
    main()
