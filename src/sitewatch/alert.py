from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from sitewatch.heatmap import colorize
from sitewatch.text import draw_texts


@dataclass
class DangerAlert:
    image: np.ndarray | None
    headline: str
    lines: list[str]
    reading: str
    limit: str


def build_danger_alert(grid, events: list[dict]) -> DangerAlert:
    """경고·위험으로 올라간 쌍만 경보로 만든다. 보행 경로는 그리지 않는다."""
    rows = list(events or [])
    warned = [row for row in rows if _rank(row) >= 2]
    image = _mark(grid) if warned else None
    if any(_rank(row) >= 3 for row in warned):
        headline = "위험 경보가 있습니다."
    elif warned:
        headline = "경고 경보가 있습니다."
    else:
        headline = "경고 이상으로 올라간 위험 경보는 없습니다."
    shown = warned[:8]
    lines = [_line(row) for row in shown]
    hidden = len(warned) - len(shown)
    if hidden > 0:
        lines.append(f"외 {hidden}건은 사건 목록에 있습니다.")
    if not warned:
        reading = "이번 영상에서 사람과 중장비의 등급이 경고나 위험으로 올라간 순간이 없습니다."
    elif image is None:
        reading = "경보는 한 쌍의 등급이 경고나 위험으로 올라간 순간입니다. 같은 쌍이 더 높은 등급이 되면 한 줄이 더 남습니다."
    else:
        reading = (
            "경보는 한 쌍의 등급이 경고나 위험으로 올라간 순간입니다. "
            "같은 쌍이 더 높은 등급이 되면 한 줄이 더 남습니다. "
            "빨간 테두리는 그 기록이 히트맵에 쌓인 자리입니다."
        )
    limit = "이 경보는 이번 영상에서 검출된 사람과 중장비, 설정한 위험 반경으로 만든 것입니다. 유도자, 출입 금지, 작업계획서를 대신하지 않습니다."
    return DangerAlert(image=image, headline=headline, lines=lines, reading=reading, limit=limit)


def _rank(event: dict) -> int:
    grade = str(event.get("등급") or "")
    if grade in ("위험", "critical"):
        return 3
    if grade in ("경고", "warning"):
        return 2
    return 0


def _line(event: dict) -> str:
    second = event.get("시각_초")
    when = "시각 없음" if second is None else f"{float(second):.1f}초"
    worker = event.get("근로자ID")
    who = "근로자" if worker is None else f"근로자 {worker}"
    machine = event.get("장비") or "중장비"
    parts = [when, str(event.get("등급") or ""), who, str(machine)]
    distance = event.get("거리_m")
    if distance is not None:
        parts.append(f"간격 {float(distance):.1f}m")
    reason = event.get("이유") or ""
    if reason:
        parts.append(str(reason))
    ttc = event.get("충돌예상_초")
    if ttc is not None:
        parts.append(f"충돌예상 {float(ttc):.1f}초")
    enter = event.get("진입예상_초")
    if enter is not None:
        parts.append(f"진입예상 {float(enter):.1f}초")
    return " · ".join(parts)


def _mark(grid) -> np.ndarray | None:
    if grid is None:
        return None
    risk = np.asarray(grid, dtype=np.float32)
    if risk.ndim != 2 or risk.size == 0 or float(risk.max()) <= 1e-8:
        return None
    color, norm = colorize(risk)
    mask = np.zeros(norm.shape, np.uint8)
    mask[norm >= 160] = 255
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width * height < 64:
            continue
        boxes.append((x, y, width, height, float(cv2.contourArea(contour))))
    if not boxes:
        return None
    boxes.sort(key=lambda item: item[4], reverse=True)
    image = color.copy()
    labels = []
    for x, y, width, height, _area in boxes[:5]:
        cv2.rectangle(image, (x, y), (x + width, y + height), (40, 40, 220), 3, cv2.LINE_AA)
        labels.append((x, max(0, y - 28), "위험", (255, 255, 255), 22, 2))
    return draw_texts(image, labels)
