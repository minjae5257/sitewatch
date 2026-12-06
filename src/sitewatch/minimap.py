from __future__ import annotations

import numpy as np
import cv2

from sitewatch.config import label_of
from sitewatch.heatmap import _splat, colorize
from sitewatch.media import write_image
from sitewatch.risk import RANK, kind_of, zone_radii
from sitewatch.text import draw_texts, text_size

_LEVEL_BGR = {
    "safe": (170, 120, 40),
    "caution": (50, 170, 70),
    "warning": (0, 180, 235),
    "critical": (40, 40, 220),
}
_WEIGHTS = {"caution": 0.45, "warning": 0.8, "critical": 1.0}


class Minimap:
    """발 위치를 올린 평면도. 미터 보정이 있으면 위험 반경과 쌓인 위험도 그린다."""

    def __init__(self, calibration, config: dict, image_shape):
        self.calibration = calibration
        self.config = config
        self.x0, self.y0, self.span_x, self.span_y = _bounds(calibration, image_shape)
        long_side = 1280
        self.scale = long_side / 480.0
        if self.span_x >= self.span_y:
            self.width = long_side
            self.height = max(160, int(round(long_side * self.span_y / self.span_x)))
        else:
            self.height = long_side
            self.width = max(160, int(round(long_side * self.span_x / self.span_y)))
        self.width += self.width % 2
        self.height += self.height % 2
        self.risk = np.zeros((self.height, self.width), np.float32)
        self.image: np.ndarray | None = None

    def accumulate(self, pairs) -> None:
        for pair in pairs:
            weight = _WEIGHTS.get(pair.level, 0.0)
            if weight <= 0:
                continue
            mid = 0.5 * (np.asarray(pair.worker_xy, dtype=float) + np.asarray(pair.equipment_xy, dtype=float))
            px, py = self.to_px(mid)
            if self.calibration is not None and not getattr(self.calibration, "metric", True):
                sigma = float(self._s(18))
            else:
                sigma = max(float(self._s(8)), 0.8 / self.meters_per_px)
            _splat(self.risk, px, py, sigma, weight)

    def draw(self, actors, pairs) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), (246, 244, 239), np.uint8)
        relative = self.calibration is not None and not getattr(self.calibration, "metric", True)
        if not relative:
            self._grid(canvas)
        self._floor_rect(canvas)
        color, norm = colorize(self.risk)
        alpha = (norm.astype(np.float32) / 255.0) * 0.72
        mixed = canvas.astype(np.float32) * (1.0 - alpha[..., None]) + color.astype(np.float32) * alpha[..., None]
        canvas = np.clip(mixed, 0, 255).astype(np.uint8)
        levels = _actor_levels(pairs)
        for actor in actors:
            self._trail(canvas, actor)
        if not relative:
            for actor in actors:
                if kind_of(actor.class_name, self.config) != "worker":
                    self._zones(canvas, actor)
        labels = []
        for actor in actors:
            self._dot(canvas, actor, levels.get(actor.track_id, "safe"), labels)
        canvas = draw_texts(canvas, labels)
        self.image = canvas
        return canvas

    def save(self, path) -> None:
        if self.image is not None:
            write_image(path, self.image)

    def _s(self, value: float) -> int:
        return max(1, int(round(float(value) * self.scale)))

    def to_px(self, xy) -> tuple[int, int]:
        point = np.asarray(xy, dtype=float).reshape(2)
        x = (float(point[0]) - self.x0) / self.span_x * (self.width - 1)
        y = (float(point[1]) - self.y0) / self.span_y * (self.height - 1)
        return int(round(x)), int(round(y))

    @property
    def meters_per_px(self) -> float:
        return self.span_x / float(self.width)

    def _grid(self, canvas: np.ndarray) -> None:
        step = 1.0
        if max(self.span_x, self.span_y) > 40:
            step = 5.0
        elif max(self.span_x, self.span_y) > 18:
            step = 2.0
        x = self.x0 - (self.x0 % step)
        while x <= self.x0 + self.span_x:
            px, _py = self.to_px((x, self.y0))
            cv2.line(canvas, (px, 0), (px, self.height - 1), (228, 224, 218), self._s(1), cv2.LINE_AA)
            x += step
        y = self.y0 - (self.y0 % step)
        while y <= self.y0 + self.span_y:
            _px, py = self.to_px((self.x0, y))
            cv2.line(canvas, (0, py), (self.width - 1, py), (228, 224, 218), self._s(1), cv2.LINE_AA)
            y += step

    def _floor_rect(self, canvas: np.ndarray) -> None:
        if self.calibration is None or self.calibration.mode != "homography":
            return
        corners = [
            self.to_px((0.0, 0.0)),
            self.to_px((self.calibration.width_m, 0.0)),
            self.to_px((self.calibration.width_m, self.calibration.height_m)),
            self.to_px((0.0, self.calibration.height_m)),
        ]
        cv2.polylines(canvas, [np.array(corners, np.int32)], True, (150, 140, 120), self._s(2), cv2.LINE_AA)

    def _trail(self, canvas: np.ndarray, actor) -> None:
        points = [self.to_px(point) for point in list(getattr(actor, "trail", []))[-16:]]
        if len(points) < 2:
            return
        cv2.polylines(canvas, [np.array(points, np.int32)], False, (170, 160, 145), self._s(2), cv2.LINE_AA)

    def _zones(self, canvas: np.ndarray, actor) -> None:
        if self.calibration is None:
            return
        speed = float(np.linalg.norm(np.asarray(actor.velocity, dtype=float)))
        red_m, yellow_m, _awareness = zone_radii(actor.class_name, actor.footprint_radius_m, speed, self.config)
        center = self.to_px(actor.xy)
        yellow_px = max(1, int(round(yellow_m / self.meters_per_px)))
        red_px = max(1, int(round(red_m / self.meters_per_px)))
        thickness = self._s(2)
        if yellow_px > red_px + thickness:
            cv2.circle(canvas, center, yellow_px, (40, 190, 235), thickness, cv2.LINE_AA)
        cv2.circle(canvas, center, red_px, (50, 50, 220), thickness, cv2.LINE_AA)

    def _dot(self, canvas: np.ndarray, actor, level: str, labels: list) -> None:
        center = self.to_px(actor.xy)
        worker = kind_of(actor.class_name, self.config) == "worker"
        radius = self._s(7) if worker else self._s(10)
        color = _LEVEL_BGR["safe"] if worker and level == "safe" else _LEVEL_BGR.get(level, _LEVEL_BGR["safe"])
        if not worker and level == "safe":
            color = (30, 120, 220)
        cv2.circle(canvas, center, radius + self._s(2), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, radius, color, -1, cv2.LINE_AA)
        name = "사람" if worker else label_of(self.config, actor.class_name)
        size = self._s(9)
        stroke = max(1, self._s(2) // 2)
        name_width, _name_height = text_size(name, size)
        text_x = center[0] + radius + self._s(6)
        if text_x + name_width > self.width - self._s(8):
            text_x = max(self._s(8), center[0] - radius - self._s(6) - name_width)
        labels.append((text_x, center[1] - size // 2, name, (30, 36, 46), size, stroke))


def _bounds(calibration, image_shape) -> tuple[float, float, float, float]:
    height, width = image_shape[:2]
    if calibration is None:
        return 0.0, 0.0, float(max(width, 1)), float(max(height, 1))
    if calibration.mode == "homography":
        if getattr(calibration, "metric", True):
            margin = max(1.5, 0.15 * max(float(calibration.width_m), float(calibration.height_m)))
        else:
            margin = 0.08
        return -margin, -margin, float(calibration.width_m) + 2 * margin, float(calibration.height_m) + 2 * margin
    scale = float(calibration.meters_per_pixel)
    return 0.0, 0.0, max(width * scale, 1.0), max(height * scale, 1.0)


def _actor_levels(pairs) -> dict[int, str]:
    levels: dict[int, str] = {}
    for pair in pairs:
        for track_id in (pair.worker_id, pair.equipment_id):
            current = levels.get(track_id, "safe")
            if RANK[pair.level] > RANK[current]:
                levels[track_id] = pair.level
    return levels
