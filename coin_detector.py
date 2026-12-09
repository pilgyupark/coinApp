from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CoinDetection:
    x: int
    y: int
    radius: int
    denomination: int | None
    uncertain: bool


@lru_cache(maxsize=1)
def _digit_templates() -> dict[str, tuple[np.ndarray, ...]]:
    templates: dict[str, list[np.ndarray]] = {"1": [], "5": []}
    for digit in templates:
        for font in range(7):
            for scale in (1.0, 1.2, 1.4):
                for thickness in (2, 3, 4):
                    canvas = np.zeros((80, 80), dtype=np.uint8)
                    cv2.putText(
                        canvas,
                        digit,
                        (8, 63),
                        font,
                        scale,
                        255,
                        thickness,
                        cv2.LINE_8,
                    )
                    normalized = _normalize_glyph(canvas)
                    if normalized is not None:
                        templates[digit].append(_largest_contour(normalized))
    return {digit: tuple(contours) for digit, contours in templates.items()}


def _normalize_glyph(binary: np.ndarray) -> np.ndarray | None:
    points = cv2.findNonZero(binary)
    if points is None:
        return None

    x, y, width, height = cv2.boundingRect(points)
    glyph = binary[y : y + height, x : x + width]
    scale = min(44 / width, 52 / height)
    resized = cv2.resize(
        glyph,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_NEAREST,
    )
    normalized = np.zeros((64, 64), dtype=np.uint8)
    top = (64 - resized.shape[0]) // 2
    left = (64 - resized.shape[1]) // 2
    normalized[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return normalized


def _largest_contour(binary: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea)


def _large_digit_boxes(
    gray: np.ndarray, x: int, y: int, radius: int
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    extent = max(8, round(radius * 0.48))
    left = max(0, x - extent)
    right = min(gray.shape[1], x + extent)
    top = max(0, y - extent)
    bottom = min(gray.shape[0], y + extent)
    crop = gray[top:bottom, left:right]
    if crop.size == 0:
        return np.empty((0, 0), dtype=np.uint8), []

    block_size = min(31, min(crop.shape) // 2 * 2 - 1)
    if block_size < 3:
        return np.empty((0, 0), dtype=np.uint8), []

    binary = cv2.adaptiveThreshold(
        crop,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        5,
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    min_area = max(12, round(binary.size * 0.025))
    min_height = round(crop.shape[0] * 0.32)
    boxes = [
        (int(x0), int(y0), int(width), int(height))
        for x0, y0, width, height, area in stats[1:]
        if area >= min_area and height >= min_height
    ]
    return binary, sorted(boxes)


def _classify_silver_coin(
    gray: np.ndarray, x: int, y: int, radius: int
) -> tuple[int | None, bool]:
    binary, boxes = _large_digit_boxes(gray, x, y, radius)
    if len(boxes) == 2:
        return 50, False
    if len(boxes) != 3:
        return None, True

    left, top, width, height = boxes[0]
    first_digit = binary[top : top + height, left : left + width]
    normalized = _normalize_glyph(first_digit)
    if normalized is None:
        return None, True

    contour = _largest_contour(normalized)
    templates = _digit_templates()
    scores = {
        digit: min(
            cv2.matchShapes(contour, template, cv2.CONTOURS_MATCH_I1, 0)
            for template in digit_contours
        )
        for digit, digit_contours in templates.items()
    }
    ranked = sorted(scores.items(), key=lambda item: item[1])
    if ranked[1][1] - ranked[0][1] >= 0.035:
        return (100 if ranked[0][0] == "1" else 500), False

    return (500 if radius >= 112 else 100), True


def detect_coins(image: Image.Image) -> tuple[list[CoinDetection], Image.Image]:
    rgb = np.asarray(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    min_dimension = min(gray.shape)
    blurred = cv2.medianBlur(gray, 7)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, round(min_dimension * 0.1)),
        param1=100,
        param2=34,
        minRadius=max(20, round(min_dimension * 0.07)),
        maxRadius=max(21, round(min_dimension * 0.15)),
    )

    detections: list[CoinDetection] = []
    if circles is not None:
        for circle_x, circle_y, circle_radius in circles[0]:
            x, y, radius = round(circle_x), round(circle_y), round(circle_radius)
            color_mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(color_mask, (x, y), max(1, round(radius * 0.5)), 255, -1)
            hue, saturation, _ = cv2.mean(hsv, mask=color_mask)[:3]
            if saturation >= 60 and 3 <= hue <= 25:
                denomination, uncertain = 10, False
            else:
                denomination, uncertain = _classify_silver_coin(gray, x, y, radius)
            detections.append(CoinDetection(x, y, radius, denomination, uncertain))

    detections.sort(key=lambda coin: (coin.y, coin.x))
    annotated_bgr = bgr.copy()
    for coin in detections:
        cv2.circle(annotated_bgr, (coin.x, coin.y), coin.radius, (40, 190, 40), 3)
        cv2.circle(annotated_bgr, (coin.x, coin.y), 4, (30, 30, 230), -1)
        label = "?" if coin.denomination is None else str(coin.denomination)
        cv2.putText(
            annotated_bgr,
            label,
            (coin.x - coin.radius // 2, coin.y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return detections, Image.fromarray(annotated_rgb)
