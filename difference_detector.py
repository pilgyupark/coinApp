from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw


class DifferenceDetectionError(ValueError):
    pass


@dataclass(frozen=True)
class DifferenceRegion:
    x: int
    y: int
    width: int
    height: int

    def contains(self, x: float, y: float, padding: int = 8) -> bool:
        return (
            self.x - padding <= x <= self.x + self.width - 1 + padding
            and self.y - padding <= y <= self.y + self.height - 1 + padding
        )


def _align_images(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    gray_reference = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    gray_moving = cv2.cvtColor(moving, cv2.COLOR_RGB2GRAY)
    detector = cv2.SIFT_create(nfeatures=2000)
    keypoints_reference, descriptors_reference = detector.detectAndCompute(
        gray_reference, None
    )
    keypoints_moving, descriptors_moving = detector.detectAndCompute(
        gray_moving, None
    )
    if descriptors_reference is None or descriptors_moving is None:
        raise DifferenceDetectionError("이미지 정렬에 필요한 특징점을 찾지 못했습니다.")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    candidates = matcher.knnMatch(descriptors_moving, descriptors_reference, k=2)
    good_matches = [
        match
        for pair in candidates
        if len(pair) == 2
        for match, neighbor in [pair]
        if match.distance < 0.75 * neighbor.distance
    ]
    if len(good_matches) < 6:
        raise DifferenceDetectionError("두 이미지에서 공통 특징점을 충분히 찾지 못했습니다.")

    moving_points = np.float32(
        [keypoints_moving[match.queryIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)
    reference_points = np.float32(
        [keypoints_reference[match.trainIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)
    transform, inliers = cv2.estimateAffinePartial2D(
        moving_points,
        reference_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=3,
    )
    if transform is None or inliers is None or int(inliers.sum()) < 6:
        raise DifferenceDetectionError("이미지 정렬에 실패했습니다.")

    height, width = reference.shape[:2]
    return cv2.warpAffine(
        moving,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def detect_differences(
    reference_image: Image.Image, moving_image: Image.Image
) -> list[DifferenceRegion]:
    reference = np.asarray(reference_image.convert("RGB"))
    moving = np.asarray(moving_image.convert("RGB"))
    if reference.shape != moving.shape:
        raise DifferenceDetectionError("비교할 두 이미지의 크기가 서로 다릅니다.")

    aligned = _align_images(reference, moving)
    color_delta = np.max(cv2.absdiff(reference, aligned), axis=2)
    _, mask = cv2.threshold(color_delta, 20, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = [
        DifferenceRegion(
            x=int(x),
            y=int(y),
            width=int(width),
            height=int(height),
        )
        for x, y, width, height, area in stats[1:]
        if area >= 100
    ]
    return sorted(regions, key=lambda region: (region.y, region.x))


def annotate_found_regions(
    image: Image.Image,
    regions: list[DifferenceRegion],
    found_indices: set[int],
) -> Image.Image:
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    for index in sorted(found_indices):
        region = regions[index]
        draw.rectangle(
            (
                region.x,
                region.y,
                region.x + region.width - 1,
                region.y + region.height - 1,
            ),
            outline=(25, 170, 75),
            width=4,
        )
    return annotated
