import csv
from pathlib import Path

import pytest
from PIL import Image

from difference_detector import DifferenceRegion, detect_differences


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
DIFFERENCE_DIRECTORY = PROJECT_DIRECTORY / "sample_images" / "diff"


def _read_answer_boxes(pair_name: str) -> list[DifferenceRegion]:
    with (DIFFERENCE_DIRECTORY / "answers.csv").open(
        encoding="utf-8-sig", newline=""
    ) as answer_file:
        rows = [row for row in csv.DictReader(answer_file) if row["pair"] == pair_name]

    assert len(rows) == 1
    row = rows[0]
    return [
        DifferenceRegion(*(int(value) for value in box.split(",")))
        for box in row["boxes"].split(";")
    ]


@pytest.mark.parametrize("pair_name", ("diff_01", "diff_02"))
def test_detects_each_answered_difference(pair_name: str) -> None:
    with Image.open(DIFFERENCE_DIRECTORY / f"{pair_name}_a.png") as image_a:
        image_a.load()
        reference = image_a.convert("RGB")
    with Image.open(DIFFERENCE_DIRECTORY / f"{pair_name}_b.png") as image_b:
        image_b.load()
        moving = image_b.convert("RGB")

    detected = detect_differences(reference, moving)
    expected = _read_answer_boxes(pair_name)

    with (DIFFERENCE_DIRECTORY / "answers.csv").open(
        encoding="utf-8-sig", newline=""
    ) as answer_file:
        row = next(
            row for row in csv.DictReader(answer_file) if row["pair"] == pair_name
        )
    assert len(detected) == int(row["n_diff"])

    for answer in expected:
        center_x = answer.x + (answer.width - 1) / 2
        center_y = answer.y + (answer.height - 1) / 2
        assert sum(region.contains(center_x, center_y) for region in detected) == 1

    for region in detected:
        center_x = region.x + (region.width - 1) / 2
        center_y = region.y + (region.height - 1) / 2
        assert sum(answer.contains(center_x, center_y) for answer in expected) == 1


def test_click_tolerance_is_eight_pixels() -> None:
    region = DifferenceRegion(x=10, y=20, width=30, height=40)

    assert region.contains(2, 20)
    assert not region.contains(1, 20)
    assert region.contains(47, 20)
    assert not region.contains(48, 20)
