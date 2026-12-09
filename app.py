import csv
import math
import time
from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError
from streamlit_image_coordinates import streamlit_image_coordinates

from coin_detector import detect_coins
from difference_detector import (
    DifferenceDetectionError,
    DifferenceRegion,
    annotate_found_regions,
    detect_differences,
)


st.set_page_config(page_title="한국 동전 인식", page_icon="🪙")

PROJECT_DIRECTORY = Path(__file__).resolve().parent
SAMPLE_DIRECTORY = PROJECT_DIRECTORY / "sample_images" / "coins"
DIFFERENCE_DIRECTORY = PROJECT_DIRECTORY / "sample_images" / "diff"
ANSWER_FILE = SAMPLE_DIRECTORY / "answers.csv"
DENOMINATIONS = (10, 50, 100, 500)
ANSWER_FIELDS = ("n_10", "n_50", "n_100", "n_500", "count", "total_won")
DIFFERENCE_PAIRS = ("diff_01", "diff_02")
GAME_DURATION_SECONDS = 60
CLICK_PADDING = 8


def load_sample_answer(image_name: str) -> dict[str, int]:
    with ANSWER_FILE.open(encoding="utf-8-sig", newline="") as answer_file:
        reader = csv.DictReader(answer_file)
        if reader.fieldnames is None or not set(
            ("file", *ANSWER_FIELDS)
        ).issubset(reader.fieldnames):
            raise ValueError("정답 CSV에 필요한 열이 없습니다.")

        matches = [row for row in reader if row.get("file") == image_name]

    if len(matches) != 1:
        raise ValueError(f"정답 CSV에서 {image_name} 항목을 하나 찾지 못했습니다.")

    try:
        return {field: int(matches[0][field]) for field in ANSWER_FIELDS}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{image_name}의 정답 값이 올바른 정수가 아닙니다.") from error


@lru_cache(maxsize=2)
def load_difference_pair(
    pair_name: str,
) -> tuple[Image.Image, Image.Image, tuple[DifferenceRegion, ...]]:
    if pair_name not in DIFFERENCE_PAIRS:
        raise ValueError(f"지원하지 않는 예제 쌍입니다: {pair_name}")

    image_a_path = DIFFERENCE_DIRECTORY / f"{pair_name}_a.png"
    image_b_path = DIFFERENCE_DIRECTORY / f"{pair_name}_b.png"
    with Image.open(image_a_path) as source_a:
        source_a.load()
        image_a = source_a.convert("RGB")
    with Image.open(image_b_path) as source_b:
        source_b.load()
        image_b = source_b.convert("RGB")

    regions = tuple(detect_differences(image_a, image_b))
    return image_a, image_b, regions


def render_coin_tab() -> None:
    st.write("사진 속 10원, 50원, 100원, 500원 동전을 찾아 합계 금액을 계산합니다.")
    st.caption("입력한 사진은 파일로 저장하지 않고 앱 메모리에서 읽습니다.")

    input_method = st.radio(
        "사진 입력 방법",
        ("예제 사진", "파일 업로드", "카메라 촬영"),
        horizontal=True,
    )

    image_bytes = None
    image_name = None

    if input_method == "예제 사진":
        sample_images = sorted(SAMPLE_DIRECTORY.glob("*.png"))
        if not sample_images:
            st.error(f"예제 사진을 찾을 수 없습니다: {SAMPLE_DIRECTORY}")
            return

        selected_image = st.selectbox(
            "예제 선택",
            sample_images,
            format_func=lambda path: path.name,
        )
        image_bytes = selected_image.read_bytes()
        image_name = selected_image.name
    elif input_method == "파일 업로드":
        uploaded_image = st.file_uploader(
            "동전 사진 선택",
            type=("png", "jpg", "jpeg"),
            accept_multiple_files=False,
        )
        if uploaded_image is not None:
            image_bytes = uploaded_image.getvalue()
            image_name = uploaded_image.name
    else:
        camera_image = st.camera_input("동전 사진 촬영")
        if camera_image is not None:
            image_bytes = camera_image.getvalue()
            image_name = "카메라 사진"

    if image_bytes is None:
        st.info("사진을 선택하거나 촬영하면 미리보기가 표시됩니다.")
        return

    try:
        with Image.open(BytesIO(image_bytes)) as source_image:
            source_image.load()
            preview_image = source_image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("이미지를 읽을 수 없습니다. PNG 또는 JPEG 사진을 선택해 주세요.")
        return

    detections, annotated_image = detect_coins(preview_image)
    st.image(annotated_image, caption=image_name, width="stretch")
    st.caption(f"이미지 크기: {preview_image.width} × {preview_image.height} 픽셀")
    counts = Counter(
        coin.denomination
        for coin in detections
        if coin.denomination is not None
    )
    total = sum(
        denomination * counts[denomination] for denomination in DENOMINATIONS
    )
    unclassified = sum(coin.denomination is None for coin in detections)
    uncertain = sum(coin.uncertain for coin in detections)

    st.subheader("인식 결과")
    result_columns = st.columns(5)
    for column, denomination in zip(result_columns, DENOMINATIONS):
        column.metric(f"{denomination}원", counts[denomination])
    result_columns[4].metric("합계 금액", f"{total:,}원")
    st.write(f"검출된 동전 후보: {len(detections)}개")

    if unclassified:
        st.warning(
            f"액면을 확인하지 못한 동전이 {unclassified}개 있습니다. "
            "합계는 액면을 인식한 동전만 계산했습니다."
        )
    if uncertain:
        st.warning(f"액면 추정이 불확실한 동전: {uncertain}개. 표시된 숫자를 확인해 주세요.")

    if input_method != "예제 사진":
        return
    if image_name is None:
        st.error("예제 사진의 파일명을 확인할 수 없어 정답 비교를 건너뛰었습니다.")
        return

    try:
        answer = load_sample_answer(image_name)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        st.error(f"예제 정답을 읽지 못했습니다: {error}")
        return

    expected_counts = {
        denomination: answer[f"n_{denomination}"]
        for denomination in DENOMINATIONS
    }
    differences = [
        f"{denomination}원: {counts[denomination]}개 "
        f"(정답 {expected_counts[denomination]}개)"
        for denomination in DENOMINATIONS
        if counts[denomination] != expected_counts[denomination]
    ]
    if len(detections) != answer["count"]:
        differences.append(
            f"동전 개수: {len(detections)}개 (정답 {answer['count']}개)"
        )
    if total != answer["total_won"]:
        differences.append(
            f"합계: {total:,}원 (정답 {answer['total_won']:,}원)"
        )
    if unclassified:
        differences.append(f"액면 미확인: {unclassified}개")

    if differences:
        st.error("정답 CSV와 불일치: " + "; ".join(differences))
    else:
        st.success(
            f"정답 CSV와 일치: {len(detections)}개, 합계 {total:,}원"
        )


def _new_game_state(pair_name: str) -> dict[str, object]:
    return {
        "pair_name": pair_name,
        "started_at": None,
        "finished_at": None,
        "found": [],
        "last_click": None,
        "feedback": None,
        "finished": False,
        "attempt": 0,
    }


@st.fragment(run_every="1s")
def render_difference_tab() -> None:
    st.write("두 그림을 비교한 뒤 왼쪽 그림에서 다른 위치를 클릭하세요.")
    pair_name = st.selectbox(
        "예제 쌍",
        DIFFERENCE_PAIRS,
        format_func=lambda name: f"예제 {name[-2:]}",
    )
    try:
        image_a, image_b, regions = load_difference_pair(pair_name)
    except (OSError, DifferenceDetectionError, ValueError) as error:
        st.error(f"예제 이미지를 처리하지 못했습니다: {error}")
        return

    if not regions:
        st.error("차이 위치를 찾지 못했습니다. 예제 이미지를 확인해 주세요.")
        return

    game = st.session_state.get("difference_game")
    if not isinstance(game, dict) or game.get("pair_name") != pair_name:
        game = _new_game_state(pair_name)
        st.session_state["difference_game"] = game

    button_label = "게임 시작" if game["started_at"] is None else "다시 시작"
    if st.button(button_label, key=f"start-{pair_name}"):
        game["started_at"] = time.time()
        game["finished_at"] = None
        game["found"] = []
        game["last_click"] = None
        game["feedback"] = None
        game["finished"] = False
        game["attempt"] = int(game["attempt"]) + 1

    found_indices = set(game["found"])
    display_image = annotate_found_regions(image_a, list(regions), found_indices)
    image_columns = st.columns(2)
    with image_columns[0]:
        st.markdown("**그림 1 — 클릭해서 답하기**")
        click_data = streamlit_image_coordinates(
            display_image,
            width="stretch",
            key=f"diff-image-{pair_name}-{game['attempt']}",
            cursor="crosshair",
        )
    with image_columns[1]:
        st.markdown("**그림 2**")
        st.image(image_b, width="stretch")

    started_at = game["started_at"]
    if isinstance(started_at, (int, float)):
        deadline = started_at + GAME_DURATION_SECONDS
        if not game["finished"] and isinstance(click_data, dict):
            click_timestamp = click_data.get("unix_time")
            if (
                isinstance(click_timestamp, (int, float))
                and click_timestamp != game["last_click"]
            ):
                game["last_click"] = click_timestamp
                click_time = click_timestamp / 1000
                if click_time > deadline:
                    game["finished"] = True
                    game["finished_at"] = deadline
                    game["feedback"] = "expired"
                else:
                    x = click_data.get("x")
                    y = click_data.get("y")
                    display_width = click_data.get("width")
                    display_height = click_data.get("height")
                    if all(
                        isinstance(value, (int, float)) and value > 0
                        for value in (display_width, display_height)
                    ) and isinstance(x, (int, float)) and isinstance(y, (int, float)):
                        image_x = x * image_a.width / display_width
                        image_y = y * image_a.height / display_height
                        hit_index = next(
                            (
                                index
                                for index, region in enumerate(regions)
                                if index not in game["found"]
                                and region.contains(
                                    image_x,
                                    image_y,
                                    padding=CLICK_PADDING,
                                )
                            ),
                            None,
                        )
                        if hit_index is None:
                            game["feedback"] = "wrong"
                        else:
                            game["found"].append(hit_index)
                            if len(game["found"]) == len(regions):
                                game["finished"] = True
                                game["finished_at"] = click_time
                                game["feedback"] = "complete"
                            else:
                                game["feedback"] = "correct"
                    else:
                        game["feedback"] = "invalid_click"

        if not game["finished"] and time.time() >= deadline:
            game["finished"] = True
            game["finished_at"] = deadline
            game["feedback"] = "expired"
        finished_at = game["finished_at"]
        end_time = (
            finished_at
            if isinstance(finished_at, (int, float))
            else time.time()
        )
        remaining = max(0, math.ceil(deadline - end_time))
    else:
        remaining = GAME_DURATION_SECONDS

    st.metric("남은 시간", f"{remaining}초")
    st.write(f"찾은 차이: {len(game['found'])} / {len(regions)}")

    feedback = game["feedback"]
    if feedback == "correct":
        st.success(f"정답입니다! {len(game['found'])}곳을 찾았습니다.")
    elif feedback == "wrong":
        st.error("이 위치에는 차이가 없습니다. 다른 곳을 찾아보세요.")
    elif feedback == "complete":
        st.success(f"모두 찾았습니다! {len(regions)}곳을 제한 시간 안에 찾았습니다.")
    elif feedback == "expired":
        st.warning("시간이 끝났습니다. 다시 시작해 도전할 수 있습니다.")
    elif feedback == "invalid_click":
        st.error("클릭 위치를 읽지 못했습니다. 다시 클릭해 주세요.")
    elif started_at is None:
        st.info(f"차이 {len(regions)}곳을 {GAME_DURATION_SECONDS}초 안에 찾아보세요.")


st.title("한국 동전 인식")
coin_tab, difference_tab = st.tabs(("동전 인식", "틀린 그림 찾기"))
with coin_tab:
    render_coin_tab()
with difference_tab:
    render_difference_tab()
