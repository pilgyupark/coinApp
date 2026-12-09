import csv
from collections import Counter
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from coin_detector import detect_coins


st.set_page_config(page_title="한국 동전 인식", page_icon="🪙")

SAMPLE_DIRECTORY = Path(__file__).resolve().parent / "sample_images" / "coins"
ANSWER_FILE = SAMPLE_DIRECTORY / "answers.csv"
DENOMINATIONS = (10, 50, 100, 500)
ANSWER_FIELDS = ("n_10", "n_50", "n_100", "n_500", "count", "total_won")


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

st.title("한국 동전 인식")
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
        st.stop()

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
else:
    try:
        with Image.open(BytesIO(image_bytes)) as source_image:
            source_image.load()
            preview_image = source_image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("이미지를 읽을 수 없습니다. PNG 또는 JPEG 사진을 선택해 주세요.")
    else:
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

        if input_method == "예제 사진":
            if image_name is None:
                st.error("예제 사진의 파일명을 확인할 수 없어 정답 비교를 건너뛰었습니다.")
            else:
                try:
                    answer = load_sample_answer(image_name)
                except (OSError, UnicodeError, csv.Error, ValueError) as error:
                    st.error(f"예제 정답을 읽지 못했습니다: {error}")
                else:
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
                            f"정답 CSV와 일치: {len(detections)}개, "
                            f"합계 {total:,}원"
                        )
