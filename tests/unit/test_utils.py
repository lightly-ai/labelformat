from pathlib import Path
from typing import List, Tuple
from uuid import uuid4

import fsspec
import PIL.Image
import pytest

from labelformat.utils import (
    ImageDimensionError,
    get_image_dimensions,
    get_images_from_folder,
    get_jpeg_dimensions,
    get_png_dimensions,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


def test_get_jpeg_dimensions() -> None:
    image_path = FIXTURES_DIR / "instance_segmentation/YOLOv8/images/000000109005.jpg"
    width, height = get_jpeg_dimensions(image_path)
    assert width == 640
    assert height == 428


def test_get_jpeg_dimensions__baseline(tmp_path: Path) -> None:
    # Tests SOF0 (0xC0) - Baseline DCT.
    jpeg_path = tmp_path / "baseline.jpg"
    _create_test_jpeg(path=jpeg_path, size=(800, 600))

    width, height = get_jpeg_dimensions(jpeg_path)
    assert width == 800
    assert height == 600


def test_get_jpeg_dimensions__progressive(tmp_path: Path) -> None:
    # Tests SOF2 (0xC2) - Progressive DCT with DHT markers before SOF.
    jpeg_path = tmp_path / "progressive.jpg"
    _create_test_jpeg(path=jpeg_path, size=(1920, 1440), progressive=True)

    width, height = get_jpeg_dimensions(jpeg_path)
    assert width == 1920
    assert height == 1440


def test_get_jpeg_dimensions__optimized(tmp_path: Path) -> None:
    # Tests SOF0 (0xC0) with custom Huffman tables (more DHT markers before SOF).
    jpeg_path = tmp_path / "optimized.jpg"
    _create_test_jpeg(path=jpeg_path, size=(1024, 768), optimize=True)

    width, height = get_jpeg_dimensions(jpeg_path)
    assert width == 1024
    assert height == 768


def test_get_jpeg_dimensions__progressive_optimized(tmp_path: Path) -> None:
    # Tests SOF2 (0xC2) with custom Huffman tables.
    jpeg_path = tmp_path / "progressive_optimized.jpg"
    _create_test_jpeg(
        path=jpeg_path, size=(2048, 1536), progressive=True, optimize=True
    )

    width, height = get_jpeg_dimensions(jpeg_path)
    assert width == 2048
    assert height == 1536


def test_get_jpeg_dimensions__nonexistent_file() -> None:
    with pytest.raises(ImageDimensionError):
        get_jpeg_dimensions(Path("nonexistent.jpg"))


def test_get_jpeg_dimensions__invalid_format() -> None:
    yaml_file = FIXTURES_DIR / "object_detection/YOLOv8/example.yaml"
    with pytest.raises(ImageDimensionError):
        get_jpeg_dimensions(yaml_file)


@pytest.mark.parametrize(
    "content",
    [
        # Only zeros, as in a file whose content was lost.
        b"\x00" * 16,
        # A 16x16 frame header without the start of a JPEG file.
        b"\x00\x00\xff\xc0\x00\x11\x08\x00\x10\x00\x10",
        # Cut off after a marker, and inside of the frame header.
        b"\xff\xd8\xff\xe0",
        b"\xff\xd8\xff\xc0\x00\x11\x08\x00\x10",
        # Data that is not a marker, followed by the bytes of a 16x16 frame header.
        b"\xff\xd8\x00\x00\x00\x02\xff\xc0\x00\x11\x08\x00\x10\x00\x10",
    ],
)
def test_get_jpeg_dimensions__invalid_segments(tmp_path: Path, content: bytes) -> None:
    jpeg_path = tmp_path / "broken.jpg"
    jpeg_path.write_bytes(content)

    with pytest.raises(ImageDimensionError):
        get_jpeg_dimensions(jpeg_path)


def test_get_png_dimensions() -> None:
    png_path = FIXTURES_DIR / "image_file_loading/0001.png"
    width, height = get_png_dimensions(png_path)
    assert width == 278
    assert height == 181


def test_get_png_dimensions__nonexistent_file() -> None:
    with pytest.raises(ImageDimensionError):
        get_png_dimensions(Path("nonexistent.png"))


def test_get_png_dimensions__invalid_format() -> None:
    yaml_file = FIXTURES_DIR / "object_detection/YOLOv8/example.yaml"
    with pytest.raises(ImageDimensionError):
        get_png_dimensions(yaml_file)


def test_get_image_dimensions__jpeg() -> None:
    jpeg_path = FIXTURES_DIR / "instance_segmentation/YOLOv8/images/000000109005.jpg"
    width, height = get_image_dimensions(jpeg_path)
    assert width == 640
    assert height == 428


def test_get_image_dimensions__jpeg_second_file() -> None:
    jpeg_path = FIXTURES_DIR / "instance_segmentation/YOLOv8/images/000000036086.jpg"
    width, height = get_image_dimensions(jpeg_path)
    assert width == 482
    assert height == 640


def test_get_image_dimensions__png() -> None:
    png_path = FIXTURES_DIR / "image_file_loading/0001.png"
    width, height = get_image_dimensions(png_path)
    assert width == 278
    assert height == 181


def test_get_image_dimensions__unsupported_format() -> None:
    yaml_file = FIXTURES_DIR / "object_detection/YOLOv8/example.yaml"
    with pytest.raises(Exception):
        get_image_dimensions(yaml_file)


def test_get_image_dimensions__memory_uri() -> None:
    image_uri = f"memory://{uuid4().hex}/image.jpg"

    image = PIL.Image.new("RGB", (123, 77), color="red")
    with fsspec.open(image_uri, "wb") as file:
        image.save(file, "JPEG")

    width, height = get_image_dimensions(image_uri)
    assert width == 123
    assert height == 77


def test_get_image_dimensions__corrupt_image_raises_image_dimension_error() -> None:
    image_uri = f"memory://{uuid4().hex}/broken.jpg"
    with fsspec.open(image_uri, "wb") as file:
        file.write(b"this is not a valid jpeg")

    with pytest.raises(ImageDimensionError) as exc_info:
        get_image_dimensions(image_uri)
    assert exc_info.value.path == image_uri


def test_get_images_from_folder__memory_uri() -> None:
    root_uri = f"memory://{uuid4().hex}/dataset"
    image_a = f"{root_uri}/a.jpg"
    image_b = f"{root_uri}/nested/b.png"
    text_file = f"{root_uri}/nested/readme.txt"

    with fsspec.open(image_a, "wb") as file:
        PIL.Image.new("RGB", (100, 50), color="blue").save(file, "JPEG")
    with fsspec.open(image_b, "wb") as file:
        PIL.Image.new("RGB", (12, 34), color="green").save(file, "PNG")
    with fsspec.open(text_file, "w") as file:
        file.write("not an image")

    images = list(get_images_from_folder(root_uri))
    assert len(images) == 2

    by_filename = {image.filename: image for image in images}
    assert set(by_filename.keys()) == {"a.jpg", "nested/b.png"}
    assert (by_filename["a.jpg"].width, by_filename["a.jpg"].height) == (100, 50)
    assert (by_filename["nested/b.png"].width, by_filename["nested/b.png"].height) == (
        12,
        34,
    )


def test_get_images_from_folder__corrupt_image_reraises_by_default() -> None:
    root_uri = f"memory://{uuid4().hex}/dataset"
    with fsspec.open(f"{root_uri}/good.jpg", "wb") as file:
        PIL.Image.new("RGB", (10, 20), color="blue").save(file, "JPEG")
    with fsspec.open(f"{root_uri}/broken.jpg", "wb") as file:
        file.write(b"not a valid jpeg")

    with pytest.raises(ImageDimensionError):
        list(get_images_from_folder(root_uri))


def test_get_images_from_folder__on_error_hook_skips_corrupt_images() -> None:
    root_uri = f"memory://{uuid4().hex}/dataset"
    with fsspec.open(f"{root_uri}/good.jpg", "wb") as file:
        PIL.Image.new("RGB", (10, 20), color="blue").save(file, "JPEG")
    with fsspec.open(f"{root_uri}/broken.jpg", "wb") as file:
        file.write(b"not a valid jpeg")

    errors: List[Tuple[Path, ImageDimensionError]] = []
    images = list(
        get_images_from_folder(
            root_uri, on_error=lambda path, error: errors.append((path, error))
        )
    )

    assert len(images) == 1
    assert images[0].filename == "good.jpg"
    assert len(errors) == 1
    error_path, error = errors[0]
    assert Path(error_path).name == "broken.jpg"
    assert isinstance(error, ImageDimensionError)


def _create_test_jpeg(
    path: Path,
    size: Tuple[int, int],
    progressive: bool = False,
    optimize: bool = False,
) -> None:
    img = PIL.Image.new("RGB", size, color="red")
    img.save(path, "JPEG", progressive=progressive, optimize=optimize)
