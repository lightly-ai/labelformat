from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, TypedDict, Union

import PIL.Image
import pytest
import yaml

from labelformat.errors import YOLOLabelError
from labelformat.formats.labelformat import LabelformatObjectDetectionInput
from labelformat.formats.yolov8 import (
    YOLOv8InstanceSegmentationInput,
    YOLOv8InstanceSegmentationOutput,
    YOLOv8ObjectDetectionInput,
    YOLOv8ObjectDetectionOutput,
    _YOLOv8BaseInput,
)
from labelformat.model.bounding_box import BoundingBox, BoundingBoxFormat
from labelformat.model.category import Category
from labelformat.model.image import Image
from labelformat.model.instance_segmentation import (
    ImageInstanceSegmentation,
    InstanceSegmentationInput,
    SingleInstanceSegmentation,
)
from labelformat.model.multipolygon import MultiPolygon, Point
from labelformat.model.object_detection import (
    ImageObjectDetection,
    SingleObjectDetection,
)
from labelformat.utils import ImageDimensionError


class YOLOv8Config(TypedDict, total=False):
    path: str
    train: str
    valid: str
    test: str
    nc: int
    names: Union[Dict[int, str], List[str]]


@pytest.fixture
def expected_categories() -> List[Category]:
    return [
        Category(id=0, name="person"),
        Category(id=1, name="dog"),
        Category(id=2, name="cat"),
    ]


@pytest.fixture
def config_file_factory(tmp_path: Path) -> Callable[[Union[YOLOv8Config, str]], Path]:
    """Factory fixture to create config files with different formats."""

    def _create_config(config_data: Union[YOLOv8Config, str]) -> Path:
        config_file = tmp_path / "config.yaml"

        if isinstance(config_data, str):
            with config_file.open("w") as f:
                f.write(config_data)
        else:
            with config_file.open("w") as f:
                yaml.safe_dump(config_data, f)

        return config_file

    return _create_config


class Test_YOLOv8BaseInput:
    class Test_GetCategories:
        def test_extracts_categories_from_dict_format(
            self,
            config_file_factory: Callable[[Union[YOLOv8Config, str]], Path],
            expected_categories: List[Category],
        ) -> None:
            config: YOLOv8Config = {
                "path": ".",
                "train": "images",
                "names": {0: "person", 1: "dog", 2: "cat"},
            }
            config_file = config_file_factory(config)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            categories = list(input_obj.get_categories())
            assert categories == expected_categories

        def test_extracts_categories_from_list_format(
            self,
            config_file_factory: Callable[[Union[YOLOv8Config, str]], Path],
            expected_categories: List[Category],
        ) -> None:
            config: YOLOv8Config = {
                "path": ".",
                "train": "images",
                "names": ["person", "dog", "cat"],
            }
            config_file = config_file_factory(config)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            categories = list(input_obj.get_categories())
            assert categories == expected_categories

        def test_extracts_categories_from_yaml_block_format(
            self,
            config_file_factory: Callable[[Union[YOLOv8Config, str]], Path],
            expected_categories: List[Category],
        ) -> None:
            config = """
            path: .
            train: images
            names:
              - person
              - dog
              - cat
            """
            config_file = config_file_factory(config)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            categories = list(input_obj.get_categories())
            assert categories == expected_categories

        def test_raises_error_for_invalid_names_format(
            self, config_file_factory: Callable[[Union[YOLOv8Config, str]], Path]
        ) -> None:
            config = {
                "path": ".",
                "train": "images",
                "names": 123,  # Invalid format will make mypy raise an error
            }
            config_file = config_file_factory(config)  # type: ignore[arg-type]

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            with pytest.raises(TypeError):  # Will fail when trying to use len() on int
                list(input_obj.get_categories())

    def test_get_images__reraises_by_default(self, tmp_path: Path) -> None:
        config_file = _make_on_error_dataset(tmp_path)
        input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
        with pytest.raises(ImageDimensionError):
            list(input_obj.get_images())

    def test_get_images__on_error_hook_skips_unreadable_image(
        self, tmp_path: Path
    ) -> None:
        config_file = _make_on_error_dataset(tmp_path)
        input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")

        errors: List[Tuple[Path, ImageDimensionError]] = []
        input_obj.on_error = lambda path, error: errors.append((path, error))

        images = list(input_obj.get_images())
        assert [img.filename for img in images] == ["good.jpg"]
        assert len(errors) == 1
        assert Path(errors[0][0]).name == "broken.jpg"
        assert isinstance(errors[0][1], ImageDimensionError)

    class Test_RootDir:
        def test_resolves_root_dir_with_explicit_path(self, tmp_path: Path) -> None:
            dataset_dir = tmp_path / "dataset"
            dataset_dir.mkdir()

            config = {"path": ".", "train": "images", "names": ["person"]}
            config_file = dataset_dir / "config.yaml"
            with config_file.open("w") as f:
                yaml.safe_dump(config, f)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            assert input_obj._root_dir() == dataset_dir

        def test_resolves_root_dir_without_path(self, tmp_path: Path) -> None:
            dataset_dir = tmp_path / "dataset"
            dataset_dir.mkdir()

            config = {"train": "images", "names": ["person"]}
            config_file = dataset_dir / "config.yaml"
            with config_file.open("w") as f:
                yaml.safe_dump(config, f)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            assert input_obj._root_dir() == dataset_dir

    class Test_LabelsDir:
        def test_resolves_labels_dir_relative_to_path(
            self, config_file_factory: Callable[[Union[YOLOv8Config, str]], Path]
        ) -> None:
            config: YOLOv8Config = {
                "path": "../datasets/coco8",
                "train": "images/train",
                "names": ["person"],
            }
            config_file = config_file_factory(config)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            expected = config_file.parent / "../datasets/coco8/labels/train"
            assert input_obj._labels_dir() == expected

        def test_resolves_labels_dir_for_absolute_path(
            self, config_file_factory: Callable[[Union[YOLOv8Config, str]], Path]
        ) -> None:
            config: YOLOv8Config = {
                "path": ".",
                "train": "../train/images",
                "names": ["head", "helmet", "person"],
            }
            config_file = config_file_factory(config)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            expected = config_file.parent / "../train/labels"
            assert input_obj._labels_dir() == expected

        def test_resolves_labels_dir_with_images_in_path(
            self, config_file_factory: Callable[[Union[YOLOv8Config, str]], Path]
        ) -> None:
            config: YOLOv8Config = {
                "path": "mydataset/images/dataset1",
                "train": "images/train",
                "names": ["person"],
            }
            config_file = config_file_factory(config)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            expected = config_file.parent / "mydataset/images/dataset1/labels/train"
            assert input_obj._labels_dir() == expected

        def test_resolves_labels_dir_without_path(
            self, config_file_factory: Callable[[Union[YOLOv8Config, str]], Path]
        ) -> None:
            config: YOLOv8Config = {
                "train": "images/train",
                "names": ["person"],
            }
            config_file = config_file_factory(config)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")
            expected = config_file.parent / "labels/train"
            assert input_obj._labels_dir() == expected

    class Test_MultilevelPaths:
        def test_handles_relative_paths_with_dot_notation(self, tmp_path: Path) -> None:
            dataset_root = tmp_path / "dataset"
            for split in ["train", "valid", "test"]:
                (dataset_root / split / "images").mkdir(parents=True)
                (dataset_root / split / "labels").mkdir(parents=True)

            config: YOLOv8Config = {
                "train": "./train/images",
                "valid": "./valid/images",
                "test": "./test/images",
                "names": ["person"],
            }
            config_file = dataset_root / "data.yaml"
            with config_file.open("w") as f:
                yaml.safe_dump(config, f)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")

            assert input_obj._root_dir() == dataset_root
            assert input_obj._images_dir() == dataset_root / "train" / "images"
            assert input_obj._labels_dir() == dataset_root / "train" / "labels"

        def test_handles_relative_paths(self, tmp_path: Path) -> None:
            dataset_root = tmp_path / "dataset"
            for split in ["train", "valid", "test"]:
                (dataset_root / split / "images").mkdir(parents=True)
                (dataset_root / split / "labels").mkdir(parents=True)

            config: YOLOv8Config = {
                "train": "../train/images",
                "valid": "../valid/images",
                "test": "../test/images",
                "names": ["person"],
            }
            config_file = dataset_root / "data.yaml"
            with config_file.open("w") as f:
                yaml.safe_dump(config, f)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")

            assert input_obj._root_dir() == dataset_root
            assert input_obj._images_dir() == dataset_root / "train" / "images"
            assert input_obj._labels_dir() == dataset_root / "train" / "labels"

        def test_preserves_parent_dir_references_when_directory_exists(
            self, tmp_path: Path
        ) -> None:
            parent_dir = tmp_path / "parent"
            parent_dir.mkdir()

            dataset_dir = parent_dir / "dataset"
            dataset_dir.mkdir()

            target_images_dir = parent_dir / "images"
            target_images_dir.mkdir()

            target_labels_dir = parent_dir / "labels"
            target_labels_dir.mkdir()

            config: YOLOv8Config = {
                "path": ".",
                "train": "../images",  # This is intentionally using ../ to go up to parent/images
                "names": ["person"],
            }
            config_file = dataset_dir / "config.yaml"
            with config_file.open("w") as f:
                yaml.safe_dump(config, f)

            input_obj = _YOLOv8BaseInput(input_file=config_file, input_split="train")

            assert input_obj._root_dir() == dataset_dir
            # Use .resolve() to normalize the path for comparison
            assert (
                input_obj._images_dir().resolve() == (parent_dir / "images").resolve()
            )
            assert (
                input_obj._labels_dir().resolve() == (parent_dir / "labels").resolve()
            )


def _make_on_error_dataset(tmp_path: Path) -> Path:
    """Create a YOLOv8 dataset with one valid and one corrupt image."""
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    PIL.Image.new("RGB", (10, 20), color="blue").save(images_dir / "good.jpg", "JPEG")
    (images_dir / "broken.jpg").write_bytes(b"not a valid jpeg")

    config: YOLOv8Config = {"train": "images", "names": ["person"]}
    config_file = tmp_path / "data.yaml"
    with config_file.open("w") as f:
        yaml.safe_dump(config, f)
    return config_file


class TestYOLOv8MissingLabelFile:
    @pytest.mark.parametrize(
        "include_images_without_label_file, expected",
        [
            (True, [("background.jpg", 0), ("labeled.jpg", 1)]),
            (False, [("labeled.jpg", 1)]),
        ],
    )
    def test_object_detection__image_without_label_file(
        self,
        tmp_path: Path,
        include_images_without_label_file: bool,
        expected: List[Tuple[str, int]],
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line="0 0.5 0.5 0.2 0.2\n"
        )

        labels = list(
            YOLOv8ObjectDetectionInput(
                input_file=config_file,
                input_split="train",
                include_images_without_label_file=include_images_without_label_file,
            ).get_labels()
        )

        assert [
            (label.image.filename, len(label.objects)) for label in labels
        ] == expected

    @pytest.mark.parametrize(
        "include_images_without_label_file, expected",
        [
            (True, [("background.jpg", 0), ("labeled.jpg", 1)]),
            (False, [("labeled.jpg", 1)]),
        ],
    )
    def test_instance_segmentation__image_without_label_file(
        self,
        tmp_path: Path,
        include_images_without_label_file: bool,
        expected: List[Tuple[str, int]],
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line="0 0.1 0.1 0.5 0.1 0.5 0.5\n"
        )

        labels = list(
            YOLOv8InstanceSegmentationInput(
                input_file=config_file,
                input_split="train",
                include_images_without_label_file=include_images_without_label_file,
            ).get_labels()
        )

        assert [
            (label.image.filename, len(label.objects)) for label in labels
        ] == expected


def test_yolov8_instance_segmentation_input__blank_lines(tmp_path: Path) -> None:
    config_file = _make_dataset_with_background_image(
        tmp_path=tmp_path, label_line="0 0.1 0.1 0.5 0.1 0.5 0.5\n\n  \n"
    )

    labels = list(
        YOLOv8InstanceSegmentationInput(
            input_file=config_file, input_split="train"
        ).get_labels()
    )

    assert [(label.image.filename, len(label.objects)) for label in labels] == [
        ("labeled.jpg", 1)
    ]


def _make_dataset_with_background_image(tmp_path: Path, label_line: str) -> Path:
    """Create a YOLOv8 dataset where only labeled.jpg has a label file."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    PIL.Image.new("RGB", (10, 20)).save(images_dir / "labeled.jpg", "JPEG")
    PIL.Image.new("RGB", (10, 20)).save(images_dir / "background.jpg", "JPEG")
    (labels_dir / "labeled.txt").write_text(label_line)

    config: YOLOv8Config = {"train": "images", "names": ["person"]}
    config_file = tmp_path / "data.yaml"
    with config_file.open("w") as f:
        yaml.safe_dump(config, f)
    return config_file


def _read_detections(config_file: Path) -> List[SingleObjectDetection]:
    """Return the objects of labeled.jpg."""
    labels = YOLOv8ObjectDetectionInput(
        input_file=config_file, input_split="train"
    ).get_labels()
    return [obj for label in labels for obj in label.objects]


class TestYOLOv8ObjectDetectionInputLines:
    @pytest.mark.parametrize(
        "line, expected_box, expected_confidence",
        [
            ("0 0.5 0.5 0.2 0.1", [5.0, 10.0, 2.0, 2.0], None),
            ("0 0.5 0.5 0.2 0.1 0.75", [5.0, 10.0, 2.0, 2.0], 0.75),
            ("0 0.5 0.5 0.2 0.1 0", [5.0, 10.0, 2.0, 2.0], 0.0),
            ("0 0.5 0.5 0.2 0.1 1", [5.0, 10.0, 2.0, 2.0], 1.0),
        ],
    )
    def test_object_detection__reads_line(
        self,
        tmp_path: Path,
        line: str,
        expected_box: List[float],
        expected_confidence: float | None,
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=line + "\n"
        )

        objects = _read_detections(config_file)

        assert len(objects) == 1
        assert objects[0].box.to_format(
            format=BoundingBoxFormat.CXCYWH
        ) == pytest.approx(expected_box)
        assert objects[0].confidence == expected_confidence

    @pytest.mark.parametrize(
        "line, reason",
        [
            ("0 0.5 0.5 0.2", "expected 5 or 6 values, got 4"),
            ("0 0.5 0.5 0.2 0.1 0.9 3", "expected 5 or 6 values, got 7"),
            ("0 0.5 abc 0.2 0.1", "'abc' is not a finite number"),
            ("7 0.5 0.5 0.2 0.1", "unknown class ID 7"),
            ("x 0.5 0.5 0.2 0.1", "class ID 'x' is not an integer"),
            ("0 0.5 0.5 0.2 0.1 1.5", "confidence 1.5 is outside 0 to 1"),
        ],
    )
    def test_object_detection__malformed_line_raises(
        self, tmp_path: Path, line: str, reason: str
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=line + "\n"
        )

        with pytest.raises(YOLOLabelError) as error:
            _read_detections(config_file)

        assert f"{tmp_path / 'labels' / 'labeled.txt'}, line 1: " in str(error.value)
        assert reason in str(error.value)

    @pytest.mark.parametrize(
        "line",
        [
            "0 nan 0.5 0.2 0.1",
            "0 0.5 0.5 0.2 0.1 inf",
            "0 0.5 0.5 -inf 0.1",
        ],
    )
    def test_read__non_finite_value_raises(self, tmp_path: Path, line: str) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=line + "\n"
        )

        with pytest.raises(YOLOLabelError, match="is not a finite number"):
            _read_detections(config_file)

    def test_object_detection__line_number_counts_blank_lines(
        self, tmp_path: Path
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line="\n0 .5 .5 .2 .2\n\n0 .5 .5\n"
        )

        with pytest.raises(YOLOLabelError, match="line 4: "):
            _read_detections(config_file)

    def test_object_detection__mixed_lines(self, tmp_path: Path) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line="0 .5 .5 .2 .1\n0 .5 .5 .2 .1 0.75\n"
        )

        objects = _read_detections(config_file)

        assert [obj.confidence for obj in objects] == [None, 0.75]

    def test_object_detection__unreadable_label_file_raises(
        self, tmp_path: Path
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=""
        )
        label_path = tmp_path / "labels" / "labeled.txt"
        label_path.write_bytes(b"\xff\xfe\x00")

        with pytest.raises(YOLOLabelError) as error:
            _read_detections(config_file)

        assert str(label_path) in str(error.value)
        assert "cannot read label file" in str(error.value)


def _read_segmentations(config_file: Path) -> List[SingleInstanceSegmentation]:
    """Return the objects of labeled.jpg."""
    labels = YOLOv8InstanceSegmentationInput(
        input_file=config_file, input_split="train"
    ).get_labels()
    return [obj for label in labels for obj in label.objects]


class TestYOLOv8InstanceSegmentationInputLines:
    @pytest.mark.parametrize(
        "line, expected_polygon, expected_confidence",
        [
            (
                "0 0.1 0.1 0.5 0.1 0.5 0.5",
                [(1.0, 2.0), (5.0, 2.0), (5.0, 10.0)],
                None,
            ),
            (
                "0 0.1 0.1 0.5 0.1 0.5 0.5 0.9",
                [(1.0, 2.0), (5.0, 2.0), (5.0, 10.0)],
                0.9,
            ),
        ],
    )
    def test_instance_segmentation__reads_line(
        self,
        tmp_path: Path,
        line: str,
        expected_polygon: List[Tuple[float, float]],
        expected_confidence: float | None,
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=line + "\n"
        )

        objects = _read_segmentations(config_file)

        assert len(objects) == 1
        segmentation = objects[0].segmentation
        assert isinstance(segmentation, MultiPolygon)
        assert len(segmentation.polygons) == 1
        assert [c for point in segmentation.polygons[0] for c in point] == (
            pytest.approx([c for point in expected_polygon for c in point])
        )
        assert objects[0].confidence == expected_confidence

    @pytest.mark.parametrize(
        "line, reason",
        [
            ("0 0.9", "fewer than 3 points after the confidence"),
            ("0 0.1 0.1 0.5 0.1 0.5", "fewer than 3 points after the confidence"),
            ("0", "no point"),
            ("0 0.1 abc 0.5 0.1 0.5 0.5", "'abc' is not a finite number"),
            ("7 0.1 0.1 0.5 0.1 0.5 0.5", "unknown class ID 7"),
            ("0 0.1 0.1 0.5 0.1 0.5 0.5 2", "confidence 2.0 is outside 0 to 1"),
            ("0 0.1 0.1 0.5 0.1 0.5 0.5 nan", "is not a finite number"),
        ],
    )
    def test_instance_segmentation__malformed_line_raises(
        self, tmp_path: Path, line: str, reason: str
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=line + "\n"
        )

        with pytest.raises(YOLOLabelError) as error:
            _read_segmentations(config_file)

        assert f"{tmp_path / 'labels' / 'labeled.txt'}, line 1: " in str(error.value)
        assert reason in str(error.value)

    def test_instance_segmentation__unreadable_label_file_raises(
        self, tmp_path: Path
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=""
        )
        label_path = tmp_path / "labels" / "labeled.txt"
        label_path.write_bytes(b"\xff\xfe\x00")

        with pytest.raises(YOLOLabelError) as error:
            _read_segmentations(config_file)

        assert str(label_path) in str(error.value)
        assert "cannot read label file" in str(error.value)

    def test_instance_segmentation__mixed_lines(self, tmp_path: Path) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path,
            label_line="0 .1 .1 .5 .1 .5 .5\n0 .1 .1 .5 .1 .5 .5 0.9\n",
        )

        objects = _read_segmentations(config_file)

        assert [obj.confidence for obj in objects] == [None, 0.9]


_CATEGORIES = [Category(id=0, name="cat"), Category(id=1, name="dog")]
_IMAGE = Image(id=0, filename="image.jpg", width=100, height=200)
_TRIANGLE: List[Point] = [(10.0, 20.0), (50.0, 20.0), (50.0, 100.0)]


class _ListInstanceSegmentationInput(InstanceSegmentationInput):
    def __init__(
        self,
        categories: List[Category],
        images: List[Image],
        labels: List[ImageInstanceSegmentation],
    ) -> None:
        self._categories = categories
        self._images = images
        self._labels = labels

    @staticmethod
    def add_cli_arguments(parser: ArgumentParser) -> None:
        pass

    def get_categories(self) -> Iterable[Category]:
        return self._categories

    def get_images(self) -> Iterable[Image]:
        return self._images

    def get_labels(self) -> Iterable[ImageInstanceSegmentation]:
        return self._labels


def _detection_input(
    objects: List[SingleObjectDetection],
) -> LabelformatObjectDetectionInput:
    return LabelformatObjectDetectionInput(
        categories=_CATEGORIES,
        images=[_IMAGE],
        labels=[ImageObjectDetection(image=_IMAGE, objects=objects)],
    )


def _segmentation_input(
    objects: List[SingleInstanceSegmentation],
) -> _ListInstanceSegmentationInput:
    return _ListInstanceSegmentationInput(
        categories=_CATEGORIES,
        images=[_IMAGE],
        labels=[ImageInstanceSegmentation(image=_IMAGE, objects=objects)],
    )


def _box(confidence: Optional[float]) -> SingleObjectDetection:
    return SingleObjectDetection(
        category=_CATEGORIES[1],
        box=BoundingBox(xmin=10.0, ymin=20.0, xmax=30.0, ymax=40.0),
        confidence=confidence,
    )


def _triangle(
    confidence: Optional[float], polygon: Optional[List[Point]] = None
) -> SingleInstanceSegmentation:
    return SingleInstanceSegmentation(
        category=_CATEGORIES[1],
        segmentation=MultiPolygon(polygons=[_TRIANGLE if polygon is None else polygon]),
        confidence=confidence,
    )


def _save(
    tmp_path: Path,
    task: str,
    confidences: List[Optional[float]],
    save_confidence: bool,
) -> None:
    if task == "detection":
        YOLOv8ObjectDetectionOutput(
            output_file=tmp_path / "data.yaml",
            output_split="train",
            save_confidence=save_confidence,
        ).save(label_input=_detection_input([_box(c) for c in confidences]))
    else:
        YOLOv8InstanceSegmentationOutput(
            output_file=tmp_path / "data.yaml",
            output_split="train",
            save_confidence=save_confidence,
        ).save(label_input=_segmentation_input([_triangle(c) for c in confidences]))


def _save_image(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    PIL.Image.new("RGB", (100, 200)).save(images_dir / "image.jpg", "JPEG")


class TestYOLOv8OutputSaveConfidence:
    def test_object_detection__round_trip_keeps_confidence(
        self, tmp_path: Path
    ) -> None:
        _save_image(tmp_path)
        _save(tmp_path, "detection", [0.0, 1.0, 0.4], save_confidence=True)

        labels = list(
            YOLOv8ObjectDetectionInput(
                input_file=tmp_path / "data.yaml", input_split="train"
            ).get_labels()
        )

        objects = labels[0].objects
        assert [obj.confidence for obj in objects] == [0.0, 1.0, 0.4]
        assert [obj.category for obj in objects] == [_CATEGORIES[1]] * 3
        for obj in objects:
            assert obj.box.to_format(BoundingBoxFormat.XYXY) == pytest.approx(
                [10.0, 20.0, 30.0, 40.0]
            )

    def test_instance_segmentation__round_trip_keeps_confidence(
        self, tmp_path: Path
    ) -> None:
        _save_image(tmp_path)
        _save(tmp_path, "segmentation", [0.0, 1.0, 0.4], save_confidence=True)

        labels = list(
            YOLOv8InstanceSegmentationInput(
                input_file=tmp_path / "data.yaml", input_split="train"
            ).get_labels()
        )

        objects = labels[0].objects
        assert [obj.confidence for obj in objects] == [0.0, 1.0, 0.4]
        assert [obj.category for obj in objects] == [_CATEGORIES[1]] * 3
        closed_triangle = _TRIANGLE + [_TRIANGLE[0]]
        for obj in objects:
            assert isinstance(obj.segmentation, MultiPolygon)
            assert len(obj.segmentation.polygons) == 1
            assert [c for p in obj.segmentation.polygons[0] for c in p] == (
                pytest.approx([c for p in closed_triangle for c in p])
            )

    def test_object_detection__save_confidence_writes_last_value(
        self, tmp_path: Path
    ) -> None:
        _save(tmp_path, "detection", [0.4], save_confidence=True)

        line = (tmp_path / "labels" / "image.txt").read_text()

        assert line.endswith(" 0.4\n")
        assert len(line.split()) == 6

    @pytest.mark.parametrize("task", ["detection", "segmentation"])
    def test_save_confidence__missing_confidence_raises(
        self, tmp_path: Path, task: str
    ) -> None:
        with pytest.raises(ValueError, match="image.jpg"):
            _save(tmp_path, task, [0.5, None], save_confidence=True)

    @pytest.mark.parametrize("task", ["detection", "segmentation"])
    def test_save_confidence__error_keeps_existing_label_file(
        self, tmp_path: Path, task: str
    ) -> None:
        label_path = tmp_path / "labels" / "image.txt"
        label_path.parent.mkdir()
        label_path.write_text("old\n")

        with pytest.raises(ValueError):
            _save(tmp_path, task, [0.5, None], save_confidence=True)

        assert label_path.read_text() == "old\n"

    def test_instance_segmentation__save_confidence_one_point_polygon_raises(
        self, tmp_path: Path
    ) -> None:
        label_input = _segmentation_input([_triangle(0.5, polygon=[(10.0, 20.0)])])

        with pytest.raises(ValueError, match="image.jpg.*fewer than 3 points"):
            YOLOv8InstanceSegmentationOutput(
                output_file=tmp_path / "data.yaml",
                output_split="train",
                save_confidence=True,
            ).save(label_input=label_input)

        YOLOv8InstanceSegmentationOutput(
            output_file=tmp_path / "data.yaml", output_split="train"
        ).save(label_input=label_input)
        assert (tmp_path / "labels" / "image.txt").read_text() == (
            "1 0.1 0.1 0.1 0.1\n"
        )

    def test_instance_segmentation__save_confidence_one_point_polygon_keeps_existing_label_file(
        self, tmp_path: Path
    ) -> None:
        label_path = tmp_path / "labels" / "image.txt"
        label_path.parent.mkdir()
        label_path.write_text("old\n")
        label_input = _segmentation_input(
            [_triangle(0.5), _triangle(0.5, polygon=[(10.0, 20.0)])]
        )

        with pytest.raises(ValueError, match="fewer than 3 points"):
            YOLOv8InstanceSegmentationOutput(
                output_file=tmp_path / "data.yaml",
                output_split="train",
                save_confidence=True,
            ).save(label_input=label_input)

        assert label_path.read_text() == "old\n"

    def test_object_detection__save_confidence_bool_written_as_number(
        self, tmp_path: Path
    ) -> None:
        label_input = _detection_input(
            [
                SingleObjectDetection(
                    category=_CATEGORIES[1],
                    box=BoundingBox(xmin=10.0, ymin=20.0, xmax=30.0, ymax=40.0),
                    confidence=True,
                )
            ]
        )

        YOLOv8ObjectDetectionOutput(
            output_file=tmp_path / "data.yaml",
            output_split="train",
            save_confidence=True,
        ).save(label_input=label_input)

        assert (tmp_path / "labels" / "image.txt").read_text().endswith(" 1.0\n")

    @pytest.mark.parametrize(
        "task, expected",
        [
            ("detection", "1 0.2 0.15 0.2 0.1\n"),
            ("segmentation", "1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.1\n"),
        ],
    )
    def test_default__writes_label_file_as_today(
        self, tmp_path: Path, task: str, expected: str
    ) -> None:
        _save(tmp_path, task, [0.4], save_confidence=False)

        assert (tmp_path / "labels" / "image.txt").read_text() == expected

    def test_cli__save_confidence_option(self) -> None:
        parser = ArgumentParser()
        YOLOv8ObjectDetectionOutput.add_cli_arguments(parser)

        with_option = parser.parse_args(
            ["--output-file", "x.yaml", "--save-confidence"]
        )
        without_option = parser.parse_args(["--output-file", "x.yaml"])

        assert vars(with_option)["save_confidence"] is True
        assert vars(without_option)["save_confidence"] is False
