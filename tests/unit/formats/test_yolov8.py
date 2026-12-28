from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypedDict, Union

import PIL.Image
import pytest
import yaml

from labelformat.errors import YOLOLabelError
from labelformat.formats.yolov8 import (
    YOLOv8InstanceSegmentationInput,
    YOLOv8ObjectDetectionInput,
    _YOLOv8BaseInput,
)
from labelformat.model.bounding_box import BoundingBoxFormat
from labelformat.model.category import Category
from labelformat.model.multipolygon import MultiPolygon
from labelformat.utils import ImageDimensionError

YOLOv8InputClass = Union[
    Type[YOLOv8ObjectDetectionInput], Type[YOLOv8InstanceSegmentationInput]
]

# Each reader with a good and a bad label line.
_READERS_WITH_LINES = [
    (YOLOv8ObjectDetectionInput, "0 .5 .5 .2 .2\n", "0 .5 .5\n"),
    (
        YOLOv8InstanceSegmentationInput,
        "0 .1 .1 .5 .1 .5 .5\n",
        "7 .1 .1 .5 .1 .5 .5\n",
    ),
]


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


class TestYOLOv8ObjectDetectionInputLines:
    @pytest.mark.parametrize(
        "line, expected_box, expected_confidence",
        [
            ("0 0.5 0.5 0.2 0.1", [5.0, 10.0, 2.0, 2.0], None),
            ("0 0.5 0.5 0.2 0.1 0.75", [5.0, 10.0, 2.0, 2.0], 0.75),
            ("0 0.5 0.5 0.2 0.1 0", [5.0, 10.0, 2.0, 2.0], 0.0),
            ("0 0.5 0.5 0.2 0.1 1", [5.0, 10.0, 2.0, 2.0], 1.0),
            ("0 0.5 0.5 0.2 0.1 1.2e-05", [5.0, 10.0, 2.0, 2.0], 1.2e-05),
            # A coordinate outside 0 to 1 is accepted.
            ("0 1.005 0.5 0.2 0.1", [10.05, 10.0, 2.0, 2.0], None),
            ("0 1.005 0.5 0.2 0.1 0.75", [10.05, 10.0, 2.0, 2.0], 0.75),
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
            tmp_path=tmp_path, label_line=f"{line}\n"
        )

        objects = _read_objects(YOLOv8ObjectDetectionInput, config_file)

        assert len(objects) == 1
        assert objects[0].box.to_format(BoundingBoxFormat.CXCYWH) == pytest.approx(
            expected_box
        )
        assert objects[0].confidence == expected_confidence

    @pytest.mark.parametrize(
        "line, reason_fragment",
        [
            ("0", "expected 4 or 5 values after the class ID, got 0"),
            ("0 0.5 0.5 0.2", "expected 4 or 5 values after the class ID, got 3"),
            (
                "0 0.5 0.5 0.2 0.1 0.9 3",
                "expected 4 or 5 values after the class ID, got 6",
            ),
            ("0 0.5 abc 0.2 0.1", "'abc' is not a finite number"),
            ("7 0.5 0.5 0.2 0.1", "unknown class ID 7"),
            ("x 0.5 0.5 0.2 0.1", "class ID 'x' is not an integer"),
            ("0.0 0.5 0.5 0.2 0.1", "class ID '0.0' is not an integer"),
            # Invisible characters are escaped in the message.
            ("\u200b1 0.5 0.5 0.2 0.1", r"class ID '\u200b1' is not an integer"),
            ("0 \u200b0.5 0.5 0.2 0.1", r"'\u200b0.5' is not a finite number"),
            ("0 0.5 0.5 0.2 0.1 1.5", "confidence 1.5 is outside 0 to 1"),
            ("0 0.5 0.5 0.2 0.1 -0.1", "confidence -0.1 is outside 0 to 1"),
        ],
    )
    def test_object_detection__malformed_line_raises(
        self, tmp_path: Path, line: str, reason_fragment: str
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=f"{line}\n"
        )

        with pytest.raises(YOLOLabelError) as exc_info:
            _read_objects(YOLOv8ObjectDetectionInput, config_file)

        message = str(exc_info.value)
        assert f"{tmp_path / 'labels' / 'labeled.txt'}, line 1: " in message
        assert reason_fragment in message

    @pytest.mark.parametrize(
        "input_cls, content",
        [
            (YOLOv8ObjectDetectionInput, "\n0 .5 .5 .2 .2\n\n0 .5 .5\n"),
            (
                YOLOv8InstanceSegmentationInput,
                "\n0 .1 .1 .5 .1 .5 .5\n\n7 .1 .1 .5 .1 .5 .5\n",
            ),
        ],
    )
    def test_read__line_number_counts_blank_lines(
        self,
        tmp_path: Path,
        input_cls: YOLOv8InputClass,
        content: str,
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=content
        )

        with pytest.raises(YOLOLabelError) as exc_info:
            _read_objects(input_cls, config_file)

        assert f"{tmp_path / 'labels' / 'labeled.txt'}, line 4: " in str(exc_info.value)

    @pytest.mark.parametrize(
        "input_cls, line",
        [
            (YOLOv8ObjectDetectionInput, "0 nan 0.5 0.2 0.1"),
            (YOLOv8ObjectDetectionInput, "0 0.5 0.5 0.2 0.1 inf"),
            (YOLOv8ObjectDetectionInput, "0 0.5 0.5 -inf 0.1"),
            (YOLOv8InstanceSegmentationInput, "0 0.1 0.1 0.5 0.1 0.5 0.5 nan"),
            (YOLOv8InstanceSegmentationInput, "0 inf 0.1 0.5 0.1 0.5 0.5"),
        ],
    )
    def test_read__non_finite_value_raises(
        self,
        tmp_path: Path,
        input_cls: YOLOv8InputClass,
        line: str,
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=f"{line}\n"
        )

        with pytest.raises(YOLOLabelError, match="is not a finite number"):
            _read_objects(input_cls, config_file)

    def test_object_detection__mixed_lines(self, tmp_path: Path) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line="0 .5 .5 .2 .1\n0 .5 .5 .2 .1 0.75\n"
        )

        objects = _read_objects(YOLOv8ObjectDetectionInput, config_file)

        assert [obj.confidence for obj in objects] == [None, 0.75]

    def test_object_detection__label_file_with_bom(self, tmp_path: Path) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=""
        )
        label_path = tmp_path / "labels" / "labeled.txt"
        label_path.write_bytes(b"\xef\xbb\xbf0 0.5 0.5 0.2 0.1\n")

        objects = _read_objects(YOLOv8ObjectDetectionInput, config_file)

        assert len(objects) == 1
        assert objects[0].box.to_format(BoundingBoxFormat.CXCYWH) == pytest.approx(
            [5.0, 10.0, 2.0, 2.0]
        )

    @pytest.mark.parametrize("content", [b"\xff\xfe\x00", None])
    def test_object_detection__unreadable_label_file_raises(
        self, tmp_path: Path, content: bytes | None
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=""
        )
        label_path = tmp_path / "labels" / "labeled.txt"
        if content is None:
            # A directory at the label path cannot be opened as a file.
            label_path.unlink()
            label_path.mkdir()
        else:
            label_path.write_bytes(content)

        with pytest.raises(YOLOLabelError) as exc_info:
            _read_objects(YOLOv8ObjectDetectionInput, config_file)

        message = str(exc_info.value)
        assert message.startswith(f"{label_path}: cannot read label file: ")
        assert isinstance(exc_info.value.__cause__, (OSError, UnicodeDecodeError))


class TestYOLOv8InstanceSegmentationInputLines:
    @pytest.mark.parametrize(
        "line, expected_polygon, expected_confidence",
        [
            ("0 0.1 0.1 0.5 0.1 0.5 0.5", [(1, 2), (5, 2), (5, 10)], None),
            ("0 0.1 0.1 0.5 0.1 0.5 0.5 0.9", [(1, 2), (5, 2), (5, 10)], 0.9),
            ("0", [], None),
            ("0 0.1 0.1", [(1, 2)], None),
            ("0 0.1 0.1 0.5 0.1", [(1, 2), (5, 2)], None),
            ("0 0.9", [], 0.9),
            ("0 0.1 0.1 0.9", [(1, 2)], 0.9),
            ("0 0.1 0.1 0.5 0.1 0.9", [(1, 2), (5, 2)], 0.9),
            # A coordinate outside 0 to 1 is accepted.
            ("0 1.005 0.1 0.5 0.1 0.5 0.5", [(10.05, 2), (5, 2), (5, 10)], None),
            ("0 1.005 0.1 0.5 0.1 0.5 0.5 0.9", [(10.05, 2), (5, 2), (5, 10)], 0.9),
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
            tmp_path=tmp_path, label_line=f"{line}\n"
        )

        objects = _read_objects(YOLOv8InstanceSegmentationInput, config_file)

        assert len(objects) == 1
        segmentation = objects[0].segmentation
        assert isinstance(segmentation, MultiPolygon)
        (polygon,) = segmentation.polygons
        assert len(polygon) == len(expected_polygon)
        assert [value for point in polygon for value in point] == pytest.approx(
            [value for point in expected_polygon for value in point]
        )
        assert objects[0].confidence == expected_confidence

    @pytest.mark.parametrize(
        "line, reason_fragment",
        [
            ("0 0.1 abc 0.5 0.1 0.5 0.5", "'abc' is not a finite number"),
            ("7 0.1 0.1 0.5 0.1 0.5 0.5", "unknown class ID 7"),
            ("0.0 0.1 0.1 0.5 0.1 0.5 0.5", "class ID '0.0' is not an integer"),
            ("0 0.1 0.1 0.5 0.1 0.5 0.5 2", "confidence 2.0 is outside 0 to 1"),
        ],
    )
    def test_instance_segmentation__malformed_line_raises(
        self, tmp_path: Path, line: str, reason_fragment: str
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=f"{line}\n"
        )

        with pytest.raises(YOLOLabelError) as exc_info:
            _read_objects(YOLOv8InstanceSegmentationInput, config_file)

        message = str(exc_info.value)
        assert f"{tmp_path / 'labels' / 'labeled.txt'}, line 1: " in message
        assert reason_fragment in message

    def test_instance_segmentation__mixed_lines(self, tmp_path: Path) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path,
            label_line="0 .1 .1 .5 .1 .5 .5\n0 .1 .1 .5 .1 .5 .5 0.9\n",
        )

        objects = _read_objects(YOLOv8InstanceSegmentationInput, config_file)

        assert [obj.confidence for obj in objects] == [None, 0.9]

    @pytest.mark.parametrize("content", [b"\xff\xfe\x00", None])
    def test_instance_segmentation__unreadable_label_file_raises(
        self, tmp_path: Path, content: bytes | None
    ) -> None:
        config_file = _make_dataset_with_background_image(
            tmp_path=tmp_path, label_line=""
        )
        label_path = tmp_path / "labels" / "labeled.txt"
        if content is None:
            # A directory at the label path cannot be opened as a file.
            label_path.unlink()
            label_path.mkdir()
        else:
            label_path.write_bytes(content)

        with pytest.raises(YOLOLabelError) as exc_info:
            _read_objects(YOLOv8InstanceSegmentationInput, config_file)

        message = str(exc_info.value)
        assert message.startswith(f"{label_path}: cannot read label file: ")


@pytest.mark.parametrize(
    "input_cls", [YOLOv8ObjectDetectionInput, YOLOv8InstanceSegmentationInput]
)
def test_read__empty_label_file_gives_image_without_objects(
    tmp_path: Path, input_cls: YOLOv8InputClass
) -> None:
    config_file = _make_dataset_with_labels(tmp_path=tmp_path, labels={"a": ""})
    input_obj = input_cls(input_file=config_file, input_split="train")

    objects_per_image = [label.objects for label in input_obj.get_labels()]

    assert objects_per_image == [[]]


@pytest.mark.parametrize("input_cls, good_line, bad_line", _READERS_WITH_LINES)
def test_read__bad_file_among_good_raises(
    tmp_path: Path, input_cls: YOLOv8InputClass, good_line: str, bad_line: str
) -> None:
    config_file = _make_dataset_with_labels(
        tmp_path=tmp_path,
        labels={"a": good_line, "b": good_line + bad_line, "c": good_line},
    )
    input_obj = input_cls(input_file=config_file, input_split="train")

    with pytest.raises(YOLOLabelError, match="line 2:"):
        list(input_obj.get_labels())


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="Folder permissions do not apply to root or on Windows.",
)
@pytest.mark.parametrize("include_images_without_label_file", [True, False])
@pytest.mark.parametrize("input_cls, good_line, bad_line", _READERS_WITH_LINES)
def test_read__inaccessible_labels_dir_raises(
    tmp_path: Path,
    input_cls: YOLOv8InputClass,
    good_line: str,
    bad_line: str,
    include_images_without_label_file: bool,
) -> None:
    config_file = _make_dataset_with_labels(tmp_path=tmp_path, labels={"a": good_line})
    labels_dir = tmp_path / "labels"
    input_obj = input_cls(
        input_file=config_file,
        input_split="train",
        include_images_without_label_file=include_images_without_label_file,
    )

    labels_dir.chmod(0)
    try:
        with pytest.raises(YOLOLabelError) as exc_info:
            list(input_obj.get_labels())
    finally:
        labels_dir.chmod(0o700)

    assert str(exc_info.value).startswith(
        f"{labels_dir / 'a.txt'}: cannot read label file: "
    )


@pytest.mark.parametrize("input_cls, good_line, bad_line", _READERS_WITH_LINES)
class TestYOLOv8ReadSummary:
    def test_summary__missing_label_files(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        input_cls: YOLOv8InputClass,
        good_line: str,
        bad_line: str,
    ) -> None:
        labels: Dict[str, Optional[str]] = {f"img{i}": None for i in range(7)}
        labels["good"] = good_line
        config_file = _make_dataset_with_labels(tmp_path=tmp_path, labels=labels)
        input_obj = input_cls(input_file=config_file, input_split="train")
        missing_paths = [
            str((tmp_path / "labels" / image.filename).with_suffix(".txt"))
            for image in input_obj.get_images()
            if image.filename != "good.jpg"
        ]

        with caplog.at_level(logging.WARNING, logger="labelformat.formats.yolov8"):
            list(input_obj.get_labels())

        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        message = record.getMessage()
        assert message.startswith("7 images have no label file")
        assert ", ".join(missing_paths[:5]) in message
        assert not any(path in message for path in missing_paths[5:])

    def test_summary__missing_label_files_included(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        input_cls: YOLOv8InputClass,
        good_line: str,
        bad_line: str,
    ) -> None:
        labels: Dict[str, Optional[str]] = {f"img{i}": None for i in range(7)}
        labels["good"] = good_line
        config_file = _make_dataset_with_labels(tmp_path=tmp_path, labels=labels)
        input_obj = input_cls(
            input_file=config_file,
            input_split="train",
            include_images_without_label_file=True,
        )

        with caplog.at_level(logging.WARNING, logger="labelformat.formats.yolov8"):
            list(input_obj.get_labels())

        assert caplog.records == []

    def test_summary__nothing_to_report(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        input_cls: YOLOv8InputClass,
        good_line: str,
        bad_line: str,
    ) -> None:
        config_file = _make_dataset_with_labels(
            tmp_path=tmp_path, labels={"a": good_line, "b": good_line}
        )
        input_obj = input_cls(input_file=config_file, input_split="train")

        with caplog.at_level(logging.WARNING, logger="labelformat.formats.yolov8"):
            list(input_obj.get_labels())

        assert caplog.records == []


def _make_dataset_with_labels(tmp_path: Path, labels: Dict[str, Optional[str]]) -> Path:
    """Create a YOLOv8 dataset with one image per entry and a label file for each
    entry that is not None.
    """
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    for stem, content in labels.items():
        PIL.Image.new("RGB", (10, 20)).save(images_dir / f"{stem}.jpg", "JPEG")
        if content is not None:
            (labels_dir / f"{stem}.txt").write_text(content)

    config: YOLOv8Config = {"train": "images", "names": ["person"]}
    config_file = tmp_path / "data.yaml"
    with config_file.open("w") as f:
        yaml.safe_dump(config, f)
    return config_file


def _read_objects(
    input_cls: YOLOv8InputClass,
    config_file: Path,
) -> List[Any]:
    """Return the objects of labeled.jpg."""
    labels = input_cls(input_file=config_file, input_split="train").get_labels()
    (objects,) = [
        label.objects for label in labels if label.image.filename == "labeled.jpg"
    ]
    return objects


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
