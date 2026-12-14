from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Tuple, TypedDict, Union

import PIL.Image
import pytest
import yaml

from labelformat.formats.labelformat import LabelformatObjectDetectionInput
from labelformat.formats.yolov8 import (
    YOLOv8InstanceSegmentationInput,
    YOLOv8InstanceSegmentationOutput,
    YOLOv8ObjectDetectionInput,
    YOLOv8ObjectDetectionOutput,
    _YOLOv8BaseInput,
)
from labelformat.model.bounding_box import BoundingBox
from labelformat.model.category import Category
from labelformat.model.image import Image
from labelformat.model.instance_segmentation import (
    ImageInstanceSegmentation,
    SingleInstanceSegmentation,
)
from labelformat.model.multipolygon import MultiPolygon, Point
from labelformat.model.object_detection import (
    ImageObjectDetection,
    SingleObjectDetection,
)
from labelformat.utils import ImageDimensionError

from ...simple_instance_segmentation_label_input import SimpleInstanceSegmentationInput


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


class TestYOLOv8ObjectDetectionOutput:
    @pytest.mark.parametrize(
        "box, expected",
        [
            # Inside, as it is.
            ((10.0, 10.0, 30.0, 20.0), [0.2, 0.3, 0.2, 0.2]),
            # Across the left edge, across a corner, and around the image.
            ((-10.0, 10.0, 30.0, 20.0), [0.15, 0.3, 0.3, 0.2]),
            ((90.0, 40.0, 130.0, 70.0), [0.95, 0.9, 0.1, 0.2]),
            ((-10.0, -10.0, 200.0, 100.0), [0.5, 0.5, 1.0, 1.0]),
        ],
    )
    def test_save__clips_box_to_image(
        self,
        tmp_path: Path,
        box: Tuple[float, float, float, float],
        expected: List[float],
    ) -> None:
        category_id, *values = _save_box(tmp_path=tmp_path, box=box).split()

        assert category_id == "0"
        assert [float(value) for value in values] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "box", [(100.0, 10.0, 130.0, 20.0), (10.0, -30.0, 20.0, -5.0)]
    )
    def test_save__skips_box_outside_of_image(
        self,
        tmp_path: Path,
        box: Tuple[float, float, float, float],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        assert _save_box(tmp_path=tmp_path, box=box) == ""
        assert "is outside of image 'image.jpg'" in caplog.text


class TestYOLOv8InstanceSegmentationOutput:
    @pytest.mark.parametrize(
        "polygons, expected",
        [
            # Inside, as it is, though its edges cross and its signed area is zero.
            (
                [[(10.0, 10.0), (20.0, 20.0), (20.0, 10.0), (10.0, 20.0)]],
                [(10, 10), (20, 20), (20, 10), (10, 20), (10, 10)],
            ),
            # Across the right edge.
            (
                [[(80.0, 5.0), (130.0, 5.0), (80.0, 45.0)]],
                [(80, 5), (100, 5), (100, 29), (80, 45), (80, 5)],
            ),
            # Around the image.
            (
                [[(-10.0, -10.0), (200.0, -10.0), (200.0, 90.0), (-10.0, 90.0)]],
                [(0, 50), (0, 0), (100, 0), (100, 50), (0, 50)],
            ),
            # Cut into two pieces, which stay connected along the left edge.
            (
                [
                    [
                        (-10.0, 10.0),
                        (30.0, 10.0),
                        (30.0, 20.0),
                        (-5.0, 20.0),
                        (-5.0, 30.0),
                        (30.0, 30.0),
                        (30.0, 40.0),
                        (-10.0, 40.0),
                    ]
                ],
                [
                    (0, 10),
                    (30, 10),
                    (30, 20),
                    (0, 20),
                    (0, 30),
                    (30, 30),
                    (30, 40),
                    (0, 40),
                    (0, 10),
                ],
            ),
            # The second part is outside.
            (
                [
                    [(10.0, 10.0), (20.0, 10.0), (20.0, 20.0)],
                    [(110.0, 10.0), (120.0, 10.0), (120.0, 20.0)],
                ],
                [(10, 10), (20, 10), (20, 20), (10, 10)],
            ),
        ],
    )
    def test_save__clips_polygon_to_image(
        self,
        tmp_path: Path,
        polygons: List[List[Point]],
        expected: List[Tuple[int, int]],
    ) -> None:
        label = _save_polygons(tmp_path=tmp_path, polygons=polygons)
        category_id, *values = label.split()

        assert category_id == "1"
        assert [float(value) for value in values] == pytest.approx(
            [value for x, y in expected for value in (x / 100, y / 50)]
        )

    @pytest.mark.parametrize(
        "polygon",
        [
            [(110.0, 10.0), (120.0, 10.0), (120.0, 20.0)],
            # A band around three sides. Clipping leaves a line on the right edge.
            [
                (50.0, -10.0),
                (110.0, -10.0),
                (110.0, 60.0),
                (50.0, 60.0),
                (50.0, 55.0),
                (105.0, 55.0),
                (105.0, -5.0),
                (50.0, -5.0),
            ],
        ],
    )
    def test_save__skips_polygon_outside_of_image(
        self, tmp_path: Path, polygon: List[Point], caplog: pytest.LogCaptureFixture
    ) -> None:
        assert _save_polygons(tmp_path=tmp_path, polygons=[polygon]) == ""
        assert "is outside of image 'image.jpg'" in caplog.text


class _SingleLabelInput(SimpleInstanceSegmentationInput):
    def __init__(self, polygons: List[List[Point]]) -> None:
        self._polygons = polygons

    def get_labels(self) -> List[ImageInstanceSegmentation]:
        return [
            ImageInstanceSegmentation(
                image=Image(id=0, filename="image.jpg", width=100, height=50),
                objects=[
                    SingleInstanceSegmentation(
                        category=Category(id=1, name="dog"),
                        segmentation=MultiPolygon(polygons=self._polygons),
                    )
                ],
            )
        ]


def _save_polygons(tmp_path: Path, polygons: List[List[Point]]) -> str:
    """Save one label of a 100x50 image and return the text of its label file."""
    YOLOv8InstanceSegmentationOutput(
        output_file=tmp_path / "data.yaml", output_split="train"
    ).save(label_input=_SingleLabelInput(polygons=polygons))
    return (tmp_path / "labels" / "image.txt").read_text()


def _save_box(tmp_path: Path, box: Tuple[float, float, float, float]) -> str:
    """Save one label of a 100x50 image and return the text of its label file."""
    image = Image(id=0, filename="image.jpg", width=100, height=50)
    category = Category(id=0, name="cat")
    label = ImageObjectDetection(
        image=image,
        objects=[SingleObjectDetection(category=category, box=BoundingBox(*box))],
    )
    label_input = LabelformatObjectDetectionInput(
        categories=[category], images=[image], labels=[label]
    )
    YOLOv8ObjectDetectionOutput(
        output_file=tmp_path / "data.yaml", output_split="train"
    ).save(label_input=label_input)
    return (tmp_path / "labels" / "image.txt").read_text()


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
