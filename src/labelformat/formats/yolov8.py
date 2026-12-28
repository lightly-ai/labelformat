import logging
import math
from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml

from labelformat import utils
from labelformat.cli.registry import Task, cli_register
from labelformat.errors import YOLOLabelError
from labelformat.model.bounding_box import BoundingBox, BoundingBoxFormat
from labelformat.model.category import Category
from labelformat.model.image import Image
from labelformat.model.instance_segmentation import (
    ImageInstanceSegmentation,
    InstanceSegmentationInput,
    InstanceSegmentationOutput,
    SingleInstanceSegmentation,
)
from labelformat.model.multipolygon import MultiPolygon, Point
from labelformat.model.object_detection import (
    ImageObjectDetection,
    ObjectDetectionInput,
    ObjectDetectionOutput,
    SingleObjectDetection,
)
from labelformat.utils import IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)


class _YOLOv8BaseInput:
    @staticmethod
    def add_cli_arguments(parser: ArgumentParser) -> None:
        parser.add_argument(
            "--input-file", type=Path, required=True, help="Path to data.yaml file"
        )
        parser.add_argument(
            "--input-split", type=str, default="train", help="Split to use"
        )
        parser.add_argument(
            "--include-images-without-label-file",
            action="store_true",
            help="Include images without a label file as images without objects",
        )

    def __init__(
        self,
        input_file: Path,
        input_split: str,
        include_images_without_label_file: bool = False,
    ) -> None:
        self._config_file = input_file
        self._split = input_split
        self._include_images_without_label_file = include_images_without_label_file
        # Optional hook to tolerate unreadable images during folder scan.
        # Default None re-raises; see utils.get_images_from_folder.
        self.on_error: Optional[utils.OnImageErrorHook] = None
        with self._config_file.open(encoding="utf-8") as file:
            self._config_data = yaml.safe_load(file)

        if self._split not in self._config_data:
            raise ValueError(
                f"Split '{self._split}' not found in config file '{self._config_file}'"
            )

    def get_categories(self) -> Iterable[Category]:
        """Get categories from YOLOv8 config file. Assumes contiguous 0-indexed labels."""
        names = self._config_data["names"]
        for category_id in range(len(names)):
            yield Category(id=category_id, name=names[category_id])

    def get_images(self) -> Iterable[Image]:
        yield from utils.get_images_from_folder(
            folder=self._images_dir(), on_error=self.on_error
        )

    def _root_dir(self) -> Path:
        """Return the root directory of the dataset.

        If the config file contains a "path" field, it is used as the root directory (ultralytics format).
        Otherwise, the root directory is the parent of the config file (roboflow format).
        """
        if "path" in self._config_data:
            return self._config_file.parent / str(self._config_data["path"])
        return self._config_file.parent

    def _images_dir(self) -> Path:
        """Get images directory from YOLOv8 config file with fallback logic."""
        root_dir = self._root_dir()
        split_path = str(self._config_data[self._split])
        # Try original path first, then fallback to modified path for Roboflow-style configs
        path = root_dir / split_path
        if (
            not path.exists()
            and "path" not in self._config_data
            and split_path.startswith("../")
        ):
            split_path = split_path.replace("../", "./", 1)
            path = root_dir / split_path
        return path

    def _labels_dir(self) -> Path:
        """Get labels directory from YOLOv8 config file.

        The labels directory is derived from the images directory by replacing
        the first occurrence of 'images' with 'labels'.
        """
        root_dir = self._root_dir()
        images_dir = self._images_dir()
        images_dir_name = str(images_dir.relative_to(root_dir))

        if "images" not in images_dir_name:
            raise RuntimeError(
                f"Could not find 'images' subdirectory in '{images_dir}'"
            )

        labels_dir_name = images_dir_name.replace("images", "labels", 1)
        return root_dir / labels_dir_name


@cli_register(format="yolov8", task=Task.OBJECT_DETECTION)
class YOLOv8ObjectDetectionInput(_YOLOv8BaseInput, ObjectDetectionInput):
    """YOLOv8 format object detection dataset reader.

    Reads object detection annotations from a YOLOv8 dataset structure:
    - data.yaml: Contains dataset configuration and category mapping
    - images/: Contains input images
    - labels/: Contains annotation .txt files with normalized coordinates and an
      optional confidence per object
    """

    def get_labels(self) -> Iterable[ImageObjectDetection]:
        """Read object detection annotations from YOLOv8 format.

        Each .txt annotation file contains one object per line in format:
        <category_id> <center_x> <center_y> <width> <height> [<confidence>]
        where coordinates are normalized to [0,1] range. The optional confidence,
        as written for predictions, must be in [0,1]. Blank lines are ignored.

        Images without a label file are skipped and reported in one warning at
        the end, unless include_images_without_label_file is set.

        Returns:
            Iterator of ImageObjectDetection containing the image metadata
            and its object annotations with absolute pixel coordinates.

        Raises:
            YOLOLabelError: If a label file cannot be read or has a malformed line.
                The message names the file and, for a malformed line, the line.
        """
        category_id_to_category = {
            category.id: category for category in self.get_categories()
        }
        labels_dir = self._labels_dir()
        missing_count = 0
        first_missing_paths: List[Path] = []
        for image in self.get_images():
            label_path = (labels_dir / image.filename).with_suffix(".txt")
            lines = _read_label_lines(label_path)
            if lines is None:
                if self._include_images_without_label_file:
                    yield ImageObjectDetection(image=image, objects=[])
                else:
                    missing_count += 1
                    if len(first_missing_paths) < 5:
                        first_missing_paths.append(label_path)
                continue

            yield ImageObjectDetection(
                image=image,
                objects=self._parse_detections(
                    label_path=label_path,
                    lines=lines,
                    image=image,
                    category_id_to_category=category_id_to_category,
                ),
            )
        _log_missing_label_files(
            first_label_paths=first_missing_paths, count=missing_count
        )

    def _parse_detections(
        self,
        label_path: Path,
        lines: List[Tuple[int, List[str]]],
        image: Image,
        category_id_to_category: Dict[int, Category],
    ) -> List[SingleObjectDetection]:
        """Parse the lines of one label file into objects."""
        objects = []
        for line_number, values in lines:
            num_values = len(values) - 1
            if num_values not in (4, 5):
                raise _label_error(
                    label_path=label_path,
                    line_number=line_number,
                    reason=f"expected 4 or 5 values after the class ID, got {num_values}",
                )
            category, numbers = _parse_label_line(
                label_path=label_path,
                line_number=line_number,
                values=values,
                category_id_to_category=category_id_to_category,
            )
            confidence = None
            if len(numbers) == 5:
                confidence = _check_confidence(
                    label_path=label_path,
                    line_number=line_number,
                    confidence=numbers[4],
                )

            rcx, rcy, rw, rh = numbers[:4]
            objects.append(
                SingleObjectDetection(
                    category=category,
                    box=BoundingBox.from_format(
                        bbox=[
                            rcx * image.width,
                            rcy * image.height,
                            rw * image.width,
                            rh * image.height,
                        ],
                        format=BoundingBoxFormat.CXCYWH,
                    ),
                    confidence=confidence,
                )
            )
        return objects


@cli_register(format="yolov8", task=Task.INSTANCE_SEGMENTATION)
class YOLOv8InstanceSegmentationInput(_YOLOv8BaseInput, InstanceSegmentationInput):
    def get_labels(self) -> Iterable[ImageInstanceSegmentation]:
        """Read instance segmentation annotations from YOLOv8 format.

        Each .txt annotation file contains one object per line in format:
        <category_id> <x1> <y1> <x2> <y2> ... [<confidence>]
        where coordinates are normalized to [0,1] range. An odd number of values
        after the class ID means that the last one is the confidence, as written
        for predictions, which must be in [0,1]. Blank lines are ignored.

        Images without a label file are skipped and reported in one warning at
        the end, unless include_images_without_label_file is set.

        Returns:
            Iterator of ImageInstanceSegmentation containing the image metadata
            and its object annotations with absolute pixel coordinates.

        Raises:
            YOLOLabelError: If a label file cannot be read or has a malformed line.
                The message names the file and, for a malformed line, the line.
        """
        category_id_to_category = {
            category.id: category for category in self.get_categories()
        }
        labels_dir = self._labels_dir()
        missing_count = 0
        first_missing_paths: List[Path] = []
        for image in self.get_images():
            label_path = (labels_dir / image.filename).with_suffix(".txt")
            lines = _read_label_lines(label_path)
            if lines is None:
                if self._include_images_without_label_file:
                    yield ImageInstanceSegmentation(image=image, objects=[])
                else:
                    missing_count += 1
                    if len(first_missing_paths) < 5:
                        first_missing_paths.append(label_path)
                continue

            yield ImageInstanceSegmentation(
                image=image,
                objects=self._parse_segmentations(
                    label_path=label_path,
                    lines=lines,
                    image=image,
                    category_id_to_category=category_id_to_category,
                ),
            )
        _log_missing_label_files(
            first_label_paths=first_missing_paths, count=missing_count
        )

    def _parse_segmentations(
        self,
        label_path: Path,
        lines: List[Tuple[int, List[str]]],
        image: Image,
        category_id_to_category: Dict[int, Category],
    ) -> List[SingleInstanceSegmentation]:
        """Parse the lines of one label file into objects."""
        objects = []
        for line_number, values in lines:
            category, numbers = _parse_label_line(
                label_path=label_path,
                line_number=line_number,
                values=values,
                category_id_to_category=category_id_to_category,
            )
            confidence = None
            # Coordinates come in pairs, so an odd count ends with a confidence.
            if len(numbers) % 2 == 1:
                confidence = _check_confidence(
                    label_path=label_path,
                    line_number=line_number,
                    confidence=numbers.pop(),
                )

            xs = [x * image.width for x in numbers[::2]]
            ys = [y * image.height for y in numbers[1::2]]
            objects.append(
                SingleInstanceSegmentation(
                    category=category,
                    segmentation=MultiPolygon(polygons=[list(zip(xs, ys))]),
                    confidence=confidence,
                )
            )
        return objects


class _YOLOv8BaseOutput:
    @staticmethod
    def add_cli_arguments(parser: ArgumentParser) -> None:
        parser.add_argument(
            "--output-file",
            type=Path,
            required=True,
            help="Output data.yaml file",
        )
        parser.add_argument(
            "--output-split",
            type=str,
            default="train",
            help="Split to use",
        )
        parser.add_argument(
            "--save-confidence",
            action="store_true",
            help="Write the confidence of each object that has one. YOLO "
            "training can't use such files",
        )

    def __init__(
        self,
        output_file: Path,
        output_split: str,
        save_confidence: bool = False,
    ) -> None:
        self._output_file = output_file
        self._output_split = output_split
        self._save_confidence = save_confidence


@cli_register(format="yolov8", task=Task.OBJECT_DETECTION)
class YOLOv8ObjectDetectionOutput(_YOLOv8BaseOutput, ObjectDetectionOutput):
    def save(self, label_input: ObjectDetectionInput) -> None:
        # Write config file.
        self._output_file.parent.mkdir(parents=True, exist_ok=True)
        _save_dataset_yaml(
            output_file=self._output_file,
            output_split=self._output_split,
            categories=list(label_input.get_categories()),
        )

        # Write label files.
        labels_dir = self._output_file.parent / "labels"
        missing_count = 0
        for label in label_input.get_labels():
            label_path = (labels_dir / label.image.filename).with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            with label_path.open("w") as file:
                for obj in label.objects:
                    cx, cy, w, h = obj.box.to_format(format=BoundingBoxFormat.CXCYWH)
                    rcx = cx / label.image.width
                    rcy = cy / label.image.height
                    rw = w / label.image.width
                    rh = h / label.image.height
                    line = f"{obj.category.id} {rcx} {rcy} {rw} {rh}"
                    if self._save_confidence:
                        line += _confidence_suffix(obj.confidence)
                        missing_count += obj.confidence is None
                    file.write(f"{line}\n")
        _log_missing_confidences(count=missing_count)


@cli_register(format="yolov8", task=Task.INSTANCE_SEGMENTATION)
class YOLOv8InstanceSegmentationOutput(_YOLOv8BaseOutput, InstanceSegmentationOutput):
    def save(self, label_input: InstanceSegmentationInput) -> None:
        # Write config file.
        self._output_file.parent.mkdir(parents=True, exist_ok=True)
        _save_dataset_yaml(
            output_file=self._output_file,
            output_split=self._output_split,
            categories=list(label_input.get_categories()),
        )

        # Write label files.
        labels_dir = self._output_file.parent / "labels"
        missing_count = 0
        for label in label_input.get_labels():
            label_path = (labels_dir / label.image.filename).with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            with label_path.open("w") as file:
                for obj in label.objects:
                    if not isinstance(obj.segmentation, MultiPolygon):
                        raise ValueError(
                            f"YOLOv8 format only supports MultiPolygon segmentation."
                        )
                    polygons = obj.segmentation.polygons
                    if not polygons or any(len(polygon) == 0 for polygon in polygons):
                        raise ValueError(
                            f"Object of category '{obj.category.name}' in image "
                            f"'{label.image.filename}' has an empty polygon, which "
                            "can't be written in YOLO format."
                        )
                    polygon = _multipolygon_to_polygon(multipolygon=obj.segmentation)
                    polygon_str = " ".join(
                        [
                            f"{x / label.image.width} {y / label.image.height}"
                            for x, y in polygon
                        ]
                    )
                    line = f"{obj.category.id} {polygon_str}"
                    if self._save_confidence:
                        line += _confidence_suffix(obj.confidence)
                        missing_count += obj.confidence is None
                    file.write(f"{line}\n")
        _log_missing_confidences(count=missing_count)


def _save_dataset_yaml(
    output_file: Path,
    output_split: str,
    categories: List[Category],
) -> None:
    with output_file.open("w") as file:
        yaml.dump(
            {
                "path": ".",
                output_split: "images",
                "nc": len(categories),
                "names": {category.id: category.name for category in categories},
            },
            file,
        )


def _multipolygon_to_polygon(
    multipolygon: MultiPolygon,
) -> List[Point]:
    """Convert MultiPolygon to polygon.

    YOLOv8 segmentation format only supports single polygons. To convert
    MultiPolygon to a single polygon, we take the first point of every polygon
    and create a zero-width link with the first point of the next polygon.

    Note: This approach might create self-intersecting polygons and may cause issues
    e.g. if the representation mixes clockwise and counter-clockwise polygons.
    """
    if len(multipolygon.polygons) == 0:
        raise ValueError("Cannot convert empty MultiPolygon to polygon.")

    # First add all the polygons. Note we add the first point of every polygon
    # also at the end to close it.
    out_polygon = []
    for polygon in multipolygon.polygons:
        out_polygon.extend(polygon)
        out_polygon.append(polygon[0])

    # The 'cursor' is now at the end (first) point of the last polygon. We need to close
    # the polygon by adding the first points of all the other polygons in reverse order.
    for polygon in reversed(multipolygon.polygons[:-1]):
        out_polygon.append(polygon[0])

    return out_polygon


def _log_missing_label_files(first_label_paths: List[Path], count: int) -> None:
    """Log one warning for the images skipped for lack of a label file."""
    if count > 0:
        logger.warning(
            f"{count} images have no label file and were skipped. "
            f"First {len(first_label_paths)}: "
            f"{', '.join(str(p) for p in first_label_paths)}"
        )


def _confidence_suffix(confidence: Optional[float]) -> str:
    """Return the text that adds the confidence to a label line, if there is one."""
    return "" if confidence is None else f" {float(confidence)}"


def _log_missing_confidences(count: int) -> None:
    """Log one warning for the objects written without a confidence."""
    if count > 0:
        logger.warning(
            f"{count} objects have no confidence and were written without one, "
            "although save_confidence is set."
        )


def _read_label_lines(label_path: Path) -> Optional[List[Tuple[int, List[str]]]]:
    """Read a label file into (line number, values) pairs, skipping blank lines.

    Line numbers start at 1 and count blank lines. Returns None if the file does
    not exist.
    """
    try:
        # utf-8-sig drops the byte order mark that some Windows tools add.
        with label_path.open(encoding="utf-8-sig") as file:
            return [
                (line_number, line.split())
                for line_number, line in enumerate(file, start=1)
                if line.strip()
            ]
    except (FileNotFoundError, NotADirectoryError):
        # Not checked with Path.exists(), which since Python 3.14 also returns False
        # for a file in a folder without access.
        return None
    except (OSError, UnicodeDecodeError) as error:
        raise YOLOLabelError(
            f"{label_path}: cannot read label file: {error}"
        ) from error


def _parse_label_line(
    label_path: Path,
    line_number: int,
    values: List[str],
    category_id_to_category: Dict[int, Category],
) -> Tuple[Category, List[float]]:
    """Parse a line into its category and the numbers that follow the class ID."""
    try:
        category_id = int(values[0])
    except ValueError:
        raise _label_error(
            label_path=label_path,
            line_number=line_number,
            reason=f"class ID {values[0]!r} is not an integer",
        ) from None
    if category_id not in category_id_to_category:
        raise _label_error(
            label_path=label_path,
            line_number=line_number,
            reason=f"unknown class ID {category_id}",
        )

    numbers = []
    for value in values[1:]:
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        if not math.isfinite(number):
            raise _label_error(
                label_path=label_path,
                line_number=line_number,
                reason=f"{value!r} is not a finite number",
            )
        numbers.append(number)
    return category_id_to_category[category_id], numbers


def _check_confidence(label_path: Path, line_number: int, confidence: float) -> float:
    if not 0 <= confidence <= 1:
        raise _label_error(
            label_path=label_path,
            line_number=line_number,
            reason=f"confidence {confidence} is outside 0 to 1",
        )
    return confidence


def _label_error(label_path: Path, line_number: int, reason: str) -> YOLOLabelError:
    return YOLOLabelError(f"{label_path}, line {line_number}: {reason}")
