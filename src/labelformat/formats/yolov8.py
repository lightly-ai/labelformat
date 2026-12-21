import logging
import math
from argparse import ArgumentParser
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import yaml

from labelformat import utils
from labelformat.cli.registry import Task, cli_register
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
        with self._config_file.open() as file:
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
    - labels/: Contains annotation .txt files with normalized coordinates
    """

    def get_labels(self) -> Iterable[ImageObjectDetection]:
        """Read object detection annotations from YOLOv8 format.

        Each .txt annotation file contains one object per line in format:
        <category_id> <center_x> <center_y> <width> <height>
        where coordinates are normalized to [0,1] range.

        Returns:
            Iterator of ImageObjectDetection containing the image metadata
            and its object annotations with absolute pixel coordinates.
        """
        category_id_to_category = {
            category.id: category for category in self.get_categories()
        }
        labels_dir = self._labels_dir()
        for image in self.get_images():
            label_path = (labels_dir / image.filename).with_suffix(".txt")
            if not label_path.exists():
                if self._include_images_without_label_file:
                    yield ImageObjectDetection(image=image, objects=[])
                else:
                    logger.warning(
                        f"Label file '{label_path}' for image '{image.filename}' does not exist. Skipping this image."
                    )
                continue

            try:
                with label_path.open() as file:
                    label_data = [line.strip().split() for line in file if line.strip()]
            except OSError as e:
                logger.error(
                    f"Failed to access label file '{label_path}' for image '{image.filename}': {e}"
                )
                continue
            except ValueError as e:
                logger.error(
                    f"Error reading contents of label file '{label_path}' for image '{image.filename}': {e}"
                )
                continue

            objects = []
            for entry in label_data:
                if len(entry) != 5:
                    logger.warning(
                        f"Invalid label format in file '{label_path}' for image '{image.filename}'. Skipping this annotation."
                    )
                    continue

                try:
                    category_id, rcx, rcy, rw, rh = entry
                    cx = float(rcx) * image.width
                    cy = float(rcy) * image.height
                    w = float(rw) * image.width
                    h = float(rh) * image.height
                    objects.append(
                        SingleObjectDetection(
                            category=category_id_to_category[int(category_id)],
                            box=BoundingBox.from_format(
                                bbox=[cx, cy, w, h],
                                format=BoundingBoxFormat.CXCYWH,
                            ),
                        )
                    )
                except (ValueError, KeyError) as e:
                    logger.error(
                        f"Error processing annotation in file '{label_path}' for image '{image.filename}': {e}"
                    )
                    continue

            yield ImageObjectDetection(
                image=image,
                objects=objects,
            )


@cli_register(format="yolov8", task=Task.INSTANCE_SEGMENTATION)
class YOLOv8InstanceSegmentationInput(_YOLOv8BaseInput, InstanceSegmentationInput):
    def get_labels(self) -> Iterable[ImageInstanceSegmentation]:
        category_id_to_category = {
            category.id: category for category in self.get_categories()
        }
        labels_dir = self._labels_dir()
        for image in self.get_images():
            label_path = (labels_dir / image.filename).with_suffix(".txt")
            if not label_path.exists():
                if self._include_images_without_label_file:
                    yield ImageInstanceSegmentation(image=image, objects=[])
                else:
                    logger.warning(
                        f"Label file '{label_path}' for image '{image.filename}' does not exist. Skipping this image."
                    )
                continue
            with label_path.open() as file:
                label_data = [line.split() for line in file if line.strip()]

            objects = []
            for row in label_data:
                category_id, xy_points = row[0], row[1:]
                xs = [float(x) * image.width for x in xy_points[::2]]
                ys = [float(y) * image.height for y in xy_points[1::2]]
                objects.append(
                    SingleInstanceSegmentation(
                        category=category_id_to_category[int(category_id)],
                        segmentation=MultiPolygon(
                            polygons=[
                                list(zip(xs, ys)),
                            ],
                        ),
                    )
                )
            yield ImageInstanceSegmentation(
                image=image,
                objects=objects,
            )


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

    def __init__(
        self,
        output_file: Path,
        output_split: str,
    ) -> None:
        self._output_file = output_file
        self._output_split = output_split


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
        for label in label_input.get_labels():
            label_path = (labels_dir / label.image.filename).with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            with label_path.open("w") as file:
                for obj in label.objects:
                    box = _clip_box(
                        box=obj.box, width=label.image.width, height=label.image.height
                    )
                    if box is None:
                        logger.warning(
                            f"Box {obj.box} is outside of image '{label.image.filename}'. Skipping this annotation."
                        )
                        continue
                    cx, cy, w, h = box.to_format(format=BoundingBoxFormat.CXCYWH)
                    rcx = cx / label.image.width
                    rcy = cy / label.image.height
                    rw = w / label.image.width
                    rh = h / label.image.height
                    file.write(f"{obj.category.id} {rcx} {rcy} {rw} {rh}\n")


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
        for label in label_input.get_labels():
            label_path = (labels_dir / label.image.filename).with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            with label_path.open("w") as file:
                for obj in label.objects:
                    if not isinstance(obj.segmentation, MultiPolygon):
                        raise ValueError(
                            f"YOLOv8 format only supports MultiPolygon segmentation."
                        )
                    segmentation = _clip_multipolygon(
                        multipolygon=obj.segmentation,
                        width=label.image.width,
                        height=label.image.height,
                    )
                    if obj.segmentation.polygons and not segmentation.polygons:
                        logger.warning(
                            f"A polygon is outside of image '{label.image.filename}'. Skipping this annotation."
                        )
                        continue
                    polygon = _multipolygon_to_polygon(multipolygon=segmentation)
                    polygon_str = " ".join(
                        [
                            f"{x / label.image.width} {y / label.image.height}"
                            for x, y in polygon
                        ]
                    )
                    file.write(f"{obj.category.id} {polygon_str}\n")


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


def _clip_box(box: BoundingBox, width: int, height: int) -> Optional[BoundingBox]:
    """Clip a box to the image, or return None if it has no area there.

    A box that does not reach outside of the image is returned as it is.
    """
    clipped = BoundingBox(
        xmin=max(box.xmin, 0),
        ymin=max(box.ymin, 0),
        xmax=min(box.xmax, width),
        ymax=min(box.ymax, height),
    )
    if clipped == box:
        return box
    if clipped.xmin >= clipped.xmax or clipped.ymin >= clipped.ymax:
        return None
    return clipped


def _clip_multipolygon(
    multipolygon: MultiPolygon, width: int, height: int
) -> MultiPolygon:
    """Clip every part to the image and drop the parts that have no area there.

    A part that does not reach outside of the image is kept as it is.
    """
    polygons = []
    for polygon in multipolygon.polygons:
        if all(0 <= x <= width and 0 <= y <= height for x, y in polygon):
            polygons.append(polygon)
            continue
        clipped = polygon
        for axis, limit, sign in (
            (0, 0, 1),
            (0, width, -1),
            (1, 0, 1),
            (1, height, -1),
        ):
            clipped = _clip_polygon_to_half_plane(
                polygon=clipped, axis=axis, limit=limit, sign=sign
            )
        # Edges along the image border cancel out only up to rounding errors.
        if not math.isclose(_signed_area(polygon=clipped), 0.0, abs_tol=1e-6):
            polygons.append(clipped)
    return MultiPolygon(polygons=polygons)


def _clip_polygon_to_half_plane(
    polygon: Sequence[Point], axis: int, limit: float, sign: int
) -> List[Point]:
    """Keep the side of a line where `sign * (point[axis] - limit) >= 0`.

    This is one step of the Sutherland-Hodgman algorithm. If a concave polygon
    is cut into several pieces, they stay connected along the line.
    """
    out: List[Point] = []
    for start, end in zip([*polygon[-1:], *polygon[:-1]], polygon):
        start_inside = sign * (start[axis] - limit) >= 0
        end_inside = sign * (end[axis] - limit) >= 0
        if start_inside != end_inside:
            t = (limit - start[axis]) / (end[axis] - start[axis])
            other = start[1 - axis] + t * (end[1 - axis] - start[1 - axis])
            # The median, as rounding can put the point just past the end of the edge.
            other = sorted((start[1 - axis], other, end[1 - axis]))[1]
            out.append((limit, other) if axis == 0 else (other, limit))
        if end_inside:
            out.append(end)
    return out


def _signed_area(polygon: Sequence[Point]) -> float:
    return 0.5 * sum(
        x0 * y1 - x1 * y0
        for (x0, y0), (x1, y1) in zip([*polygon[-1:], *polygon[:-1]], polygon)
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
