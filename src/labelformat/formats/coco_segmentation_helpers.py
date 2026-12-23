from __future__ import annotations

from typing import List, TypedDict

from labelformat.model.binary_mask_segmentation import (
    BinaryMaskSegmentation,
    RLEDecoderEncoder,
)
from labelformat.model.bounding_box import BoundingBox, BoundingBoxFormat
from labelformat.model.multipolygon import MultiPolygon
from labelformat.types import ParseError


class COCOInstanceSegmentationRLE(TypedDict):
    counts: list[int]
    size: list[int]


COCOInstanceSegmentationMultiPolygon = List[List[float]]


def coco_segmentation_to_binary_mask_rle(
    segmentation: COCOInstanceSegmentationRLE, bbox: list[float]
) -> BinaryMaskSegmentation:
    # COCO files can also store the counts in the compressed string format of
    # pycocotools, for example in model predictions.
    counts: list[int] | str = segmentation["counts"]
    if isinstance(counts, str):
        counts = _decode_compressed_rle_counts(counts=counts)
    height, width = segmentation["size"]
    binary_mask = RLEDecoderEncoder.decode_column_wise_rle(
        rle=counts, height=height, width=width
    )
    bounding_box = BoundingBox.from_format(bbox=bbox, format=BoundingBoxFormat.XYWH)
    return BinaryMaskSegmentation.from_binary_mask(
        binary_mask=binary_mask, bounding_box=bounding_box
    )


def _decode_compressed_rle_counts(counts: str) -> list[int]:
    """Decode RLE counts from the compressed string format of pycocotools.

    Each count is a group of characters. A character holds 5 bits of the value
    plus 48. The 0x20 bit marks that another character follows, and the 0x10 bit
    of the last character is the sign. From the fourth count on, a count is
    stored as the difference to the count two places before it.

    Args:
        counts: The compressed RLE counts string.

    Returns:
        The uncompressed RLE counts.
    """
    decoded: list[int] = []
    index = 0
    while index < len(counts):
        value = 0
        shift = 0
        more = True
        while more:
            if index >= len(counts):
                raise ParseError(f"Truncated compressed RLE counts: {counts!r}")
            chunk = ord(counts[index]) - 48
            if not 0 <= chunk < 64:
                raise ParseError(
                    f"Invalid character {counts[index]!r} in compressed RLE counts: "
                    f"{counts!r}"
                )
            value |= (chunk & 0x1F) << shift
            more = bool(chunk & 0x20)
            index += 1
            shift += 5
            if not more and chunk & 0x10:
                value -= 1 << shift
        if len(decoded) > 2:
            value += decoded[-2]
        decoded.append(value)
    return decoded


def coco_segmentation_to_multipolygon(
    coco_segmentation: COCOInstanceSegmentationMultiPolygon,
) -> MultiPolygon:
    """Convert COCO segmentation to MultiPolygon."""
    polygons = []
    for polygon in coco_segmentation:
        if len(polygon) % 2 != 0:
            raise ParseError(f"Invalid polygon with {len(polygon)} points: {polygon}")
        polygons.append(
            list(
                zip(
                    [float(x) for x in polygon[0::2]],
                    [float(x) for x in polygon[1::2]],
                )
            )
        )
    return MultiPolygon(polygons=polygons)


def _multipolygon_to_coco_segmentation(
    multipolygon: MultiPolygon,
) -> COCOInstanceSegmentationMultiPolygon:
    """Convert MultiPolygon to COCO segmentation."""
    coco_segmentation = []
    for polygon in multipolygon.polygons:
        coco_segmentation.append([x for point in polygon for x in point])
    return coco_segmentation


def _binary_mask_rle_to_coco_segmentation(
    binary_mask_rle: BinaryMaskSegmentation,
) -> COCOInstanceSegmentationRLE:
    binary_mask = binary_mask_rle.get_binary_mask()
    counts = RLEDecoderEncoder.encode_column_wise_rle(binary_mask)
    return {"counts": counts, "size": [binary_mask_rle.height, binary_mask_rle.width]}


def get_coco_segmentation(
    segmentation: BinaryMaskSegmentation | MultiPolygon,
) -> tuple[
    COCOInstanceSegmentationRLE | COCOInstanceSegmentationMultiPolygon,
    List[float],
]:
    """Returns coco segmentation and bbox in xywh format for the given segmentation."""
    if isinstance(segmentation, BinaryMaskSegmentation):
        return (
            _binary_mask_rle_to_coco_segmentation(segmentation),
            segmentation.bounding_box.to_format(BoundingBoxFormat.XYWH),
        )
    elif isinstance(segmentation, MultiPolygon):
        return (
            _multipolygon_to_coco_segmentation(segmentation),
            segmentation.bounding_box().to_format(BoundingBoxFormat.XYWH),
        )
    else:
        raise ValueError(f"Unsupported segmentation type: {type(segmentation)}")
