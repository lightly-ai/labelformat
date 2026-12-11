from __future__ import annotations

from typing import cast

import numpy as np
import pytest

import labelformat.formats.coco_segmentation_helpers as coco_segmentation_helpers
from labelformat.formats.coco_segmentation_helpers import (
    COCOInstanceSegmentationMultiPolygon,
    COCOInstanceSegmentationRLE,
)
from labelformat.model.binary_mask_segmentation import RLEDecoderEncoder
from labelformat.model.bounding_box import BoundingBox
from labelformat.types import ParseError


def test_coco_segmentation_to_binary_mask_rle_roundtrip() -> None:
    mask = np.array([[0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.int_)
    counts = RLEDecoderEncoder.encode_column_wise_rle(binary_mask=mask)
    segmentation: COCOInstanceSegmentationRLE = {
        "counts": counts,
        "size": [mask.shape[0], mask.shape[1]],
    }
    bbox = [1.0, 2.0, 3.0, 4.0]

    result = coco_segmentation_helpers.coco_segmentation_to_binary_mask_rle(
        segmentation=segmentation, bbox=bbox
    )

    np.testing.assert_array_equal(result.get_binary_mask(), mask)
    assert result.bounding_box == BoundingBox(xmin=1.0, ymin=2.0, xmax=4.0, ymax=6.0)


@pytest.mark.parametrize(
    "counts, mask",
    [
        # The strings are the output of pycocotools.mask.encode for these masks.
        ("04", [[1, 1], [1, 1]]),
        ("13", [[0, 1], [1, 1]]),
        ("321O4", [[0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]),
    ],
)
def test_coco_segmentation_to_binary_mask_rle__compressed_counts(
    counts: str, mask: list[list[int]]
) -> None:
    expected_mask = np.array(mask, dtype=np.int_)
    segmentation = cast(
        COCOInstanceSegmentationRLE,
        {"counts": counts, "size": list(expected_mask.shape)},
    )

    result = coco_segmentation_helpers.coco_segmentation_to_binary_mask_rle(
        segmentation=segmentation, bbox=[0.0, 0.0, 1.0, 1.0]
    )

    np.testing.assert_array_equal(result.get_binary_mask(), expected_mask)


def test_coco_segmentation_to_binary_mask_rle__compressed_counts_rectangle() -> None:
    expected_mask = np.zeros((40, 50), dtype=np.int_)
    expected_mask[5:35, 10:45] = 1
    expected_mask[15:25, 20:30] = 0
    # The output of pycocotools.mask.encode for this mask.
    counts = (
        "e<n0:000000000000000000\\O000000000000000000000000000000000000000d0000000"
        "0000000000000000000000S6"
    )

    result = coco_segmentation_helpers.coco_segmentation_to_binary_mask_rle(
        segmentation=cast(
            COCOInstanceSegmentationRLE, {"counts": counts, "size": [40, 50]}
        ),
        bbox=[10.0, 5.0, 35.0, 30.0],
    )

    np.testing.assert_array_equal(result.get_binary_mask(), expected_mask)


@pytest.mark.parametrize(
    "counts, error",
    [
        ("0P", "Truncated compressed RLE counts"),
        ("0 4", "Invalid character ' ' in compressed RLE counts"),
    ],
)
def test_coco_segmentation_to_binary_mask_rle__invalid_compressed_counts(
    counts: str, error: str
) -> None:
    segmentation = cast(COCOInstanceSegmentationRLE, {"counts": counts, "size": [2, 2]})

    with pytest.raises(ParseError, match=error):
        coco_segmentation_helpers.coco_segmentation_to_binary_mask_rle(
            segmentation=segmentation, bbox=[0.0, 0.0, 1.0, 1.0]
        )


def test_coco_segmentation_to_multipolygon() -> None:
    coco_segmentation: COCOInstanceSegmentationMultiPolygon = [
        [0, 0, 1, 0, 1, 1, 0, 1],
        [2.5, 2, 3.5, 2, 3.5, 3, 2.5, 3],
    ]

    multipolygon = coco_segmentation_helpers.coco_segmentation_to_multipolygon(
        coco_segmentation=coco_segmentation
    )

    assert multipolygon.polygons == [
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        [(2.5, 2.0), (3.5, 2.0), (3.5, 3.0), (2.5, 3.0)],
    ]


def test_coco_segmentation_to_multipolygon_rejects_odd_length() -> None:
    coco_segmentation: COCOInstanceSegmentationMultiPolygon = [[0, 0, 1, 0, 1]]

    with pytest.raises(ParseError, match="Invalid polygon with 5 points"):
        coco_segmentation_helpers.coco_segmentation_to_multipolygon(
            coco_segmentation=coco_segmentation
        )
