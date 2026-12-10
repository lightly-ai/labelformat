"""Tests for mask utilities."""

import tempfile
import warnings
from collections import deque
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from labelformat.mask_utils import (
    binarize_mask,
    extract_instance_masks,
    mask_to_binary_mask_segmentation,
    mask_to_multipolygon,
    match_image_mask_pairs,
    multipolygon_to_mask,
)
from labelformat.model.multipolygon import MultiPolygon


class TestBinarizeMask:
    def test_binarize_with_threshold(self, tmp_path: Path) -> None:
        """Test binarization with a fixed threshold."""
        # Create a simple grayscale image
        mask: NDArray[np.uint8] = np.array([[100, 200], [50, 150]], dtype=np.uint8)
        mask_path = tmp_path / "test_mask.png"
        cv2.imwrite(str(mask_path), mask)

        # Binarize with threshold 100
        result = binarize_mask(mask_path=mask_path, threshold=100)
        expected: NDArray[np.uint8] = np.array([[0, 1], [0, 1]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_binarize_with_otsu(self, tmp_path: Path) -> None:
        """Test binarization with Otsu automatic threshold."""
        # Create a bimodal image suitable for Otsu
        mask: NDArray[np.uint8] = np.array([[50, 50], [200, 200]], dtype=np.uint8)
        mask_path = tmp_path / "test_mask.png"
        cv2.imwrite(str(mask_path), mask)

        # Binarize with Otsu (None threshold)
        result = binarize_mask(mask_path=mask_path, threshold=None)
        expected: NDArray[np.uint8] = np.array([[0, 0], [1, 1]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_binarize_file_not_found(self) -> None:
        """Test error handling for missing file."""
        with pytest.raises(RuntimeError, match="Failed to read mask image"):
            binarize_mask(mask_path=Path("nonexistent.png"))


class TestExtractInstanceMasks:
    def test_single_instance(self) -> None:
        """Test extraction of a single connected component."""
        mask: NDArray[np.uint8] = np.array(
            [[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8
        )

        instances = extract_instance_masks(binary_mask=mask)
        assert len(instances) == 1
        expected: NDArray[np.uint8] = np.array(
            [[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8
        )
        np.testing.assert_array_equal(instances[0], expected)

    def test_multiple_instances(self) -> None:
        """Test extraction of multiple connected components."""
        mask: NDArray[np.uint8] = np.array(
            [[1, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 0]], dtype=np.uint8
        )

        instances = extract_instance_masks(binary_mask=mask)
        assert len(instances) == 2

        # First instance (left blob)
        expected1: NDArray[np.uint8] = np.array(
            [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8
        )

        # Second instance (right blob)
        expected2: NDArray[np.uint8] = np.array(
            [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=np.uint8
        )

        # Check that we get both instances (order may vary)
        found_instance1 = any(np.array_equal(inst, expected1) for inst in instances)
        found_instance2 = any(np.array_equal(inst, expected2) for inst in instances)
        assert found_instance1 and found_instance2

    def test_empty_mask(self) -> None:
        """Test extraction from empty mask."""
        mask: NDArray[np.uint8] = np.zeros((3, 3), dtype=np.uint8)
        instances = extract_instance_masks(binary_mask=mask)
        assert len(instances) == 0


class TestMaskToMultipolygon:
    @pytest.mark.parametrize(
        "mask, expected",
        [
            # A single pixel.
            ([[0, 0, 0], [0, 1, 0], [0, 0, 0]], [(1, 1), (2, 1), (2, 2), (1, 2)]),
            # A 2x2 square.
            (
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                [(1, 1), (3, 1), (3, 3), (1, 3)],
            ),
            # A line 1 px high.
            (
                [[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]],
                [(1, 1), (4, 1), (4, 2), (1, 2)],
            ),
            # An L shape.
            (
                [[1, 0], [1, 0], [1, 1]],
                [(0, 0), (1, 0), (1, 2), (2, 2), (2, 3), (0, 3)],
            ),
            # A ^ shape.
            (
                [[0, 1, 0], [1, 0, 1]],
                [
                    (1, 0),
                    (2, 0),
                    (2, 1),
                    (3, 1),
                    (3, 2),
                    (2, 2),
                    (2, 1),
                    (1, 1),
                    (1, 2),
                    (0, 2),
                    (0, 1),
                    (1, 1),
                ],
            ),
            # Two pixels that touch diagonally.
            (
                [[1, 0], [0, 1]],
                [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (1, 2), (1, 1), (0, 1)],
            ),
            # A ring with a hole. Only the outer outline is traced.
            ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], [(0, 0), (3, 0), (3, 3), (0, 3)]),
            # Two components. Only the topmost-leftmost one is traced.
            ([[1, 0, 0], [0, 0, 1]], [(0, 0), (1, 0), (1, 1), (0, 1)]),
            # Two L shapes that touch at two corners. They give one outline.
            (
                [[1, 1, 0], [1, 0, 1], [0, 1, 1]],
                [(0, 0), (2, 0), (2, 1), (3, 1), (3, 3), (1, 3), (1, 2), (0, 2)],
            ),
            # A mask that touches the image border.
            ([[1, 1], [1, 1]], [(0, 0), (2, 0), (2, 2), (0, 2)]),
        ],
    )
    def test_mask_to_multipolygon__exact_outline(
        self, mask: List[List[int]], expected: List[Tuple[int, int]]
    ) -> None:
        result = mask_to_multipolygon(binary_mask=np.array(mask, dtype=np.uint8))
        assert result.polygons == [[(float(x), float(y)) for x, y in expected]]

    def test_mask_to_multipolygon__empty_mask(self) -> None:
        mask: NDArray[np.uint8] = np.zeros((3, 3), dtype=np.uint8)
        assert mask_to_multipolygon(binary_mask=mask) == MultiPolygon(polygons=[])

    def test_mask_to_multipolygon__rdp_fallback_keeps_outline(self) -> None:
        mask: NDArray[np.uint8] = np.array([[1, 1], [1, 1]], dtype=np.uint8)
        result = mask_to_multipolygon(binary_mask=mask, approx_epsilon=0.3)
        assert result.polygons == [[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]]

    def test_mask_to_multipolygon__nonbinary_values(self) -> None:
        mask: NDArray[np.uint8] = np.array(
            [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8
        )
        result = mask_to_multipolygon(binary_mask=(mask * 255).astype(np.uint8))
        assert result.polygons == [[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]]


_RECTANGLE = [(1.0, 1.0), (4.0, 1.0), (4.0, 3.0), (1.0, 3.0)]
_RECTANGLE_MASK = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0],
]


class TestMultipolygonToMask:
    @pytest.mark.parametrize(
        "polygons, width, height, expected",
        [
            pytest.param([_RECTANGLE], 5, 4, _RECTANGLE_MASK, id="rectangle"),
            pytest.param(
                [[(0.0, 0.0), (4.0, 0.0), (0.0, 4.0)]],
                4,
                4,
                [[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]],
                id="triangle",
            ),
            pytest.param(
                [[(-2.0, -1.0), (2.0, -1.0), (2.0, 2.0), (-2.0, 2.0)]],
                4,
                3,
                [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]],
                id="partly_outside_negative",
            ),
            pytest.param(
                [
                    [(0.0, 0.0), (3.0, 0.0), (3.0, 2.0), (0.0, 2.0)],
                    [(1.0, 1.0), (4.0, 1.0), (4.0, 3.0), (1.0, 3.0)],
                ],
                4,
                3,
                [[1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 1]],
                id="overlapping_parts",
            ),
            pytest.param(
                [
                    [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)],
                    [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)],
                ],
                4,
                4,
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                id="identical_parts",
            ),
            pytest.param(
                [
                    [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
                    [(2.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0)],
                ],
                4,
                2,
                [[1, 1, 1, 1], [1, 1, 1, 1]],
                id="shared_edge",
            ),
            pytest.param(
                [[(0.0, 0.0), (4.0, 4.0), (4.0, 0.0), (0.0, 4.0)]],
                4,
                4,
                [[0, 0, 0, 0], [1, 0, 0, 1], [1, 1, 1, 1], [1, 0, 0, 1]],
                id="self_crossing",
            ),
            pytest.param(
                [[(0.5, 0.5), (2.5, 0.5), (2.5, 2.5), (0.5, 2.5)]],
                4,
                4,
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                id="half_pixel_vertices",
            ),
            pytest.param(
                [[(0.5, 0.5), (3.5, 3.5), (0.5, 3.5)]],
                4,
                4,
                [[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0]],
                id="diagonal_through_centers",
            ),
            pytest.param(
                [list(reversed(_RECTANGLE))], 5, 4, _RECTANGLE_MASK, id="reversed"
            ),
            pytest.param(
                [
                    [
                        (1.0, 1.0),
                        (1.0, 1.0),
                        (4.0, 1.0),
                        (4.0, 3.0),
                        (4.0, 3.0),
                        (1.0, 3.0),
                    ]
                ],
                5,
                4,
                _RECTANGLE_MASK,
                id="repeated_vertices",
            ),
            pytest.param(
                [_RECTANGLE + [(1.0, 1.0)]], 5, 4, _RECTANGLE_MASK, id="closed_ring"
            ),
            pytest.param(
                [[(1.2, 0.0), (1.4, 0.0), (1.4, 3.0), (1.2, 3.0)]],
                3,
                3,
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                id="subpixel_sliver",
            ),
            pytest.param([], 3, 2, [[0, 0, 0], [0, 0, 0]], id="empty"),
        ],
    )
    def test_multipolygon_to_mask__expected_mask(
        self,
        polygons: List[List[Tuple[float, float]]],
        width: int,
        height: int,
        expected: List[List[int]],
    ) -> None:
        result = multipolygon_to_mask(
            multipolygon=MultiPolygon(polygons=polygons), width=width, height=height
        )
        assert result.dtype == np.bool_
        assert np.array_equal(result, np.array(expected, dtype=bool))

    def test_multipolygon_to_mask__fewer_than_3_vertices_raises(self) -> None:
        with pytest.raises(ValueError, match="at least 3 points"):
            multipolygon_to_mask(
                multipolygon=MultiPolygon(polygons=[[(0.0, 0.0), (1.0, 1.0)]]),
                width=3,
                height=3,
            )

    def test_multipolygon_to_mask__part_fully_outside(self) -> None:
        outside = MultiPolygon(polygons=[[(10.0, 10.0), (12.0, 10.0), (12.0, 12.0)]])
        result = multipolygon_to_mask(multipolygon=outside, width=4, height=3)
        assert np.array_equal(result, np.zeros((3, 4), dtype=bool))

        rectangle = MultiPolygon(polygons=[_RECTANGLE])
        for width, height in [(0, 0), (0, 3), (4, 0)]:
            result = multipolygon_to_mask(
                multipolygon=rectangle, width=width, height=height
            )
            assert result.shape == (height, width)

    def test_multipolygon_to_mask__huge_polygon_outside_image(self) -> None:
        huge = MultiPolygon(
            polygons=[[(-1e4, -1e4), (1e4, -1e4), (1e4, 1e4), (-1e4, 1e4)]]
        )
        result = multipolygon_to_mask(multipolygon=huge, width=4, height=3)
        assert np.array_equal(result, np.ones((3, 4), dtype=bool))

    def test_multipolygon_to_mask__shared_oblique_edge_has_no_gap(self) -> None:
        # Both parts share the edge (1.6, 1.1)-(4.0, 7.5), traversed in opposite
        # directions. The center (2.5, 3.5) lies exactly on it.
        part_1 = [(4.0, 7.5), (1.6, 1.1), (34.8, -7.7)]
        part_2 = [(1.6, 1.1), (4.0, 7.5), (-29.2, 16.3)]
        mask_1 = multipolygon_to_mask(
            multipolygon=MultiPolygon(polygons=[part_1]), width=8, height=8
        )
        mask_2 = multipolygon_to_mask(
            multipolygon=MultiPolygon(polygons=[part_2]), width=8, height=8
        )
        union = multipolygon_to_mask(
            multipolygon=MultiPolygon(polygons=[part_1, part_2]), width=8, height=8
        )
        # Exactly one of the two parts claims the pixel on the shared edge.
        assert mask_1[3, 2] != mask_2[3, 2]
        assert union[3, 2]
        assert not (mask_1 & mask_2).any()
        assert np.array_equal(union, mask_1 | mask_2)

    @pytest.mark.parametrize(
        "bad", [float("nan"), float("inf"), float("-inf"), 1e10, -1e10, 1e200]
    )
    def test_multipolygon_to_mask__invalid_vertex_raises(self, bad: float) -> None:
        polygon = [(0.0, 0.0), (bad, 0.0), (2.0, 2.0)]
        with pytest.raises(ValueError, match="finite"):
            multipolygon_to_mask(
                multipolygon=MultiPolygon(polygons=[polygon]), width=4, height=3
            )

    def test_multipolygon_to_mask__huge_finite_values_no_warnings(self) -> None:
        huge = MultiPolygon(
            polygons=[[(-1e9, -1e9), (1e9, -1e9), (1e9, 1e9), (-1e9, 1e9)]]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.errstate(all="raise"):
                result = multipolygon_to_mask(multipolygon=huge, width=4, height=3)
        assert np.array_equal(result, np.ones((3, 4), dtype=bool))

    def test_multipolygon_to_mask__huge_diagonal_keeps_precision(self) -> None:
        # The diagonal edge must keep the pixel center when x0 is -1e9.
        huge = MultiPolygon(polygons=[[(-1e9, -1e9), (1e9, 1e9), (1e9, -1e9)]])
        result = multipolygon_to_mask(multipolygon=huge, width=4, height=3)
        expected = np.array(
            [[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1]],
            dtype=bool,
        )
        assert np.array_equal(result, expected)

    def test_multipolygon_to_mask__non_integer_vertices(self) -> None:
        # Column centers 0.5, 1.5, 2.5 all lie in (0.3, 2.6]. Of the row centers,
        # only 1.5 lies in (0.7, 2.4].
        polygon = MultiPolygon(
            polygons=[[(0.3, 0.7), (2.6, 0.7), (2.6, 2.4), (0.3, 2.4)]]
        )
        result = multipolygon_to_mask(multipolygon=polygon, width=3, height=3)
        expected = [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
        assert np.array_equal(result, np.array(expected, dtype=bool))

    def test_mask_to_multipolygon__round_trip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            mask = (rng.random((12, 15)) < 0.45).astype(np.uint8)
            for component in extract_instance_masks(binary_mask=mask):
                result = multipolygon_to_mask(
                    multipolygon=mask_to_multipolygon(binary_mask=component),
                    width=15,
                    height=12,
                )
                assert np.array_equal(result, _fill_holes(component != 0))

    def test_mask_to_multipolygon__large_mask_round_trips(self) -> None:
        yy, xx = np.mgrid[0:300, 0:400]
        mask = (((yy - 150) / 120) ** 2 + ((xx - 200) / 170) ** 2 <= 1).astype(np.uint8)
        result = multipolygon_to_mask(
            multipolygon=mask_to_multipolygon(binary_mask=mask), width=400, height=300
        )
        assert np.array_equal(result, mask != 0)


def _fill_holes(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Fill background pixels that cannot reach the border in 4-neighbor steps."""
    height, width = mask.shape
    reached = np.zeros_like(mask)
    queue = deque(
        (row, col)
        for row in range(height)
        for col in range(width)
        if (row in (0, height - 1) or col in (0, width - 1)) and not mask[row, col]
    )
    for row, col in queue:
        reached[row, col] = True
    while queue:
        row, col = queue.popleft()
        for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if (
                0 <= r < height
                and 0 <= c < width
                and not mask[r, c]
                and not reached[r, c]
            ):
                reached[r, c] = True
                queue.append((r, c))
    result: NDArray[np.bool_] = mask | ~reached
    return result


class TestMaskToBinaryMaskSegmentation:
    def test_simple_mask(self) -> None:
        """Test conversion to BinaryMaskSegmentation."""
        mask: NDArray[np.uint8] = np.array(
            [[0, 1, 1], [0, 1, 1], [0, 0, 0]], dtype=np.uint8
        )

        binary_seg = mask_to_binary_mask_segmentation(binary_mask=mask)
        assert binary_seg.width == 3
        assert binary_seg.height == 3

        # Verify we can reconstruct the mask
        reconstructed = binary_seg.get_binary_mask()
        np.testing.assert_array_equal(reconstructed, mask.astype(np.int_))


class TestMatchImageMaskPairs:
    def test_stem_matching(self, tmp_path: Path) -> None:
        """Test matching files by stem name."""
        # Create test files
        (tmp_path / "images").mkdir()
        (tmp_path / "masks").mkdir()

        # Create image files
        (tmp_path / "images" / "img001.jpg").touch()
        (tmp_path / "images" / "img002.jpg").touch()

        # Create matching mask files
        (tmp_path / "masks" / "img001.png").touch()
        (tmp_path / "masks" / "img002.png").touch()

        pairs = match_image_mask_pairs(
            image_glob="images/*.jpg",
            mask_glob="masks/*.png",
            base_path=tmp_path,
            pairing_mode="stem",
        )

        assert len(pairs) == 2
        # Verify both pairs are found
        pair_stems = {(img.stem, mask.stem) for img, mask in pairs}
        expected_stems = {("img001", "img001"), ("img002", "img002")}
        assert pair_stems == expected_stems

    def test_index_matching(self, tmp_path: Path) -> None:
        """Test matching files by sorted index."""
        # Create test files
        (tmp_path / "images").mkdir()
        (tmp_path / "masks").mkdir()

        # Create image files
        (tmp_path / "images" / "a.jpg").touch()
        (tmp_path / "images" / "b.jpg").touch()

        # Create mask files
        (tmp_path / "masks" / "x.png").touch()
        (tmp_path / "masks" / "y.png").touch()

        pairs = match_image_mask_pairs(
            image_glob="images/*.jpg",
            mask_glob="masks/*.png",
            base_path=tmp_path,
            pairing_mode="index",
        )

        assert len(pairs) == 2
        # Should pair in sorted order: a.jpg -> x.png, b.jpg -> y.png
        assert pairs[0][0].name == "a.jpg"
        assert pairs[0][1].name == "x.png"
        assert pairs[1][0].name == "b.jpg"
        assert pairs[1][1].name == "y.png"

    def test_regex_matching(self, tmp_path: Path) -> None:
        """Test matching files by regex extracted IDs."""
        # Create test files
        (tmp_path / "images").mkdir()
        (tmp_path / "masks").mkdir()

        # Create image files with numeric IDs
        (tmp_path / "images" / "crack_001.jpg").touch()
        (tmp_path / "images" / "crack_002.jpg").touch()

        # Create mask files with same numeric IDs
        (tmp_path / "masks" / "mask_001.png").touch()
        (tmp_path / "masks" / "mask_002.png").touch()

        pairs = match_image_mask_pairs(
            image_glob="images/*.jpg",
            mask_glob="masks/*.png",
            base_path=tmp_path,
            pairing_mode="regex",
        )

        assert len(pairs) == 2
        # Verify matching by ID
        for img_path, mask_path in pairs:
            # Extract IDs and verify they match
            img_id = img_path.stem.split("_")[1]  # crack_001 -> 001
            mask_id = mask_path.stem.split("_")[1]  # mask_001 -> 001
            assert img_id == mask_id

    def test_no_matching_files(self, tmp_path: Path) -> None:
        """Test error when no matching files found."""
        with pytest.raises(ValueError, match="No images found"):
            match_image_mask_pairs(
                image_glob="*.jpg",
                mask_glob="*.png",
                base_path=tmp_path,
                pairing_mode="stem",
            )

    def test_invalid_pairing_mode(self, tmp_path: Path) -> None:
        """Test error for invalid pairing mode."""
        # Create dummy files first so we can test pairing mode validation
        (tmp_path / "test.jpg").touch()
        (tmp_path / "test.png").touch()

        with pytest.raises(ValueError, match="Invalid pairing mode"):
            match_image_mask_pairs(
                image_glob="*.jpg",
                mask_glob="*.png",
                base_path=tmp_path,
                pairing_mode="invalid",
            )
