from __future__ import annotations

import re

import pytest

from labelformat.model.category import Category
from labelformat.model.instance_segmentation import SingleInstanceSegmentation
from labelformat.model.multipolygon import MultiPolygon


class TestSingleInstanceSegmentation:
    @pytest.mark.parametrize(
        "confidence",
        [
            None,
            0.0,
            1.0,
        ],
    )
    def test_confidence_valid(self, confidence: float | None) -> None:
        obj = SingleInstanceSegmentation(
            category=Category(id=0, name="cat"),
            segmentation=MultiPolygon(polygons=[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]),
            confidence=confidence,
        )
        assert obj.confidence == confidence

    @pytest.mark.parametrize(
        "confidence, expected_error",
        [
            (-0.1, "Confidence must be between 0 and 1, but got: -0.1"),
            (1.1, "Confidence must be between 0 and 1, but got: 1.1"),
        ],
    )
    def test_confidence_out_of_bounds(
        self, confidence: float, expected_error: str
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            SingleInstanceSegmentation(
                category=Category(id=0, name="cat"),
                segmentation=MultiPolygon(
                    polygons=[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]
                ),
                confidence=confidence,
            )

    def test_confidence_defaults_to_none(self) -> None:
        obj = SingleInstanceSegmentation(
            category=Category(id=0, name="cat"),
            segmentation=MultiPolygon(polygons=[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]),
        )
        assert obj.confidence is None

    @pytest.mark.parametrize("confidence", [True, False])
    def test_confidence_bool_raises(self, confidence: bool) -> None:
        with pytest.raises(TypeError, match="Confidence must be a float"):
            SingleInstanceSegmentation(
                category=Category(id=0, name="cat"),
                segmentation=MultiPolygon(
                    polygons=[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]
                ),
                confidence=confidence,
            )
