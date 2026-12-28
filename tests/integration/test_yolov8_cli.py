import json
import sys
from pathlib import Path
from typing import List

import PIL.Image
import pytest
import yaml

from labelformat.cli import cli


@pytest.mark.parametrize(
    "extra_args, expected",
    [
        ([], "1 0.2 0.15 0.2 0.1\n"),
        (["--save-confidence"], "1 0.2 0.15 0.2 0.1 0.4\n"),
    ],
)
def test_cli__save_confidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: List[str],
    expected: str,
) -> None:
    input_file = tmp_path / "train.json"
    input_file.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 0, "file_name": "image.jpg", "width": 100, "height": 200}
                ],
                "categories": [{"id": 0, "name": "cat"}, {"id": 1, "name": "dog"}],
                "annotations": [
                    {
                        "image_id": 0,
                        "category_id": 1,
                        "bbox": [10, 20, 20, 20],
                        "score": 0.4,
                    }
                ],
            }
        )
    )

    _run_convert(
        monkeypatch=monkeypatch,
        task="object-detection",
        input_format="coco",
        input_file=input_file,
        output_file=tmp_path / "out/data.yaml",
        extra_args=extra_args,
    )

    assert (tmp_path / "out/labels/image.txt").read_text() == expected


@pytest.mark.parametrize(
    "extra_args, expected",
    [
        ([], "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.1\n"),
        (["--save-confidence"], "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.1 0.4\n"),
    ],
)
def test_cli__save_confidence_segmentation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: List[str],
    expected: str,
) -> None:
    input_dir = tmp_path / "in"
    (input_dir / "images").mkdir(parents=True)
    (input_dir / "labels").mkdir()
    PIL.Image.new("RGB", (100, 200)).save(input_dir / "images/image.jpg", "JPEG")
    (input_dir / "labels/image.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5 0.4\n")
    (input_dir / "data.yaml").write_text(
        yaml.safe_dump({"path": ".", "train": "images", "names": {0: "cat"}})
    )

    _run_convert(
        monkeypatch=monkeypatch,
        task="instance-segmentation",
        input_format="yolov8",
        input_file=input_dir / "data.yaml",
        output_file=tmp_path / "out/data.yaml",
        extra_args=extra_args,
    )

    assert (tmp_path / "out/labels/image.txt").read_text() == expected


def _run_convert(
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    input_format: str,
    input_file: Path,
    output_file: Path,
    extra_args: List[str],
) -> None:
    """Run `labelformat convert` with YOLOv8 output."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "labelformat",
            "convert",
            "--task",
            task,
            "--input-format",
            input_format,
            "--input-file",
            str(input_file),
            "--output-format",
            "yolov8",
            "--output-file",
            str(output_file),
            *extra_args,
        ],
    )
    cli.main()
