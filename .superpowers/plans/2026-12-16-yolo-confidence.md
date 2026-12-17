# Confidence in YOLO detection and segmentation labels: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The YOLO readers keep a confidence written after the box or polygon, fail with the file and line on a malformed line, and the YOLO writers can write the confidence with `save_confidence=True`.

**Architecture:** All format code is in `src/labelformat/formats/yolov8.py`. The other YOLO versions subclass these classes and get the change with no edits. The two readers share three private helpers: one reads the non-blank lines of a file with their line numbers, one parses the class ID and the numbers, and one checks a confidence. Each reader then decides by counting values. The writers get one flag on the shared base class.

**Tech Stack:** Python 3.8+, PyYAML, pytest, mypy strict. Run everything through `uv run`.

**Spec:** `.superpowers/specs/2026-12-16-yolo-confidence-design.md`

## Global Constraints

- Python 3.8+: `typing.List`/`Dict`/`Tuple`/`Optional` in `yolov8.py` (it has no `from __future__ import annotations`). No `match`.
- Never decide from a value whether it is a confidence or a coordinate. Count values only.
- Read each label file once. No state across files, no new reader flag.
- `save_confidence: bool = False`. The CLI option is `--save-confidence`. With the default, every written line is byte-for-byte as today.
- The confidence is written after the coordinates, formatted like the coordinates (`f"{float(value)}"`, the plain `str(float)` the writers use today; `float()` turns a `bool` or `int` into a number the reader accepts).
- Line errors name the file and the 1-based line number, counting blank lines, as an editor shows them. An unreadable file names only the file.
- Error type for label problems: `YOLOLabelError(ValueError)` in `src/labelformat/errors.py`.
- No changelog file. The PR title states the behavior change.
- Checks before each PR: `make format`, `make static-checks`, `make test`.

## Decisions the spec leaves open

- **Class-only segmentation line** (`0`, no coordinates): an error ("no point"). Today it gives an empty polygon. It is not well-formed ground truth, and an empty polygon can't be written back (`_multipolygon_to_polygon` raises on it).
- **Class ID**: parsed with `int()`. `0.0` or `1e0` is an error ("class ID is not an integer"). Ultralytics always writes an integer.
- **Unreadable label file** (`OSError`, `UnicodeDecodeError`): wrapped in `YOLOLabelError("<path>: cannot read label file: <error>")` and raised `from` the original, so every label problem has one error type.
- **Coordinates outside 0 to 1** keep loading as today. The spec does not limit them.

## Review Focus

1. **`nan`, `inf` or `-inf` as a coordinate or confidence.** Python's `float()` accepts them. Expected: an error, because the value isn't a finite number. Test: `test_read__non_finite_value_raises` (Task 2), parametrized over a coordinate and the confidence.
2. **Blank lines before the bad line.** Expected: the line number counts blank lines, so it matches the editor. Test: `test_object_detection__line_number_counts_blank_lines` (Task 2), file `"\n0 .5 .5 .2 .2\n\n0 .5 .5\n"`, where the error names line 4.
3. **Confidence written as `1` or `0` by another tool** (not `1.0`). Expected: read as 1.0 or 0.0. Test: a row in `test_object_detection__reads_line` (Task 2).
4. **An object without a confidence among objects with one, when `save_confidence=True`.** Expected: an error that names the image. A placeholder would be read back as a real confidence. Test: `test_save_confidence__missing_confidence_raises` (Task 4), for both writers.

## PR Plan

Three stacked PRs. Each one is based on the PR before it and retargets to `main` after that PR merges.

| PR | Branch | Base | Contents | LOC added (est.) | Title (states the behavior change) |
|----|--------|------|----------|------|-------|
| 0 | `michal-stu-392-yolo-confidence-design` | `main` | Spec and this plan, no code | 0 | Design: confidence in YOLO detection and segmentation labels |
| 1 | `michal-stu-392-yolo-read-confidence` | PR 0 | Tasks 1–3 | +100 | Read confidence from YOLO labels; YOLO detection reader fails on malformed lines instead of skipping them |
| 2 | `michal-stu-392-yolo-save-confidence` | PR 1 | Task 4 | +21 | Add save_confidence to YOLO writers |

The LOC counts cover `src/` only, docstrings and blank lines included:
- Task 1: the field and `__post_init__`, +7.
- Task 2: `YOLOLabelError` +4; the four helpers about +46 (`_parse_label_line` is the biggest, about 22); the detection reader body about +22, and its log-and-skip `try/except` blocks, about −45, go away; docstrings +4.
- Task 3: the segmentation reader body, about +18 / −14.
- Task 4: the constructor and CLI option +7; the check and the extra value in the two `save` methods, about +7 each.

PR 1 stands on its own: confidences are read, malformed lines fail loudly, and the writers are unchanged. PR 2 needs PR 1 only for its round-trip tests, which read back what it writes.

### Task 0: Open PR 0 (spec and plan)

- [ ] **Step 1: Commit the spec and plan on a design branch**

```bash
git switch -c michal-stu-392-yolo-confidence-design
git add .superpowers/specs/2026-12-16-yolo-confidence-design.md .superpowers/plans/2026-12-16-yolo-confidence.md
git commit -m "Add design and plan for confidence in YOLO labels"
```

- [ ] **Step 2: Push and open a draft PR against `main`**

The description links STU-392 (parent STU-269) and summarizes the spec's "Why" section.

- [ ] **Step 3: Create the PR 1 branch on top**

```bash
git switch -c michal-stu-392-yolo-read-confidence
```

---

## PR 1: Read confidence from YOLO labels

Branch: `michal-stu-392-yolo-read-confidence`, based on PR 0 (see PR Plan).

### Task 1: `confidence` on `SingleInstanceSegmentation`

**Files:**
- Modify: `src/labelformat/model/instance_segmentation.py` (`SingleInstanceSegmentation`)
- Test: `tests/unit/model/test_instance_segmentation.py` (new), `tests/unit/formats/test_coco.py`

**Interfaces:**
- Produces: `SingleInstanceSegmentation(category, segmentation, confidence: float | None = None)`. `__post_init__` raises `ValueError("Confidence must be between 0 and 1, but got: {confidence}")` when it is not `None` and not in `[0, 1]`, the same as `SingleObjectDetection`. It raises `TypeError("Confidence must be a float, but got: {confidence!r}")` for a `bool`.

- [ ] **Step 1: Write the failing tests**

Mirror `tests/unit/model/test_object_detection.py::TestSingleObjectDetection`:
- `test_confidence_valid`, parametrized over `None`, `0.0`, `1.0`: `obj.confidence == confidence`.
- `test_confidence_out_of_bounds`, parametrized over `(confidence, expected_error)`: `(-0.1, "Confidence must be between 0 and 1, but got: -0.1")` and `(1.1, "Confidence must be between 0 and 1, but got: 1.1")`; `pytest.raises(ValueError, match=re.escape(expected_error))`.
- `test_confidence_defaults_to_none`: built without `confidence`, `obj.confidence is None`.
- `test_confidence_bool_raises`, parametrized over `True`, `False`: `pytest.raises(TypeError, match="Confidence must be a float")`.
- In `tests/unit/formats/test_coco.py`: `test_coco_single_instance_segmentation__is_crowd_by_position_raises`: `COCOSingleInstanceSegmentation(category, segmentation, True)` raises `TypeError`.

Use `MultiPolygon(polygons=[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]])` as the segmentation.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/model/test_instance_segmentation.py -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'confidence'`.

- [ ] **Step 3: Add the field and `__post_init__`**

The field goes last, after `segmentation`. `COCOSingleInstanceSegmentation` in `coco.py` subclasses it and adds `is_crowd: bool = False`. Its positional order becomes `(category, segmentation, confidence, is_crowd)`, so a caller that passes `is_crowd` by position now sets the confidence. Every call in this repo uses keywords (`coco.py`, `tests/integration/instance_segmentation/test_inverse.py`). The `bool` check in `__post_init__` turns the positional call into a `TypeError` instead of a silent `confidence=True`. The COCO reader keeps passing no confidence: COCO `score` for segmentation is a non-goal.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `uv run pytest tests/unit/model/test_instance_segmentation.py tests/unit/formats/test_coco.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/labelformat/model/instance_segmentation.py tests/unit/model/test_instance_segmentation.py tests/unit/formats/test_coco.py
git commit -m "Add confidence to SingleInstanceSegmentation"
```

### Task 2: Shared line parsing and the detection reader

**Files:**
- Modify: `src/labelformat/errors.py` (add `YOLOLabelError`)
- Modify: `src/labelformat/formats/yolov8.py`: add the helpers below, rewrite the per-file body of `YOLOv8ObjectDetectionInput.get_labels`
- Modify: `docs/formats/object-detection/yolov8.md`: the object line format (optional 6th value, the confidence) and the "Error Handling in Labelformat" section (malformed lines and unreadable files now fail the import, naming file and line; missing label files are unchanged)
- Test: `tests/unit/formats/test_yolov8.py`, new class `TestYOLOv8ObjectDetectionInputLines`

**Interfaces:**
- Produces: `class YOLOLabelError(ValueError)` in `labelformat.errors`, with no extra fields.
- Produces (private, in `yolov8.py`):
  - `_read_label_lines(label_path: Path) -> List[Tuple[int, List[str]]]`: `(line_number, line.split())` for each non-blank line, numbered from 1 over all lines. Wraps `OSError` and `UnicodeDecodeError` as in "Decisions".
  - `_parse_label_line(label_path: Path, line_number: int, values: List[str], category_id_to_category: Dict[int, Category]) -> Tuple[Category, List[float]]`: the category and every value after the class as a finite float. Raises `YOLOLabelError` for a class ID that isn't an integer, an unknown class ID, or a value that isn't a finite number.
  - `_check_confidence(label_path: Path, line_number: int, confidence: float) -> float`: returns it, or raises `YOLOLabelError` when it is outside `[0, 1]`.
  - `_label_error(label_path: Path, line_number: int, reason: str) -> YOLOLabelError`: the message is `f"{label_path}, line {line_number}: {reason}"`.

- [ ] **Step 1: Write the failing tests**

Reuse `_make_dataset_with_background_image(tmp_path, label_line=...)` (the image is 10×20, the label file is `labels/labeled.txt`). Add a helper `_read_detections(config_file) -> List[SingleObjectDetection]` that returns the objects of `labeled.jpg`.

`test_object_detection__reads_line`, parametrized:

| Line | Expected `(box CXCYWH in pixels, confidence)` |
|---|---|
| `0 0.5 0.5 0.2 0.1` | `([5.0, 10.0, 2.0, 2.0], None)` |
| `0 0.5 0.5 0.2 0.1 0.75` | `([5.0, 10.0, 2.0, 2.0], 0.75)` |
| `0 0.5 0.5 0.2 0.1 0` | `(..., 0.0)` |
| `0 0.5 0.5 0.2 0.1 1` | `(..., 1.0)` |

Compare boxes with `pytest.approx`.

`test_object_detection__malformed_line_raises`, parametrized over `(line, reason_fragment)`:

| Line | Message contains |
|---|---|
| `0 0.5 0.5 0.2` | `expected 5 or 6 values, got 4` |
| `0 0.5 0.5 0.2 0.1 0.9 3` | `expected 5 or 6 values, got 7` |
| `0 0.5 abc 0.2 0.1` | `'abc' is not a finite number` |
| `7 0.5 0.5 0.2 0.1` | `unknown class ID 7` |
| `x 0.5 0.5 0.2 0.1` | `class ID 'x' is not an integer` |
| `0 0.5 0.5 0.2 0.1 1.5` | `confidence 1.5 is outside 0 to 1` |

Each asserts `pytest.raises(YOLOLabelError)` and that `str(error)` contains `f"{labels_dir / 'labeled.txt'}, line 1: "` and the fragment.

Also:
- `test_read__non_finite_value_raises`, parametrized over `0 nan 0.5 0.2 0.1`, `0 0.5 0.5 0.2 0.1 inf`, `0 0.5 0.5 -inf 0.1`: raises, with `is not a finite number`. (Review Focus 1)
- `test_object_detection__line_number_counts_blank_lines`: `"\n0 .5 .5 .2 .2\n\n0 .5 .5\n"`; the message contains `line 4:`. (Review Focus 2)
- `test_object_detection__mixed_lines`: `"0 .5 .5 .2 .1\n0 .5 .5 .2 .1 0.75\n"`; the confidences are `[None, 0.75]`, in order. A parser that decides once per file fails it.
- `test_object_detection__unreadable_label_file_raises`: write `b"\xff\xfe\x00"` as the label file; raises `YOLOLabelError` with the path and `cannot read label file`.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/formats/test_yolov8.py -k "object_detection or read__" -v`
Expected: FAIL. The 6-value rows load no object today, and the malformed rows are logged and skipped instead of raising.

- [ ] **Step 3: Implement the helpers and the detection reader**

The detection reader: `_read_label_lines`, then per line check `len(values)` is 5 or 6 (else `_label_error(..., f"expected 5 or 6 values, got {n}")`), then `_parse_label_line`, then `_check_confidence` on the 5th number if there is one. Build the box as today. The missing-label-file branch is unchanged. Remove the `try/except` blocks that log and skip.

Error reasons, exactly as the tests expect: `expected 5 or 6 values, got {n}`, `'{value}' is not a finite number`, `unknown class ID {id}`, `class ID '{value}' is not an integer`, `confidence {value} is outside 0 to 1`, `cannot read label file: {error}` (no line number: message `f"{label_path}: cannot read label file: {e}"`).

Update the class docstring and the `get_labels` docstring: the optional confidence, and that a malformed line raises `YOLOLabelError`.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `uv run pytest tests/unit/formats/test_yolov8.py tests/integration/object_detection -v`
Expected: PASS. The existing integration tests check that ground truth reads as before.

- [ ] **Step 5: Commit**

```bash
git add src/labelformat/errors.py src/labelformat/formats/yolov8.py docs/formats/object-detection/yolov8.md tests/unit/formats/test_yolov8.py
git commit -m "YOLO detection reader: keep confidence, fail on malformed lines"
```

### Task 3: Segmentation reader

**Files:**
- Modify: `src/labelformat/formats/yolov8.py`: the per-file body of `YOLOv8InstanceSegmentationInput.get_labels`
- Test: `tests/unit/formats/test_yolov8.py`, new class `TestYOLOv8InstanceSegmentationInputLines`

**Interfaces:**
- Consumes: `_read_label_lines`, `_parse_label_line`, `_check_confidence`, `_label_error` and `YOLOLabelError` from Task 2; `SingleInstanceSegmentation(..., confidence=...)` from Task 1.

- [ ] **Step 1: Write the failing tests**

Same dataset helper (10×20 image). `test_instance_segmentation__reads_line`, parametrized over `(line, expected polygon in pixels, confidence)`:

| Line | Polygon | Confidence |
|---|---|---|
| `0 0.1 0.1 0.5 0.1 0.5 0.5` | `[(1, 2), (5, 2), (5, 10)]` | `None` |
| `0 0.1 0.1 0.5 0.1 0.5 0.5 0.9` | same | `0.9` (the #104 line; Known limits: missing last coordinate) |

Compare polygons with `pytest.approx` on the flattened points.

`test_instance_segmentation__malformed_line_raises`, parametrized; each message contains `f"{label_path}, line 1: "` and:

| Line | Message contains |
|---|---|
| `0 0.9` | `fewer than 3 points after the confidence` |
| `0 0.1 0.1 0.5 0.1 0.5` | `fewer than 3 points after the confidence` |
| `0` | `no point` (see "Decisions": class-only line) |
| `0 0.1 abc 0.5 0.1 0.5 0.5` | `'abc' is not a finite number` |
| `7 0.1 0.1 0.5 0.1 0.5 0.5` | `unknown class ID 7` |
| `0 0.1 0.1 0.5 0.1 0.5 0.5 2` | `confidence 2.0 is outside 0 to 1` |
| `0 0.1 0.1 0.5 0.1 0.5 0.5 nan` | `is not a finite number` |

Also `test_instance_segmentation__unreadable_label_file_raises`: write `b"\xff\xfe\x00"` as the label file; raises `YOLOLabelError` with the path and `cannot read label file`. This makes sure the segmentation reader uses `_read_label_lines`.

Also `test_instance_segmentation__mixed_lines`: file `"0 .1 .1 .5 .1 .5 .5\n0 .1 .1 .5 .1 .5 .5 0.9\n"`; the confidences are `[None, 0.9]`, in order.

Keep `test_yolov8_instance_segmentation_input__blank_lines` passing unchanged.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/formats/test_yolov8.py -k instance_segmentation -v`
Expected: FAIL. Today the confidence is read as a half point and dropped, and the malformed lines either crash with a bare `ValueError`/`KeyError` or load.

- [ ] **Step 3: Rewrite the segmentation reader**

Per line: `_parse_label_line`; if the count of numbers is odd, pop the last as the confidence and `_check_confidence` it. When a confidence was popped and fewer than 6 numbers remain (3 points), raise `_label_error(..., "fewer than 3 points after the confidence")`. When no confidence was popped and no numbers remain, raise `_label_error(..., "no point")`. Lines without a confidence keep loading with 1 or 2 points, as today. Then build the polygon as today and pass `confidence`.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `uv run pytest tests/unit/formats/test_yolov8.py tests/integration/instance_segmentation -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/labelformat/formats/yolov8.py tests/unit/formats/test_yolov8.py
git commit -m "YOLO segmentation reader: read an odd last value as confidence"
```

- [ ] **Step 6: Run all checks and open PR 1**

Run: `make format && make static-checks && make test`
Expected: all pass.

Push and open a draft PR against PR 0's branch with PR 1's title from the PR Plan. The description says: YOLO readers now keep a confidence after the box or polygon; malformed YOLO detection lines and unreadable label files now fail the import instead of being skipped, naming the file and line; in the YOLO segmentation reader, a class-only line (an empty polygon today) and a line with fewer than 3 points after its confidence now fail too; it closes #104 and #112 with the reason from the spec's "Upstream issues"; writing the confidence comes in PR 2.

- [ ] **Step 7: Create the PR 2 branch on top**

```bash
git switch -c michal-stu-392-yolo-save-confidence
```

---

## PR 2: `save_confidence` in the YOLO writers

Branch: `michal-stu-392-yolo-save-confidence`, based on PR 1 (see PR Plan).

### Task 4: `save_confidence` in the writers and the CLI

**Files:**
- Modify: `src/labelformat/formats/yolov8.py`: `_YOLOv8BaseOutput.__init__` and `add_cli_arguments`, both `save` methods
- Modify: `docs/formats/object-detection/yolov8.md`: the conversion example section, one paragraph on `--save-confidence` (off by default; Ultralytics can't train on files written with it)
- Test: `tests/unit/formats/test_yolov8.py`, new class `TestYOLOv8OutputSaveConfidence`; `tests/integration/object_detection/test_inverse.py`

**Interfaces:**
- Consumes: the readers from Tasks 2–3; `SingleInstanceSegmentation.confidence` from Task 1.
- Produces: `_YOLOv8BaseOutput.__init__(self, output_file: Path, output_split: str, save_confidence: bool = False)`. CLI: `parser.add_argument("--save-confidence", action="store_true", help=...)`. `cli.py` passes `vars(args)` to the constructor, so the name must be `save_confidence`.

- [ ] **Step 1: Write the failing tests**

Datasets are written to `tmp_path / "data.yaml"`; the writer puts labels in `tmp_path / "labels"` and the reader looks for images in `tmp_path / "images"`, so save a 100×200 `images/image.jpg` with PIL first. For segmentation, add a test-local `_ListInstanceSegmentationInput(categories, images, labels)` subclass of `InstanceSegmentationInput`.

- `test_object_detection__round_trip_keeps_confidence`: one image, three boxes with confidences `0.0`, `1.0`, `0.4`; write with `save_confidence=True`, read back with `YOLOv8ObjectDetectionInput`; the confidences are `[0.0, 1.0, 0.4]`.
- `test_instance_segmentation__round_trip_keeps_confidence`: same with three triangles. Also compare categories and polygons: each read-back polygon is its triangle with the first point repeated at the end (`_multipolygon_to_polygon` closes it), with `pytest.approx`. The detection round trip compares categories and boxes the same way.
- `test_object_detection__save_confidence_writes_last_value`: the written line for a box with confidence `0.4` ends in `" 0.4\n"` and has 6 values.
- `test_save_confidence__missing_confidence_raises`, parametrized over both writers: one object with a confidence, one with `None`; `pytest.raises(ValueError, match="image.jpg")`. (Review Focus 4)
- `test_save_confidence__error_keeps_existing_label_file`, parametrized over both writers: write `labels/image.txt` with `"old\n"` first; the first object has a confidence, the second has `None`; after the `ValueError`, the file still reads `"old\n"`.
- `test_instance_segmentation__save_confidence_one_point_polygon_raises`: a one-point polygon with confidence `0.5`; raises `ValueError` naming the image and `fewer than 3 points`. With the default flag it is written as today.
- `test_object_detection__save_confidence_bool_written_as_number`: a box with `confidence=True`; the line ends in `" 1.0\n"`.
- `test_default__writes_label_file_as_today`, parametrized over both writers: objects with confidences, default flag; `label_path.read_text()` equals an exact expected string. Detection, a 100×200 image and the box `xmin=10, ymin=20, xmax=30, ymax=40` of category 1: `"1 0.2 0.15 0.2 0.1\n"`. Segmentation, the triangle `[(10, 20), (50, 20), (50, 100)]` of category 1: `"1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.1\n"` (`_multipolygon_to_polygon` repeats the first point to close the polygon). Both strings are the exact output of the writers on `main` (checked), so the test pins today's output byte for byte.
- `test_cli__save_confidence_option`: build an `ArgumentParser`, call `YOLOv8ObjectDetectionOutput.add_cli_arguments`, parse `["--output-file", "x.yaml", "--save-confidence"]`; `vars(args)["save_confidence"] is True`, and it is `False` without the option.

In `tests/integration/object_detection/test_inverse.py`, add `test_yolov8_inverse__with_confidence`: like `test_yolov8_inverse` with `get_input(with_confidence=True)` and `save_confidence=True`; the labels read back equal the input.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/formats/test_yolov8.py tests/integration/object_detection/test_inverse.py -k "save_confidence or round_trip or default__ or cli__ or with_confidence" -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'save_confidence'`.

- [ ] **Step 3: Implement the flag**

In both `save` methods, when `self._save_confidence` is set, check every object of the image before opening its label file, so a confidence error leaves an existing label file as it was. The existing MultiPolygon and empty-polygon errors still run after the file is opened, as today. Label files written before an error stay. Don't check the whole dataset first: that would read `get_labels()` twice.
- `obj.confidence is None`: raise `ValueError(f"Object of category '{obj.category.name}' in image '{label.image.filename}' has no confidence, but save_confidence is set.")`.
- Segmentation only: the polygon from `_multipolygon_to_polygon` has fewer than 3 points (a one-point polygon, closed to two): raise `ValueError(f"Object of category '{obj.category.name}' in image '{label.image.filename}' has fewer than 3 points, which can't be read back with a confidence.")`.

Then write each line with `f" {float(obj.confidence)}"` appended before the newline. Building the lines first and writing them in one go is fine. With the flag off, the line is unchanged and nothing new is checked.

- [ ] **Step 4: Run all checks**

Run: `make format && make static-checks && make test`
Expected: all pass.

- [ ] **Step 5: Commit and open PR 2**

```bash
git add src/labelformat/formats/yolov8.py docs/formats/object-detection/yolov8.md tests/unit/formats/test_yolov8.py tests/integration/object_detection/test_inverse.py
git commit -m "YOLO writers: add save_confidence and --save-confidence"
```

Push and open a draft PR against PR 1's branch with PR 2's title from the PR Plan. The description says: the default export is unchanged and Ultralytics can still train on it; with `--save-confidence` an export keeps the confidence on a round trip; the LightlyStudio follow-up comes after the release.
