# Confidence in YOLO detection and segmentation labels: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The YOLO readers keep a confidence written after the box or polygon and fail with the file and line on a bad line, unless the caller sets `on_label_error` to skip the image. The YOLO writers can write the confidence with `save_confidence=True`.

**Architecture:** All format code is in `src/labelformat/formats/yolov8.py`. The other YOLO versions subclass these classes and get the change with no edits. The two readers share private helpers: one reads the non-blank lines of a file with their line numbers, one parses the class ID and the numbers, and one checks a confidence. Each reader then decides by counting values. Each reader reads one file into a list of objects before it yields the image, so a label error can skip the whole image. The writers get one flag on the shared base class.

**Tech Stack:** Python 3.8+, PyYAML, pytest, mypy strict. Run everything through `uv run`.

**Spec:** `.superpowers/specs/2026-12-16-yolo-confidence-design.md`

## Global Constraints

- Python 3.8+: `typing.List`/`Dict`/`Tuple`/`Optional`/`Callable` in `yolov8.py` and `utils.py` (no `from __future__ import annotations` there). No `match`.
- Never decide from a value whether it is a confidence or a coordinate. Count values only.
- Read each label file once. No state across files, no new reader flag or CLI option for reading.
- Polygons with 0, 1 or 2 points load as today, with or without a confidence. A class-only line `c` gives an empty polygon, as today.
- `on_label_error: Optional[OnLabelErrorHook] = None`, with `OnLabelErrorHook = Callable[[Path, Exception], None]`. It is an attribute set after construction, like `on_error`. It is not a constructor argument or a CLI option.
- `save_confidence: bool = False`. The CLI option is `--save-confidence`. With the default, every written line is byte for byte as today, also for objects that have a confidence.
- The confidence is written after the coordinates, formatted like the coordinates: `f"{float(obj.confidence)}"`, the plain `str(float)` the writers use today.
- No message is logged once per image, object or line. Each reader and writer counts and logs one summary warning at the end, only if its count is above 0.
- Line errors name the file and the 1-based line number, counting blank lines, as an editor shows them. An unreadable label file names only the file.
- Error type for label problems: `YOLOLabelError(ValueError)` in `src/labelformat/errors.py`.
- No changelog file. The PR title states the behavior change.
- Checks before each PR: `make format`, `make static-checks`, `make test`.

## Decisions the spec leaves open

- **Error messages.** A line error is `f"{label_path}, line {line_number}: {reason}"`. An unreadable file is `f"{label_path}: cannot read label file: {error}"`. The reasons are listed in Task 2.
- **Unreadable label file** (`OSError`, `UnicodeDecodeError`): wrapped in `YOLOLabelError` and raised `from` the original, so every label problem has one error type. The hook gets the `YOLOLabelError`.
- **Where the hook type lives:** `OnLabelErrorHook` goes in `src/labelformat/utils.py`, next to `OnImageErrorHook`. The attribute is typed `Optional[utils.OnLabelErrorHook]`, like `on_error`.
- **What the hook catches:** only `YOLOLabelError`, raised while reading one label file. The `try` wraps the reading of the file, not the `yield`.
- **Coordinates outside 0 to 1** keep loading as today. The spec does not limit them.
- **Empty polygon in the writer:** the new error covers a `MultiPolygon` with no polygons (today a `ValueError` without the image) and a `MultiPolygon` where any polygon has no points (today a bare `IndexError`). It is a plain `ValueError`. As today, label files written before the error stay, and the failing image's file may be partly written.
- **Missing-confidence warning:** counted over the whole export and logged once, after the last label file, only when `save_confidence` is set and the count is above 0.
- **Reader summaries:** logged after the loop over images in `get_labels()`. A caller that stops reading early gets no summary, as the spec says. No test for that. The "first 5 paths" of the missing-file summary are label file paths, like today's per-image message.
- **CLI test:** covers both tasks. Detection reads a COCO detection JSON with `score`. Segmentation converts YOLOv8 to YOLOv8, since after Task 3 the YOLOv8 segmentation reader is the one CLI segmentation reader that gives a confidence (COCO `score` for segmentation is a non-goal).
- **Unreadable label file tests** cover both causes: bad UTF-8 (`UnicodeDecodeError`) and a directory where the label file should be (`IsADirectoryError`, an `OSError`). `exists()` is true for the directory, so it reaches the reader.
- **Positional `COCOSingleInstanceSegmentation`** (released in v0.1.19 and exported) breaks: a third positional argument now sets `confidence`, and the `bool` check makes it raise a `TypeError`. Python 3.8 dataclasses can't make the field keyword-only. The PR 1 description states this break.

## Review Focus

1. **`nan`, `inf` or `-inf` as a coordinate or confidence.** Python's `float()` accepts them. Expected: an error, because the value isn't a finite number. Test: `test_read__non_finite_value_raises` (Task 2), over both readers.
2. **Blank lines before the bad line.** Expected: the line number counts blank lines, so it matches the editor. Test: `test_read__line_number_counts_blank_lines` (Task 3), over both readers.
3. **A bad line after good lines, with a hook.** Expected: the whole image is skipped. It is not yielded with the good objects or with no objects. Test: `test_on_label_error__skips_image` (Task 4), where the bad line is line 2.
4. **An object without a confidence among objects with one, when `save_confidence=True`.** Expected: written without a confidence, read back as `None`, and one warning with the count. Test: `test_save_confidence__missing_confidence_written_without_one` (Task 5), for both writers.
5. **Many images without a label file.** Expected: one warning with the count and only the first 5 paths, not one line per image. Test: `test_summary__missing_label_files` (Task 4), with 7 such images.
6. **A multipolygon where only one polygon is empty.** Expected: the new clear error, not an `IndexError`. Test: a row in `test_write__empty_polygon_raises` (Task 5).

## PR Plan

Three stacked PRs. Each one is based on the PR before it and retargets to `main` after that PR merges.

| PR | Branch | Base | Contents | LOC added (est.) | Title (states the behavior change) |
|----|--------|------|----------|------|-------|
| 0 | `michal-stu-392-yolo-confidence-design` | `main` | Spec and this plan, no code | 0 | Design: confidence in YOLO detection and segmentation labels |
| 1 | `michal-stu-392-yolo-read-confidence` | PR 0 | Tasks 1–4 | +140 | Read confidence from YOLO labels; YOLO detection reader fails on malformed lines instead of skipping them |
| 2 | `michal-stu-392-yolo-save-confidence` | PR 1 | Task 5 | +32 | Add save_confidence to YOLO writers; clear error for empty polygons |

The LOC counts cover `src/` only, docstrings and blank lines included:
- Task 1: the field and `__post_init__`, +9.
- Task 2: `YOLOLabelError` +4; the four helpers about +44 (`_parse_label_line` is the biggest, about 20); the detection reader body about +20, and its log-and-skip `try/except` blocks, about −45, go away; docstrings +4.
- Task 3: the segmentation reader body, about +16 / −14.
- Task 4: `OnLabelErrorHook` +4; the attribute +3; the `try/except` in both readers, about +7 each; the shared `_log_read_summary` helper about +12, and its calls and counters about +4 per reader, minus the two per-image warnings (−8); docstrings +4. About +40.
- Task 5: the constructor and CLI option +8; the confidence and the count in both `save` methods, about +5 each; the empty-polygon check +6; the warning +6.

PR 1 stands on its own: confidences are read, bad lines fail loudly or go to the hook, and the writers are unchanged. PR 2 needs PR 1 only for its round-trip tests, which read back what it writes.

### Task 0: Open PR 0 (spec and plan)

- [ ] **Step 1: Commit the spec and plan on the design branch**

```bash
git switch michal-stu-392-yolo-confidence-design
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
- Produces: `SingleInstanceSegmentation(category, segmentation, confidence: float | None = None)`. `__post_init__` raises `TypeError("Confidence must be a float, but got: {confidence!r}")` for a `bool`, and `ValueError("Confidence must be between 0 and 1, but got: {confidence}")` when it is not `None` and not in `[0, 1]`, the same message as `SingleObjectDetection`.

- [ ] **Step 1: Write the failing tests**

Mirror `tests/unit/model/test_object_detection.py::TestSingleObjectDetection`:
- `test_confidence_valid`, parametrized over `None`, `0.0`, `1.0`: `obj.confidence == confidence`.
- `test_confidence_out_of_bounds`, parametrized over `(-0.1, "Confidence must be between 0 and 1, but got: -0.1")` and `(1.1, "Confidence must be between 0 and 1, but got: 1.1")`; `pytest.raises(ValueError, match=re.escape(expected_error))`.
- `test_confidence_defaults_to_none`: built without `confidence`, `obj.confidence is None`.
- `test_confidence_bool_raises`, parametrized over `True`, `False`: `pytest.raises(TypeError, match="Confidence must be a float")`.
- In `tests/unit/formats/test_coco.py`: `test_coco_single_instance_segmentation__is_crowd_by_position_raises`: `COCOSingleInstanceSegmentation(category, segmentation, True)` raises `TypeError`.

Use `MultiPolygon(polygons=[[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]])` as the segmentation.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/model/test_instance_segmentation.py tests/unit/formats/test_coco.py -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'confidence'`.

- [ ] **Step 3: Add the field and `__post_init__`**

The field goes last, after `segmentation`. `COCOSingleInstanceSegmentation` in `coco.py` subclasses it and adds `is_crowd: bool = False`. Its positional order becomes `(category, segmentation, confidence, is_crowd)`, so a caller that passes `is_crowd` by position now sets the confidence. Every call in this repo uses keywords (`coco.py`, `tests/integration/instance_segmentation/test_inverse.py`). The `bool` check turns the positional call into a `TypeError` instead of a silent `confidence=True`. The COCO reader keeps passing no confidence: COCO `score` for segmentation is a non-goal.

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
- Modify: `src/labelformat/formats/yolov8.py`: add the helpers below; move the per-file body of `YOLOv8ObjectDetectionInput.get_labels` into `_read_detections`
- Modify: `docs/formats/object-detection/yolov8.md`: the object line format (optional confidence after the box) and the "Error Handling in Labelformat" section (bad lines and unreadable files now fail the import, naming file and line; missing label files are unchanged)
- Test: `tests/unit/formats/test_yolov8.py`, new class `TestYOLOv8ObjectDetectionInputLines`

**Interfaces:**
- Produces: `class YOLOLabelError(ValueError)` in `labelformat.errors`, with no extra fields.
- Produces (private, in `yolov8.py`):
  - `_read_label_lines(label_path: Path) -> List[Tuple[int, List[str]]]`: `(line_number, line.split())` for each non-blank line, numbered from 1 over all lines. Opens the file with `encoding="utf-8"`, so bad UTF-8 fails the same way on every platform. Reads the whole file inside the `try`. Wraps `OSError` and `UnicodeDecodeError` as in "Decisions".
  - `_parse_label_line(label_path: Path, line_number: int, values: List[str], category_id_to_category: Dict[int, Category]) -> Tuple[Category, List[float]]`: the category and every value after the class as a finite float. The class is parsed with `int()`, as today.
  - `_check_confidence(label_path: Path, line_number: int, confidence: float) -> float`: returns it, or raises when it is outside `[0, 1]`.
  - `_label_error(label_path: Path, line_number: int, reason: str) -> YOLOLabelError`.
  - `YOLOv8ObjectDetectionInput._read_detections(self, label_path: Path, image: Image, category_id_to_category: Dict[int, Category]) -> List[SingleObjectDetection]`.

- [ ] **Step 1: Write the failing tests**

Reuse `_make_dataset_with_background_image(tmp_path, label_line=...)` (the image is 10×20, the label file is `labels/labeled.txt`). Add a helper `_read_objects(input_cls, config_file)` that returns the objects of `labeled.jpg`.

`test_object_detection__reads_line`, parametrized:

| Line | Expected `(box CXCYWH in pixels, confidence)` |
|---|---|
| `0 0.5 0.5 0.2 0.1` | `([5.0, 10.0, 2.0, 2.0], None)` |
| `0 0.5 0.5 0.2 0.1 0.75` | `([5.0, 10.0, 2.0, 2.0], 0.75)` |
| `0 0.5 0.5 0.2 0.1 0` | `(..., 0.0)` |
| `0 0.5 0.5 0.2 0.1 1` | `(..., 1.0)` |
| `0 0.5 0.5 0.2 0.1 1.2e-05` | `(..., 1.2e-05)` |
| `0 1.005 0.5 0.2 0.1` | `([10.05, 10.0, 2.0, 2.0], None)` (a coordinate outside 0 to 1 loads as today) |
| `0 1.005 0.5 0.2 0.1 0.75` | `([10.05, 10.0, 2.0, 2.0], 0.75)` |

Compare boxes with `pytest.approx`.

`test_object_detection__malformed_line_raises`, parametrized over `(line, reason_fragment)`:

| Line | Message contains |
|---|---|
| `0` | `expected 4 or 5 values after the class ID, got 0` |
| `0 0.5 0.5 0.2` | `expected 4 or 5 values after the class ID, got 3` |
| `0 0.5 0.5 0.2 0.1 0.9 3` | `expected 4 or 5 values after the class ID, got 6` |
| `0 0.5 abc 0.2 0.1` | `'abc' is not a finite number` |
| `7 0.5 0.5 0.2 0.1` | `unknown class ID 7` |
| `x 0.5 0.5 0.2 0.1` | `class ID 'x' is not an integer` |
| `0.0 0.5 0.5 0.2 0.1` | `class ID '0.0' is not an integer` |
| `0 0.5 0.5 0.2 0.1 1.5` | `confidence 1.5 is outside 0 to 1` |
| `0 0.5 0.5 0.2 0.1 -0.1` | `confidence -0.1 is outside 0 to 1` |

Each asserts `pytest.raises(YOLOLabelError)` and that `str(error)` contains `f"{labels_dir / 'labeled.txt'}, line 1: "` and the fragment.

Also:
- `test_read__non_finite_value_raises`, parametrized over `(input_cls, line)`: detection `0 nan 0.5 0.2 0.1`, `0 0.5 0.5 0.2 0.1 inf`, `0 0.5 0.5 -inf 0.1`. Raises, with `is not a finite number`. (Review Focus 1; Task 3 adds the segmentation rows.)
- `test_object_detection__mixed_lines`: `"0 .5 .5 .2 .1\n0 .5 .5 .2 .1 0.75\n"`; the confidences are `[None, 0.75]`, in order. A parser that decides once per file fails it.
- `test_object_detection__unreadable_label_file_raises`, parametrized over two label files: `b"\xff\xfe\x00"` written as the file, and a directory created at the label path. Raises `YOLOLabelError`; the message is `f"{label_path}: cannot read label file: ..."`, with no `line`.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/formats/test_yolov8.py -k "object_detection or read__" -v`
Expected: FAIL. The confidence rows load no object today, and the bad rows are logged and skipped instead of raising.

- [ ] **Step 3: Implement the helpers and the detection reader**

`_read_detections`: `_read_label_lines`, then per line check that the count after the class is 4 or 5 (else the count error), then `_parse_label_line`, then `_check_confidence` on the 5th number if there is one. Build the box as today. `get_labels` calls it per image; the missing-label-file branch is unchanged. Remove the `try/except` blocks that log and skip.

Error reasons, exactly as the tests expect: `expected 4 or 5 values after the class ID, got {n}`, `'{value}' is not a finite number`, `unknown class ID {id}`, `class ID '{value}' is not an integer`, `confidence {value} is outside 0 to 1`. The unreadable file message: `f"{label_path}: cannot read label file: {error}"`.

Update the class docstring and the `get_labels` docstring: the optional confidence, and that a bad line raises `YOLOLabelError`.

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
- Modify: `src/labelformat/formats/yolov8.py`: move the per-file body of `YOLOv8InstanceSegmentationInput.get_labels` into `_read_segmentations`
- Test: `tests/unit/formats/test_yolov8.py`, new class `TestYOLOv8InstanceSegmentationInputLines`

**Interfaces:**
- Consumes: `_read_label_lines`, `_parse_label_line`, `_check_confidence`, `_label_error` and `YOLOLabelError` from Task 2; `SingleInstanceSegmentation(..., confidence=...)` from Task 1.
- Produces: `YOLOv8InstanceSegmentationInput._read_segmentations(self, label_path: Path, image: Image, category_id_to_category: Dict[int, Category]) -> List[SingleInstanceSegmentation]`.

- [ ] **Step 1: Write the failing tests**

Same dataset helper (10×20 image). `test_instance_segmentation__reads_line`, parametrized over `(line, expected polygon in pixels, confidence)`. One row per segmentation row of the spec's reader table:

| Line | Polygon | Confidence |
|---|---|---|
| `0 0.1 0.1 0.5 0.1 0.5 0.5` | `[(1, 2), (5, 2), (5, 10)]` | `None` |
| `0 0.1 0.1 0.5 0.1 0.5 0.5 0.9` | same | `0.9` (the #104 line) |
| `0` | `[]` | `None` |
| `0 0.1 0.1` | `[(1, 2)]` | `None` |
| `0 0.1 0.1 0.5 0.1` | `[(1, 2), (5, 2)]` | `None` |
| `0 0.9` | `[]` | `0.9` |
| `0 0.1 0.1 0.9` | `[(1, 2)]` | `0.9` |
| `0 0.1 0.1 0.5 0.1 0.9` | `[(1, 2), (5, 2)]` | `0.9` |
| `0 1.005 0.1 0.5 0.1 0.5 0.5` | `[(10.05, 2), (5, 2), (5, 10)]` | `None` (a coordinate outside 0 to 1 loads as today) |
| `0 1.005 0.1 0.5 0.1 0.5 0.5 0.9` | same | `0.9` |

The segmentation is always `MultiPolygon(polygons=[polygon])`. Compare polygons with `pytest.approx` on the flattened points.

`test_instance_segmentation__malformed_line_raises`, parametrized; each message contains `f"{label_path}, line 1: "` and:

| Line | Message contains |
|---|---|
| `0 0.1 abc 0.5 0.1 0.5 0.5` | `'abc' is not a finite number` |
| `7 0.1 0.1 0.5 0.1 0.5 0.5` | `unknown class ID 7` |
| `0.0 0.1 0.1 0.5 0.1 0.5 0.5` | `class ID '0.0' is not an integer` |
| `0 0.1 0.1 0.5 0.1 0.5 0.5 2` | `confidence 2.0 is outside 0 to 1` |

Add segmentation rows to `test_read__non_finite_value_raises`: `0 0.1 0.1 0.5 0.1 0.5 0.5 nan` and `0 inf 0.1 0.5 0.1 0.5 0.5`.

Also:
- `test_instance_segmentation__unreadable_label_file_raises`, parametrized over `b"\xff\xfe\x00"` and a directory at the label path, as in Task 2; raises `YOLOLabelError` with the path and `cannot read label file`. This makes sure the segmentation reader uses `_read_label_lines`.
- `test_instance_segmentation__mixed_lines`: `"0 .1 .1 .5 .1 .5 .5\n0 .1 .1 .5 .1 .5 .5 0.9\n"`; the confidences are `[None, 0.9]`, in order.
- `test_read__line_number_counts_blank_lines`, parametrized over both readers: detection file `"\n0 .5 .5 .2 .2\n\n0 .5 .5\n"`, segmentation file `"\n0 .1 .1 .5 .1 .5 .5\n\n7 .1 .1 .5 .1 .5 .5\n"`; the message contains `line 4:`. (Review Focus 2)

Keep `test_yolov8_instance_segmentation_input__blank_lines` passing unchanged.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/formats/test_yolov8.py -k "instance_segmentation or read__" -v`
Expected: FAIL. Today the confidence is read as half a point and dropped, and bad lines crash with a bare `ValueError`/`KeyError` or load.

- [ ] **Step 3: Rewrite the segmentation reader**

Per line: `_parse_label_line`. If the count of numbers is odd, pop the last as the confidence and `_check_confidence` it. Pair the rest into points, scale them as today, and pass `confidence`. No check on the number of points: 0, 1 or 2 points load as today.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `uv run pytest tests/unit/formats/test_yolov8.py tests/integration/instance_segmentation -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/labelformat/formats/yolov8.py tests/unit/formats/test_yolov8.py
git commit -m "YOLO segmentation reader: read an odd last value as confidence"
```

### Task 4: `on_label_error` hook and reader log summaries

**Files:**
- Modify: `src/labelformat/utils.py` (add `OnLabelErrorHook` after `OnImageErrorHook`, with a comment like it)
- Modify: `src/labelformat/formats/yolov8.py`: `_YOLOv8BaseInput.__init__`, both `get_labels`, new `_log_read_summary`
- Modify: `docs/formats/object-detection/yolov8.md`: in "Error Handling in Labelformat", one sentence on `on_label_error` for Python callers, and that missing label files give one summary warning
- Test: `tests/unit/formats/test_yolov8.py`, new classes `TestYOLOv8OnLabelError` and `TestYOLOv8ReadSummary`

**Interfaces:**
- Consumes: `_read_detections` (Task 2), `_read_segmentations` (Task 3), `YOLOLabelError`.
- Produces: `OnLabelErrorHook = Callable[[Path, Exception], None]` in `labelformat.utils`. `_YOLOv8BaseInput.__init__` sets `self.on_label_error: Optional[utils.OnLabelErrorHook] = None`. Private `_log_read_summary(missing_label_paths: List[Path], missing_count: int, skipped_count: int) -> None` in `yolov8.py`; `missing_label_paths` holds at most the first 5.

No existing test asserts the old per-image warning for a missing label file (checked: no `caplog` in the YOLO tests), so none needs to change.

- [ ] **Step 1: Write the failing tests**

Add a helper `_make_dataset_with_labels(tmp_path, labels: Dict[str, Union[str, bytes, None]]) -> Path`: one 10×20 image `images/<stem>.jpg` and one `labels/<stem>.txt` per entry. For `None`, `labels/<stem>.txt` is created as a directory. Every test is parametrized over both readers, with a good line and a bad line for each: detection `"0 .5 .5 .2 .2\n"` and `"0 .5 .5\n"`; segmentation `"0 .1 .1 .5 .1 .5 .5\n"` and `"7 .1 .1 .5 .1 .5 .5\n"`.

- `test_on_label_error__default_raises`: labels `{"good": good, "bad": bad}`, no hook; `list(get_labels())` raises `YOLOLabelError`.
- `test_on_label_error__skips_image`: labels `{"good": good, "bad": good + bad}` (the bad line is line 2); the hook appends `(path, error)` to a list. `get_labels()` yields only `good.jpg`, with one object. The list has one entry: `path == labels_dir / "bad.txt"`, `isinstance(error, YOLOLabelError)`, and `"line 2:" in str(error)`. (Review Focus 3)
- `test_on_label_error__unreadable_label_file`, labels `{"good": good, "bad": unreadable}`, parametrized over `unreadable` = `b"\xff\xfe\x00"` and `None` (a directory); the same checks, with `"cannot read label file" in str(error)`.
- `test_on_label_error__hook_error_propagates`: labels `{"good": good, "bad": bad}`; the hook raises `RuntimeError("stop")`; `list(get_labels())` raises that `RuntimeError`. This catches a reader that swallows every exception around the hook.
- `test_on_label_error__get_images_lists_all`: with the hook set, `get_images()` lists both `bad.jpg` and `good.jpg`, and the hook is not called.

`TestYOLOv8ReadSummary`, every test parametrized over both readers and using `caplog` at `WARNING` for `labelformat.formats.yolov8`:
- `test_summary__missing_label_files`: 7 images without a label file (`img0.jpg` … `img6.jpg`, write no `.txt`) and one good image; default `include_images_without_label_file`. Exactly one `WARNING` record. It contains `7`, the label paths of the first 5 images in the order `get_images()` gives them, and none of the other 2 paths. (Review Focus 5)
- `test_summary__missing_label_files_included`: the same dataset with `include_images_without_label_file=True`; no `WARNING` record.
- `test_summary__skipped_by_hook`: 3 bad label files and one good one, with a hook set. Exactly one `WARNING` record, and it contains `3`.
- `test_summary__nothing_to_report`: only good label files; no `WARNING` record.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/formats/test_yolov8.py -k "on_label_error or summary__" -v`
Expected: FAIL. `test_on_label_error__default_raises`, `test_summary__missing_label_files_included` and `test_summary__nothing_to_report` pass already. The hook tests raise `YOLOLabelError` because the hook is never called. `test_summary__missing_label_files` finds 7 warnings, one per image.

- [ ] **Step 3: Add the hook**

In both `get_labels`, wrap only the call to `_read_detections`/`_read_segmentations`:

```python
try:
    objects = self._read_detections(label_path, image, category_id_to_category)
except YOLOLabelError as error:
    if self.on_label_error is None:
        raise
    self.on_label_error(label_path, error)
    continue
yield ImageObjectDetection(image=image, objects=objects)
```

In the missing-label-file branch of both `get_labels`, replace the per-image `logger.warning` with a count, and keep the label path while fewer than 5 are kept. Count the images skipped by the hook. After the loop over images, call `_log_read_summary`. It logs at most two warnings, each only if its count is above 0:
- `f"{missing_count} images have no label file and were skipped. First {len(missing_label_paths)}: {', '.join(str(p) for p in missing_label_paths)}"`
- `f"{skipped_count} images were skipped because of a label error. on_label_error got each error."`

Update both `get_labels` docstrings: with `on_label_error` set, an image with a bad label file is skipped and the hook gets the label path and the error; `get_images()` still lists it. Images without a label file and skipped images are each reported in one warning at the end.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `uv run pytest tests/unit/formats/test_yolov8.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/labelformat/utils.py src/labelformat/formats/yolov8.py docs/formats/object-detection/yolov8.md tests/unit/formats/test_yolov8.py
git commit -m "YOLO readers: add on_label_error, log one summary instead of one warning per image"
```

- [ ] **Step 6: Run all checks and open PR 1**

Run: `make format && make static-checks && make test`
Expected: all pass.

Push and open a draft PR against PR 0's branch with PR 1's title from the PR Plan. The description says: the YOLO readers now keep a confidence after the box or polygon; bad YOLO detection lines and unreadable label files now fail the import instead of being skipped, naming the file and line; `SingleInstanceSegmentation` gets `confidence`, so `COCOSingleInstanceSegmentation(category, segmentation, is_crowd)` by position now raises a `TypeError` and must pass `is_crowd=` by keyword; a Python caller can set `on_label_error` to skip such an image instead; images without a label file are no longer logged one warning per image, but in one warning at the end with the count and the first 5 paths, and images skipped by the hook get one warning with the count; polygons with fewer than 3 points load as today; it closes #104 and #112 with the reason from the spec's "Upstream issues"; writing the confidence comes in PR 2.

- [ ] **Step 7: Create the PR 2 branch on top**

```bash
git switch -c michal-stu-392-yolo-save-confidence
```

---

## PR 2: `save_confidence` in the YOLO writers

Branch: `michal-stu-392-yolo-save-confidence`, based on PR 1 (see PR Plan).

### Task 5: `save_confidence` in the writers and the CLI, and the empty-polygon error

**Files:**
- Modify: `src/labelformat/formats/yolov8.py`: `_YOLOv8BaseOutput.__init__` and `add_cli_arguments`, both `save` methods
- Modify: `docs/formats/object-detection/yolov8.md`: the conversion example section, one paragraph on `--save-confidence` (off by default; Ultralytics can't train on files written with it; objects without a confidence are written without one)
- Test: `tests/unit/formats/test_yolov8.py`, new class `TestYOLOv8OutputSaveConfidence`; `tests/integration/object_detection/test_to_yolov8.py`; `tests/integration/instance_segmentation/test_to_yolov8.py`; `tests/integration/object_detection/test_inverse.py`; new `tests/integration/test_yolov8_cli.py`

**Interfaces:**
- Consumes: the readers from Tasks 2–3; `SingleInstanceSegmentation.confidence` from Task 1.
- Produces: `_YOLOv8BaseOutput.__init__(self, output_file: Path, output_split: str, save_confidence: bool = False)`. CLI: `parser.add_argument("--save-confidence", action="store_true", help=...)`. `cli.py` passes the parsed output arguments to the constructor by name, so the name must be `save_confidence`.

- [ ] **Step 1: Write the failing tests**

Unit tests write to `tmp_path / "data.yaml"`; the writer puts labels in `tmp_path / "labels"`, and the reader looks for images in `tmp_path / "images"`, so save a 100×200 `images/image.jpg` with PIL first. Detection inputs use `LabelformatObjectDetectionInput`. For segmentation, add a test-local `_ListInstanceSegmentationInput(categories, images, labels)` subclass of `InstanceSegmentationInput`.

- `test_object_detection__round_trip_keeps_confidence`: one image, three boxes with confidences `0.0`, `1.0`, `0.4`; write with `save_confidence=True`, read back with `YOLOv8ObjectDetectionInput`; categories, boxes (`pytest.approx`) and confidences `[0.0, 1.0, 0.4]` match.
- `test_instance_segmentation__round_trip_keeps_confidence`: a triangle, a 2-point polygon and a 1-point polygon, with confidences `0.0`, `1.0`, `0.4`. Each read-back polygon is its input with the first point repeated at the end (`_multipolygon_to_polygon` closes it), with `pytest.approx`. Categories and confidences match.
- `test_object_detection__save_confidence_writes_last_value`: the line for a box with confidence `0.4` ends in `" 0.4\n"` and has 6 values.
- `test_save_confidence__missing_confidence_written_without_one`, parametrized over both writers: two objects, one with confidence `0.4`, one with `None`, using `caplog`. The second line has no confidence (5 values for detection; an odd count for segmentation). Read back, the confidences are `[0.4, None]`. Exactly one `WARNING` record from `labelformat.formats.yolov8`, and its message contains `1`. (Review Focus 4)
- `test_save_confidence__one_warning_for_many_missing`, parametrized over both writers: two images with 3 objects without a confidence in total. Exactly one `WARNING` record, it contains `3`, and it is logged after both label files exist.
- `test_save_confidence__no_warning_when_all_have_confidence`, parametrized over both writers: all objects have a confidence; no `WARNING` record.
- `test_default__writes_label_file_as_today`, parametrized over both writers and over `{}` and `{"save_confidence": False}` as extra constructor arguments. The objects have confidence `0.4`. `label_path.read_text()` equals an exact string. Detection, the box `xmin=10, ymin=20, xmax=30, ymax=40` of category 1: `"1 0.2 0.15 0.2 0.1\n"`. Segmentation, the triangle `[(10, 20), (50, 20), (50, 100)]` of category 1: `"1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.1\n"`. Both strings are the exact output of the writers on `main`. No `WARNING` record.
- `test_write__empty_polygon_raises`, parametrized over `save_confidence` `True`/`False` and over the segmentation `MultiPolygon(polygons=[[]])`, `MultiPolygon(polygons=[])`, and `MultiPolygon(polygons=[[(10, 20), (50, 20), (50, 100)], []])` (Review Focus 6). Category `dog`, image `image.jpg`. Raises `ValueError` (not `IndexError`), and the message contains `image.jpg`, `dog` and `empty polygon`.
- `test_object_detection__save_confidence_bool_written_as_number`: a box with `confidence=True`; the line ends in `" 1.0\n"`.

Tighten the comparators so a default export with a stray confidence fails. Today `_assert_yolov8_labels_equal` in `tests/integration/object_detection/test_to_yolov8.py` checks only the first five tokens, and the one in `tests/integration/instance_segmentation/test_to_yolov8.py` pairs values with `zip()`, which drops a trailing confidence. Both ignore extra rows.
- Both: read whole files and assert the same number of lines (`len(file1.read_text().splitlines()) == len(file2...)`).
- Detection: assert `len(parts1) == len(parts2) == 5`. `test_lightly_to_yolov8` then checks that the default export drops a confidence, since the Lightly fixtures have one.
- Segmentation: assert `len(parts2) % 2 == 1` (the class plus pairs). The token counts can't be compared exactly: the writer repeats the first point and the fixtures don't.

Both tightened comparators pass on today's writer (checked).

In `tests/integration/object_detection/test_inverse.py`, add `test_yolov8_inverse__with_confidence`: like `test_yolov8_inverse` with `get_input(with_confidence=True)` and `save_confidence=True`; the labels read back equal the input.

In the new `tests/integration/test_yolov8_cli.py`, add `test_cli__save_confidence`, parametrized over `([], "1 0.2 0.15 0.2 0.1\n")` and `(["--save-confidence"], "1 0.2 0.15 0.2 0.1 0.4\n")`. Write a COCO detection JSON to `tmp_path / "train.json"`: one image `image.jpg` (100×200), categories `0 cat`, `1 dog`, one annotation of category 1 with `bbox` `[10, 20, 20, 20]` and `score` `0.4`. Set `sys.argv` with `monkeypatch` to `["labelformat", "convert", "--task", "object-detection", "--input-format", "coco", "--input-file", <json>, "--output-format", "yolov8", "--output-file", <tmp_path / "out/data.yaml">, *extra]` and call `labelformat.cli.cli.main()`. The label file `out/labels/image.txt` equals the expected string exactly.

In the same file, add `test_cli__save_confidence_segmentation`, parametrized over `([], "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.1\n")` and `(["--save-confidence"], "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.1 0.4\n")`. Write a YOLOv8 dataset under `tmp_path / "in"`: `data.yaml` with `path: .`, `train: images`, `names: {0: cat}`; a 100×200 `images/image.jpg`; and `labels/image.txt` with `"0 0.1 0.1 0.5 0.1 0.5 0.5 0.4\n"`. Run the CLI with `--task instance-segmentation --input-format yolov8 --input-file <in/data.yaml> --output-format yolov8 --output-file <out/data.yaml>` and the extra arguments. The label file `out/labels/image.txt` equals the expected string exactly; the writer repeats the first point, as today.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/formats/test_yolov8.py tests/integration/test_yolov8_cli.py tests/integration/object_detection tests/integration/instance_segmentation -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'save_confidence'`, an unknown `--save-confidence` option, and `IndexError` in `test_write__empty_polygon_raises`. The tightened comparators and `test_default__...` with `{}` pass.

- [ ] **Step 3: Implement the flag and the empty-polygon error**

- `__init__` stores `self._save_confidence`.
- Both `save` methods: when `self._save_confidence` is set and `obj.confidence is not None`, append `f" {float(obj.confidence)}"` before the newline. When it is set and `obj.confidence is None`, write the line as today and add 1 to a count. With the flag off, the line is unchanged.
- After the last label file, if the count is above 0: `logger.warning(f"{count} objects have no confidence and were written without one, although save_confidence is set.")`.
- Segmentation `save`, after the `MultiPolygon` check and before `_multipolygon_to_polygon`: if `obj.segmentation.polygons` is empty or any polygon has no points, raise `ValueError(f"Object of category '{obj.category.name}' in image '{label.image.filename}' has an empty polygon, which can't be written in YOLO format.")`. Polygons with 1 or 2 points are written as today.

- [ ] **Step 4: Run all checks**

Run: `make format && make static-checks && make test`
Expected: all pass.

- [ ] **Step 5: Commit and open PR 2**

```bash
git add src/labelformat/formats/yolov8.py docs/formats/object-detection/yolov8.md tests/unit/formats/test_yolov8.py tests/integration/test_yolov8_cli.py tests/integration/object_detection/test_to_yolov8.py tests/integration/instance_segmentation/test_to_yolov8.py tests/integration/object_detection/test_inverse.py
git commit -m "YOLO writers: add save_confidence and a clear error for empty polygons"
```

Push and open a draft PR against PR 1's branch with PR 2's title from the PR Plan. The description says: the default export is unchanged and Ultralytics can still train on it; with `--save-confidence` an export keeps the confidence on a round trip, and objects without one are written without one, with a warning; writing an empty polygon now fails with an error that names the image and category instead of an `IndexError`; the LightlyStudio follow-up comes after the release.
