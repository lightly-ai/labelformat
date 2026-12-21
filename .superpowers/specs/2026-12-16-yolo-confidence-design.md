# Confidence in YOLO detection and segmentation labels

Labelformat part of STU-392 (parent STU-269).

## Why

YOLO predictions often have a confidence for each box or polygon. LightlyStudio loses it on import
and on export, so a predictions source can't be filtered or compared by confidence. Today the YOLO
reader drops detection lines that have a confidence, and drops the confidence from segmentation
lines without a warning.

Every standard YOLO tool writes `class <box or polygon> [confidence]`. Most write the confidence only
with `save_conf=True`; YOLOv6 always writes it.

## Goals

- The YOLO readers keep the confidence for detection and segmentation, without the user saying
  whether the files have one (see Known limits for the exception).
- The YOLO writers can write the confidence, so an export can be imported again without losing it.
- No prediction is dropped without an error: a line is loaded, or the import fails and names the file
  and the line. A caller can choose to skip the image instead, and is told why.
- Well-formed ground truth is read and written exactly as today.
- Logs stay readable on datasets with millions of objects: no message is logged once per image,
  object or line.

## Non-goals

- Tracking output, which ends each line with a track ID (see Known limits).
- Other YOLO outputs: oriented boxes (OBB), pose, classification, and the COCO results JSON from
  `val save_json=True`.
- A confidence in other formats' segmentation readers and writers, such as COCO `score`.

## Anti-goals

- **Guessing what a value means.** The reader never decides from a value whether it is a confidence
  or a coordinate. Earlier versions of this design did, and every guess needed more rules and
  warnings, and could still alter ground truth (a coordinate written as `1.005`).
- **State, a flag, or reading the label files twice.** Datasets can have millions of files served from
  the cloud.
- **A default export that Ultralytics can't train on.** Its training loader rejects a detection row
  with 6 columns and a segmentation row with an odd number of coordinates, and skips the whole image.

## Approaches

**Import**
- **Count the values on each line; an extra value is a confidence (picked).** No state, no flag.
- **Decide per dataset whether lines have a confidence, with an override flag.** Needs state, a flag,
  and an error that can come partway through an import. Rejected.

**Export**
- **Opt-in, off by default (picked).** Matches Ultralytics' `save_conf`, and the default export can
  still be used for training. A default round trip loses the confidence.
- **Always write it.** An export of predictions can no longer be used for training.
- **Never write it.** The confidence can't be kept on a round trip.

## Design

### Model

`SingleInstanceSegmentation` gets `confidence: float | None = None`, between 0 and 1 like in
`SingleObjectDetection`. Unlike there, a `bool` is rejected with an explicit check, because `True` and
`False` pass a range check. The new field comes before `is_crowd` in
`COCOSingleInstanceSegmentation`, so a caller that passes `is_crowd` by position would otherwise set a
confidence.

### Reader

Each line is read on its own, by counting the values after the class. These are the lines that
Ultralytics (YOLOv8, v11, v26, the v10 and v12 forks), YOLOv5, v6, v7 and v9 write:

| Task | Line | Values after the class | Written by | Read as |
|---|---|---|---|---|
| Detection | `c x y w h` | 4 | all, by default | box |
| Detection | `c x y w h conf` | 5 | all with `save_conf`; YOLOv6 always | box + confidence |
| Segmentation | `c x1 y1 … xn yn`, n ≥ 3 | 2n | all, by default | polygon |
| Segmentation | `c x1 y1 … xn yn conf`, n ≥ 3 | 2n + 1 | all with `save_conf` | polygon + confidence |
| Segmentation | `c`, `c x y`, `c x1 y1 x2 y2` | 0, 2, 4 | a mask without a usable outline¹ | polygon with 0 to 2 points |
| Segmentation | `c conf`, `c x y conf`, `c x1 y1 x2 y2 conf` | 1, 3, 5 | the same, with `save_conf` | the same + confidence |

¹ Ultralytics before 8.4.117, YOLOv5 and YOLOv9. Polygons with fewer than 3 points load as today;
Ultralytics' own loaders skip them, and the reader leaves that to the caller.

The standard tools write values with `%g`, so `1`, `0` and `1.2e-05` are valid. A class can be written as `3` by a
tool that holds it as a float.

Reading each line on its own also reads files that mix lines with and without a confidence. The
standard tools don't write them, since `save_conf` holds for a whole run, but our writer does (see
Writer), and so does merging files or predicting twice into one folder with `exist_ok=True`.

Blank lines are skipped, as today. Anything else is an error that names the file and the line,
numbered as an editor shows it (blank lines count):

- detection with a count other than 4 or 5,
- a value that isn't a finite number,
- a class ID that isn't an integer (`0.0`, `0.5`), as today, or that is unknown,
- a confidence outside 0 to 1.

A label file that exists but can't be read is an error that names the file. A missing label file is
handled as today (`include_images_without_label_file`), but logged once (see Logging).

**Behavior change:** today the detection reader logs and skips bad files and lines; it now raises,
like the segmentation reader already does. YOLO has no comment syntax, so a bad line means a broken
file. Ultralytics skips such an image; we fail, so the user learns which file and line is wrong. The
PR title states this change.

### Skipping a bad label file

A caller that saves while it reads, like LightlyStudio, is left with half an import when the reader
raises. It can't catch the error and go on, because `get_labels()` is a generator. So the YOLO inputs
get an optional hook, `on_label_error: Optional[OnLabelErrorHook] = None`, with
`OnLabelErrorHook = Callable[[Path, Exception], None]`.

- It is an attribute set after construction, like the `on_error` hook for unreadable images. It is
  not a constructor argument or a CLI option, so a CLI run fails loudly.
- `None`: the error is raised.
- With a hook: on a label error (a bad line, or a label file that can't be read), the reader calls the
  hook with the label path and the error, and skips the image in `get_labels()`. It doesn't yield the
  image without objects, because that would look like an image without predictions. Any other
  exception is raised.
- `get_images()` doesn't read labels, so it still lists the image. Knowing about it there would need
  state or a second read. A caller that uses both removes the image itself, using the path the hook
  got. The writers don't know about the hook: a caller that sets it and passes the input to a writer
  that uses `get_images()`, like the COCO writers, gets the skipped image without annotations.
- It is separate from `on_error`, so a caller that skips unreadable images doesn't skip bad labels
  without knowing.

The hook covers bad labels only. A half import for any other reason is for the caller to handle.

### Writer

The YOLO writers get `save_confidence: bool = False`, named after Ultralytics' `save_conf`. The CLI
option is `--save-confidence`.

- `False`: lines are written as today.
- `True`: the confidence is written after the coordinates, as a float formatted like the
  coordinates. An object without a confidence is written without one, because a placeholder would
  be read back as a real confidence. They are counted for one warning (see Logging).

Polygons with 1 or 2 points are written as today. As for every polygon, the writer repeats the
first point to close it, so they read back with 2 or 3 points.

An empty polygon is read but can't be written, as today: a YOLO line without points is useless
downstream, and writing it would be new code for a rare case. Today the writer fails with a bare
`IndexError`; it now raises a clear error that names the image and the category.

### Logging

A predictions import can have hundreds of thousands of images without a label file, because the
standard tools write no file for an image without predictions. One message per image makes the log
unreadable. So the readers and writers count instead, and log one summary each:

- Reader, missing label files (without `include_images_without_label_file`): today one warning per
  image; now one warning at the end of `get_labels()` with the count and the first 5 paths.
- Reader, images skipped by `on_label_error`: one warning at the end of `get_labels()` with the
  count. The hook gets each error, so the caller can report them.
- Writer, objects written without a confidence: one warning at the end of the export with the count.

A summary is logged only if its count is above 0. A caller that stops reading early gets no summary.

### Known limits

A line alone can't show what its values mean, so some lines are read wrong without an error:

- **Segmentation missing its last coordinate** has an odd count and is read as a polygon with a
  confidence. This is the broken file #104 describes.
- **Tracking output** ends each line with an integer track ID, starting at 1. Without `save_conf`,
  a detection line `c x y w h 1` is read as confidence 1.0, and a track ID of 2 or more is an error,
  as a confidence outside 0 to 1. On a segmentation line the track ID flips the count: it is read as
  a confidence, or as half of an extra point with the real confidence.

### Upstream issues

We intend to close #104 and its fix #112. An odd number of values after the class is valid Ultralytics
output, so the reader can't reject it. The example line in #104 is now read as a triangle with a
confidence of 0.9.

### LightlyStudio follow-up

A separate PR after the labelformat release: the import passes the confidence of segmentations, the
polygon export passes it to labelformat, the YOLO export gets `save_confidence`, and LightlyStudio
uses the released labelformat.

## Tests

- Every row of the reader table and every error, with the file and line in the message (the file
  only, for a file that can't be read). The line number counts blank lines.
- Well-formed ground truth is read exactly as today, including polygons with 0 to 2 points.
- A file that mixes lines with and without a confidence.
- Round trip with `save_confidence=True`: every confidence is kept, including 0.0 and 1.0, and so are
  boxes. Polygons, including those with 1 or 2 points, read back with the first point repeated.
- The default export, and `save_confidence=False`, write the same files as today, without a
  confidence, also for objects that have one. The same for the CLI with and without
  `--save-confidence`.
- Writing an empty polygon raises the new error, with and without `save_confidence`.
- With `save_confidence=True`, an object without a confidence is written without one, and reads back
  as `None`.
- Logging: many images without a label file give one warning with the count and the first 5 paths;
  many images skipped by the hook give one warning with the count; many objects without a confidence
  give one warning with the count. Nothing is logged when there is nothing to report.
- Without `on_label_error`, a bad line raises. With it, for both readers: the hook gets the label path
  and the error, that image is skipped, and the others still load. An unreadable label file goes to
  the hook too.

## Left to the builder

- How the two readers share the line parsing.
- The wording of errors, and the error type. A `ValueError` subclass is fine.
