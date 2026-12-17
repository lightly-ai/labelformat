# Confidence in YOLO detection and segmentation labels

Labelformat part of STU-392 (parent STU-269).

## Why

YOLO predictions often have a confidence for each box or polygon. LightlyStudio loses it on import
and on export, so a predictions source can't be filtered or compared by confidence. Today the YOLO
reader drops detection lines that have a confidence, and drops the confidence from segmentation
lines without a warning.

Ultralytics writes `class <box or polygon> [confidence]`, with the confidence only when
`save_conf=True`.

## Goals

- The YOLO readers keep the confidence for detection and segmentation, without the user saying
  whether the files have one (see Known limits for the exception).
- The YOLO writers can write the confidence, so an export can be imported again without losing it.
- No prediction is dropped without an error: a line is loaded, or the import fails and names the file
  and the line.
- Well-formed ground truth is read and written exactly as today.

## Non-goals

- Ultralytics tracking output: one label file per video frame, with a track ID at the end of each
  line. It is a different format, and these readers don't read it.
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

**Export**
- **Opt-in, off by default (picked).** Matches Ultralytics' `save_conf`, and the default export can
  still be used for training. A default round trip loses the confidence.
- **Always write it.** An export of predictions can no longer be used for training.
- **Never write it.** The confidence can't be kept on a round trip.

**Import**
- **An extra value is a confidence; anything else is an error (picked).** Each line is read on its own,
  by counting values.
- **Decide per dataset whether lines have a confidence, with an override flag.** Needs state, a flag,
  and an error that can come partway through an import. Rejected.

## Design

### Model

`SingleInstanceSegmentation` gets `confidence: float | None = None`, between 0 and 1 like in
`SingleObjectDetection`. Unlike there, a `bool` is rejected with an explicit check, because `True` and
`False` pass a range check. The new field comes before `is_crowd` in
`COCOSingleInstanceSegmentation`, so a caller that passes `is_crowd` by position would otherwise set a
confidence.

### Reader

| Line | Result |
|---|---|
| Detection, 5 values | box |
| Detection, 6 values | box + confidence |
| Segmentation, even count after the class | polygon, as today |
| Segmentation, odd count after the class | polygon + the last value as confidence |

Anything else is an error that names the file and the line:

- detection with a count other than 5 or 6,
- segmentation with fewer than 3 points left after the confidence. A polygon needs 3 points. Lines
  without a confidence are not checked, so ground truth reads as today,
- a value that isn't a finite number,
- an unknown class ID,
- a confidence outside 0 to 1.

A label file that exists but can't be read is an error too. A missing label file is handled as today
(`include_images_without_label_file`). Today the detection reader logs and skips
these files and lines; it now raises, like the segmentation reader already does. YOLO has no comment
syntax, so a malformed line means a broken file. Ultralytics skips such an image; we fail, so the user
learns which file and line is wrong. The PR title states this behavior change.

### Writer

The YOLO writers get `save_confidence: bool = False`, named after Ultralytics' `save_conf`. The CLI
option is `--save-confidence`.

- `False`: lines are written as today.
- `True`: the confidence is written after the coordinates on every line, as a float formatted like
  the coordinates. An object without a confidence is an error, because a placeholder would be read back
  as a real confidence. So is a polygon written with fewer than 3 points, because the reader rejects
  it with a confidence. All objects of an image are checked before its label file is opened, so an
  error never leaves a half-written label file. Label files written before the error stay, as with
  today's errors.

### Known limits

A line alone can't show what its values mean, so one kind of broken line is read wrong without an
error: **segmentation missing its last coordinate** has an odd count and is read as a polygon with a
confidence. This is the broken file #104 describes.

### Upstream issues

We intend to close #104 and its fix #112. An odd number of values after the class is valid Ultralytics output,
so the reader can't reject it, and the example line in #104 is now read as a triangle with a
confidence of 0.9 (see Known limits).

### LightlyStudio follow-up

A separate PR after the labelformat release: the import passes the confidence of segmentations, the
polygon export passes it to labelformat, the YOLO export gets `save_confidence`, and LightlyStudio
uses the released labelformat.

## Tests

- Every row of the reader table, and every error case, with the file and line in the message.
- Well-formed ground truth files are read exactly as today.
- A file that mixes lines with and without a confidence: each line is read on its own.
- Round trip: write with `save_confidence=True`, read back, and every confidence is kept, including 0.0
  and 1.0. Boxes and polygons are kept too.
- With `save_confidence=True`, an object without a confidence raises an error.

## Left to the builder

- How the two readers share the line parsing.
- The wording of errors, and the error type. A `ValueError` subclass is fine.
