---
title: "Convert Pascal VOC to YOLO Format (XML to TXT)"
description: "Convert Pascal VOC XML annotations to YOLO .txt labels and data.yaml with one command or a short Python script, including train/val splits and common errors."
---

# Converting Pascal VOC to YOLO Format

Pascal VOC stores one XML file per image with boxes in pixels. YOLO expects one `.txt` file per image with normalized boxes, plus a `data.yaml` file that lists the classes. This guide converts between the two with Labelformat, using the command line or Python.

If you already know your class names, this is the whole conversion:

``` shell
pip install labelformat

labelformat convert \
    --task object-detection \
    --input-format pascalvoc \
    --input-folder voc/annotations \
    --category-names cat,dog \
    --output-format yolov8 \
    --output-file yolo/data.yaml \
    --output-split train
```

The label files are the same for YOLOv5 to YOLOv12 and YOLOv26. You can keep `yolov8` or use another version name, such as `yolov11`, as the output format.

## What Changes in the Conversion

| | Pascal VOC | YOLO |
|---|---|---|
| **Label file** | One `.xml` per image | One `.txt` per image |
| **Box** | `xmin, ymin, xmax, ymax` | `center_x center_y width height` |
| **Units** | Pixels | Fractions of the image size, from 0 to 1 |
| **Class** | Name, such as `cat` | Number, such as `0` |
| **Class list** | Not stored in one place | `names` in `data.yaml` |

For example, take this object in a 640 × 480 image:

``` xml
<annotation>
    <filename>image1.jpg</filename>
    <size>
        <width>640</width>
        <height>480</height>
        <depth>3</depth>
    </size>
    <object>
        <name>cat</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>200</ymin>
            <xmax>300</xmax>
            <ymax>400</ymax>
        </bndbox>
    </object>
</annotation>
```

The YOLO values are calculated like this:

```
center_x = (100 + 300) / 2 / 640 = 0.3125
center_y = (200 + 400) / 2 / 480 = 0.625
width    = (300 - 100) / 640     = 0.3125
height   = (400 - 200) / 480     = 0.4167
```

If `cat` is the first class, the line in `image1.txt` is (rounded here):

```
0 0.3125 0.625 0.3125 0.4167
```

## Step 1: Prepare Your Dataset

This guide assumes the following structure:

```
voc/
├── annotations/
│   ├── image1.xml
│   └── image2.xml
└── images/
    ├── image1.jpg
    └── image2.jpg
```

The XML files must be directly inside the input folder. Subfolders are not searched.

## Step 2: List Your Class Names

Pascal VOC has no central class list, so you need to pass every class name to Labelformat. This script collects them from your XML files:

``` python
import xml.etree.ElementTree as ET
from pathlib import Path

names = set()
for xml_path in Path("voc/annotations").glob("*.xml"):
    for name in ET.parse(xml_path).getroot().findall("object/name"):
        names.add(name.text)

print(",".join(sorted(names)))
```

The output can be used directly as the value for `--category-names`:

```
cat,dog
```

The order matters: the first name becomes class `0`, the second class `1`, and so on. Use the same order every time you convert data for the same model.

## Step 3: Convert the Labels

``` shell
labelformat convert \
    --task object-detection \
    --input-format pascalvoc \
    --input-folder voc/annotations \
    --category-names cat,dog \
    --output-format yolov8 \
    --output-file yolo/data.yaml \
    --output-split train
```

This writes `yolo/data.yaml` and one `.txt` file per image to `yolo/labels/`. The generated `data.yaml` looks like this:

``` yaml
names:
  0: cat
  1: dog
nc: 2
path: .
train: images
```

## Step 4: Add the Images

Labelformat converts labels only and does not copy images. Copy them next to the `labels` folder:

``` shell
cp -r voc/images yolo/images
```

The dataset now has the structure YOLO expects:

```
yolo/
├── data.yaml
├── images/
│   ├── image1.jpg
│   └── image2.jpg
└── labels/
    ├── image1.txt
    └── image2.txt
```

## Converting Train and Validation Splits

Training usually needs both a train and a validation set. If your Pascal VOC data is already split into `voc/train` and `voc/val`, each with its own `annotations` and `images` folder, convert them one after the other:

``` shell
for split in train val; do
    labelformat convert \
        --task object-detection \
        --input-format pascalvoc \
        --input-folder voc/$split/annotations \
        --category-names cat,dog \
        --output-format yolov8 \
        --output-file yolo/$split/data.yaml \
        --output-split $split
    cp -r voc/$split/images yolo/$split/images
done
```

Each run writes a `data.yaml` for its own split. For training, create one `yolo/data.yaml` that covers both, and set `path` to the absolute path of your `yolo` folder:

``` yaml
path: /absolute/path/to/yolo
train: train/images
val: val/images
names:
  0: cat
  1: dog
```

Use the same `--category-names` in the same order for both splits. Otherwise, the class numbers will not match.

## Using the Python API

The same conversion as in step 3, in Python:

``` python
from pathlib import Path

from labelformat.formats import (
    PascalVOCObjectDetectionInput,
    YOLOv8ObjectDetectionOutput,
)

label_input = PascalVOCObjectDetectionInput(
    input_folder=Path("voc/annotations"),
    category_names="cat,dog",
)
YOLOv8ObjectDetectionOutput(
    output_file=Path("yolo/data.yaml"),
    output_split="train",
).save(label_input=label_input)
```

## Common Problems

### Unknown category name

`Unknown category name 'dog'` means that an XML file contains a class missing from `--category-names`. Run the script from step 2 to get the full list. Names are case-sensitive, and there must be no space after a comma. If a class name itself contains a space, put quotes around the list:

``` shell
--category-names "traffic light,stop sign"
```

### Division by zero

Some XML files have a `width` or `height` of `0` in their `size` element. YOLO boxes are relative to the image size, so the conversion stops with a `ZeroDivisionError`. Write the real image size into these files and convert again.

### Label files don't match the images

Label files are named after the `<filename>` element inside the XML, not after the XML file itself. If images were renamed after labeling, update `<filename>` as well.

### Objects marked as difficult

YOLO labels have no field for `difficult`, `truncated` or `occluded`. These flags are dropped, and the objects are still converted. If you don't want to train on difficult objects, remove them from the XML files first.

### Boxes in the original VOC dataset

The original Pascal VOC dataset counts pixels from 1 instead of 0. Labelformat uses the coordinates as written, so boxes can be off by up to one pixel compared with tools that subtract 1.

## Next Steps

- Read more about the [Pascal VOC format](../formats/object-detection/pascalvoc.md) and the [YOLOv8 format](../formats/object-detection/yolov8.md).
- Starting from COCO JSON instead? See [Converting COCO to YOLOv8](converting-coco-to-yolov8.md).
- Browse all [supported object detection formats](../formats/object-detection/index.md).
