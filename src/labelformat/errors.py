class LabelWithoutImageError(Exception):
    """Raised when a label is found without a corresponding image."""

    pass


class YOLOLabelError(ValueError):
    """Raised when a YOLO label file can't be read or has a malformed line."""

    pass
