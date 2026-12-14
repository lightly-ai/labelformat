import logging
import posixpath
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Optional, Tuple
from urllib.parse import urlsplit

import fsspec
import PIL.Image
from fsspec.core import url_to_fs

from labelformat.model.image import Image
from labelformat.types import PathLike

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".ppm",
    ".bmp",
    ".pgm",
    ".tif",
    ".tiff",
    ".webp",
}

# JPEG SOF (Start of Frame) markers that contain image dimensions.
# Excludes 0xC4 (DHT - Define Huffman Table) and 0xC8 (JPG reserved).
# List from https://www.disktuna.com/list-of-jpeg-markers/
JPEG_SOF_MARKERS = {
    0xC0,  # SOF0 - Baseline DCT
    0xC1,  # SOF1 - Extended Sequential DCT
    0xC2,  # SOF2 - Progressive DCT
    0xC3,  # SOF3 - Lossless (sequential)
    0xC5,  # SOF5 - Differential sequential DCT
    0xC6,  # SOF6 - Differential progressive DCT
    0xC7,  # SOF7 - Differential lossless (sequential)
    0xC9,  # SOF9 - Extended sequential DCT, Arithmetic coding
    0xCA,  # SOF10 - Progressive DCT, Arithmetic coding
    0xCB,  # SOF11 - Lossless (sequential), Arithmetic coding
    0xCD,  # SOF13 - Differential sequential DCT, Arithmetic coding
    0xCE,  # SOF14 - Differential progressive DCT, Arithmetic coding
    0xCF,  # SOF15 - Differential lossless (sequential), Arithmetic coding
}


class ImageDimensionError(Exception):
    """Raised when unable to extract image dimensions.

    Carries the offending image path (when available) so callers and error
    hooks can identify which file failed.
    """

    def __init__(self, message: str, path: Optional[PathLike] = None) -> None:
        super().__init__(message)
        self.path = path


# Hook invoked when an image cannot be read during a folder scan. Receives the
# offending path and the raised ImageDimensionError. Returning normally skips
# the file; raising propagates.
OnImageErrorHook = Callable[[Path, ImageDimensionError], None]


def _path_suffix(path: PathLike) -> str:
    path_str = str(path)
    parsed = urlsplit(path_str)
    # For URI-like inputs (s3://, memory://, file://), extract suffix from URL path.
    if parsed.scheme:
        return PurePosixPath(parsed.path).suffix.lower()
    return Path(path_str).suffix.lower()


def _relative_path(path: str, root: str) -> str:
    root_path = PurePosixPath(root)
    try:
        return str(PurePosixPath(path).relative_to(root_path))
    except ValueError:
        # Fallback for filesystems that may return non-normalized paths.
        return posixpath.relpath(path, start=root if root else ".")


def get_jpeg_dimensions(file_path: PathLike) -> Tuple[int, int]:
    """Try to efficiently get JPEG dimensions from file headers without decoding the image.

    This method reads only the JPEG file headers looking for the Start Of Frame (SOFn)
    marker which contains the dimensions. This is much faster than decoding the entire
    image as it:
    - Only reads the file headers (typically a few KB) instead of the entire file
    - Doesn't perform any image decompression
    - Doesn't load the pixel data into memory

    This works for most standard JPEG files (including progressive JPEGs) but may fail
    for some unusual formats or corrupted files. In those cases, an ImageDimensionError
    is raised and a full image decode may be needed as fallback.

    Args:
        file_path: Path or URI to the JPEG file

    Returns:
        Tuple of (width, height)

    Raises:
        ImageDimensionError: If dimensions cannot be extracted from headers
    """
    try:
        with fsspec.open(str(file_path), "rb") as img_file:
            # Check SOI marker
            if img_file.read(2) != b"\xff\xd8":
                raise ImageDimensionError("Invalid JPEG format")
            while True:
                marker = img_file.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    raise ImageDimensionError("Invalid JPEG format")
                # Find SOFn marker
                if marker[1] in JPEG_SOF_MARKERS:
                    # Skip marker length
                    img_file.seek(3, 1)
                    dimensions = img_file.read(4)
                    if len(dimensions) < 4:
                        raise ImageDimensionError("Invalid JPEG format")
                    h = int.from_bytes(dimensions[:2], "big")
                    w = int.from_bytes(dimensions[2:], "big")
                    return w, h
                # Skip to next marker
                length = int.from_bytes(img_file.read(2), "big")
                # The length counts its own two bytes. A smaller value, or the end of
                # the file, would move the position back and the loop might never end.
                if length < 2:
                    raise ImageDimensionError("Invalid JPEG format")
                img_file.seek(length - 2, 1)
    except Exception as e:
        raise ImageDimensionError(f"Failed to read JPEG dimensions: {str(e)}")


def get_png_dimensions(file_path: PathLike) -> Tuple[int, int]:
    """Try to efficiently get PNG dimensions from file headers without decoding the image.

    This method reads only the PNG IHDR (Image Header) chunk which is always the first
    chunk after the PNG signature. This is much faster than decoding the entire image as it:
    - Only reads the first ~30 bytes of the file
    - Doesn't perform any image decompression
    - Doesn't load the pixel data into memory

    This works for all valid PNG files since the IHDR chunk is mandatory and must appear
    first according to the PNG specification. However, it may fail for corrupted files
    or files that don't follow the PNG spec. In those cases, an ImageDimensionError is
    raised and a full image decode may be needed as fallback.

    Args:
        file_path: Path or URI to the PNG file

    Returns:
        Tuple of (width, height)

    Raises:
        ImageDimensionError: If dimensions cannot be extracted from headers
    """
    try:
        with fsspec.open(str(file_path), "rb") as img_file:
            # Skip PNG signature
            img_file.seek(8)
            # Read IHDR chunk
            chunk_length = int.from_bytes(img_file.read(4), "big")
            chunk_type = img_file.read(4)
            if chunk_type == b"IHDR":
                w = int.from_bytes(img_file.read(4), "big")
                h = int.from_bytes(img_file.read(4), "big")
                return w, h
            raise ImageDimensionError("Invalid PNG format")
    except Exception as e:
        raise ImageDimensionError(f"Failed to read PNG dimensions: {str(e)}")


def get_image_dimensions(image_path: PathLike) -> Tuple[int, int]:
    """Get image dimensions using the most efficient method available.

    Args:
        image_path: Path or URI to the image file

    Returns:
        Tuple of (width, height)

    Raises:
        Exception: If image dimensions cannot be extracted using any method
    """
    suffix = _path_suffix(image_path)
    if suffix in {".jpg", ".jpeg"}:
        try:
            return get_jpeg_dimensions(image_path)
        except ImageDimensionError:
            pass
    elif suffix == ".png":
        try:
            return get_png_dimensions(image_path)
        except ImageDimensionError:
            pass

    try:
        with fsspec.open(str(image_path), "rb") as img_file:
            with PIL.Image.open(img_file) as img:
                return img.size
    except (PIL.UnidentifiedImageError, OSError) as error:
        raise ImageDimensionError(
            f"Failed to read image dimensions for '{image_path}': {error}",
            path=image_path,
        ) from error


def get_images_from_folder(
    folder: PathLike,
    on_error: Optional[OnImageErrorHook] = None,
) -> Iterable[Image]:
    """Yields an Image structure for all images in the given folder.

    The order of the images is arbitrary. Images in nested folders are included.

    Args:
        folder: Path or URI to the folder containing images.
        on_error: Optional hook invoked when an image cannot be read. When
            ``None`` (the default), a failure raises ``ImageDimensionError`` and
            aborts iteration. When provided, the hook is called with the
            offending path and the error, and the file is skipped so iteration
            continues.
    """
    image_id = 0
    logger.debug(f"Listing images in '{folder}'...")
    fs, fs_folder = url_to_fs(str(folder))
    if not fs.exists(fs_folder):
        logger.debug(f"Image folder '{folder}' does not exist.")
        return

    for image_path in fs.find(fs_folder):
        if fs.isdir(image_path):
            continue
        if _path_suffix(image_path) not in IMAGE_EXTENSIONS:
            logger.debug(f"Skipping non-image file '{image_path}'")
            continue
        image_filename = _relative_path(path=image_path, root=fs_folder)
        image_uri = fs.unstrip_protocol(image_path)
        try:
            image_width, image_height = get_image_dimensions(image_uri)
        except ImageDimensionError as error:
            if on_error is None:
                raise
            on_error(Path(image_uri), error)
            continue
        yield Image(
            id=image_id,
            filename=image_filename,
            width=image_width,
            height=image_height,
        )
        image_id += 1
