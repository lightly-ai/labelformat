"""Mask utilities implemented with Pillow and NumPy, without OpenCV."""

from pathlib import Path
from typing import Generator, List, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

from labelformat.model.binary_mask_segmentation import BinaryMaskSegmentation
from labelformat.model.bounding_box import BoundingBox, BoundingBoxFormat
from labelformat.model.multipolygon import MultiPolygon

# Copied from OpenCV and then vibe-translated to using only numpy.
# --- I/O and thresholding ---


def _read_grayscale(mask_path: Path) -> NDArray[np.uint8]:
    img = Image.open(mask_path).convert("L")
    return np.asarray(img, dtype=np.uint8)


def _otsu_threshold(img: NDArray[np.uint8]) -> int:
    hist: NDArray[np.float32] = np.bincount(img.ravel(), minlength=256).astype(
        np.float32
    )
    total = img.size
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))

    denom = omega * (1.0 - omega)
    denom[denom == 0] = np.nan

    mu_t = mu[-1]
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom

    return int(np.nanargmax(sigma_b2))


def _apply_threshold(
    img: NDArray[np.uint8], threshold: Union[int, None]
) -> NDArray[np.uint8]:
    t = _otsu_threshold(img) if threshold is None else int(threshold)
    return (img > t).astype(np.uint8)


def _ensure_odd(n: int) -> int:
    if n <= 0:
        return 0
    return n if n % 2 == 1 else n + 1


def _morph_open_close(
    binary: NDArray[np.uint8], morph_open: int, morph_close: int
) -> NDArray[np.uint8]:
    if morph_open <= 0 and morph_close <= 0:
        return binary

    img = Image.fromarray((binary * 255).astype(np.uint8))

    if morph_open > 0:
        k = _ensure_odd(morph_open)
        img = img.filter(ImageFilter.MinFilter(size=k)).filter(
            ImageFilter.MaxFilter(size=k)
        )

    if morph_close > 0:
        k = _ensure_odd(morph_close)
        img = img.filter(ImageFilter.MaxFilter(size=k)).filter(
            ImageFilter.MinFilter(size=k)
        )

    return (np.asarray(img) > 0).astype(np.uint8)


def binarize_mask(
    mask_path: Path,
    threshold: Union[int, None] = None,
    morph_open: int = 0,
    morph_close: int = 0,
) -> NDArray[np.uint8]:
    """Read an image, produce a 0 or 1 mask, and apply optional morphology."""
    try:
        img = _read_grayscale(mask_path=mask_path)
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"Failed to read mask image: {mask_path}") from e

    binary = _apply_threshold(img=img, threshold=threshold)
    return _morph_open_close(
        binary=binary, morph_open=morph_open, morph_close=morph_close
    )


# --- Connected components (8-connectivity) ---


def _uf_find(par: List[int], x: int) -> int:
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


def _uf_union(par: List[int], a: int, b: int) -> None:
    ra, rb = _uf_find(par, a), _uf_find(par, b)
    if ra != rb:
        par[rb] = ra


def _connected_components(
    binary_mask: NDArray[np.uint8], connectivity: int = 8
) -> Tuple[int, NDArray[np.int32]]:
    h, w = binary_mask.shape
    labels: NDArray[np.int32] = np.zeros((h, w), dtype=np.int32)
    next_label = 1
    parent: List[int] = [0]

    def neighbors(y: int, x: int) -> Generator[Tuple[int, int], None, None]:
        offs = (
            [(-1, 0), (-1, -1), (-1, 1), (0, -1)]
            if connectivity == 8
            else [(-1, 0), (0, -1)]
        )
        for dy, dx in offs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                yield ny, nx

    for y in range(h):
        for x in range(w):
            if binary_mask[y, x] == 0:
                continue
            neigh_labels = [
                labels[ny, nx] for ny, nx in neighbors(y, x) if labels[ny, nx] != 0
            ]
            if not neigh_labels:
                labels[y, x] = next_label
                parent.append(next_label)
                next_label += 1
            else:
                m = min(neigh_labels)
                labels[y, x] = m
                for nl in neigh_labels:
                    if nl != m:
                        _uf_union(parent, m, nl)

    label_map = {0: 0}
    new_label = 1
    for y in range(h):
        for x in range(w):
            l = labels[y, x]
            if l == 0:
                continue
            root = _uf_find(parent, l)
            if root not in label_map:
                label_map[root] = new_label
                new_label += 1
            labels[y, x] = label_map[root]

    return new_label, labels


def extract_instance_masks(binary_mask: NDArray[np.uint8]) -> List[NDArray[np.uint8]]:
    """Split a binary mask into 8-connected components."""
    _, labels = _connected_components(binary_mask=binary_mask, connectivity=8)
    max_label = int(labels.max(initial=0))
    out: List[NDArray[np.uint8]] = []
    for lid in range(1, max_label + 1):
        inst = (labels == lid).astype(np.uint8)
        if inst.any():
            out.append(inst)
    return out


# --- Contour tracing for polygons (preserves concavities) ---


def _rdp(points: NDArray[np.float32], epsilon: float) -> NDArray[np.float32]:
    if len(points) <= 3 or epsilon <= 0:
        return points

    def _point_line_dist(
        p: NDArray[np.float32], a: NDArray[np.float32], b: NDArray[np.float32]
    ) -> float:
        if np.allclose(a, b):
            return float(np.linalg.norm(p - a))
        # Spelled out: NumPy 2 rejects np.cross on 2-D vectors.
        d, e = b - a, a - p
        return float(abs(d[0] * e[1] - d[1] * e[0]) / np.linalg.norm(d))

    def _rec(pts: NDArray[np.float32]) -> NDArray[np.float32]:
        a, b = pts[0], pts[-1]
        dmax = 0.0
        idx = 0
        for i in range(1, len(pts) - 1):
            d = _point_line_dist(pts[i], a, b)
            if d > dmax:
                idx = i
                dmax = d
        if dmax > epsilon:
            left = _rec(pts[: idx + 1])
            right = _rec(pts[idx:])
            return np.concatenate([left[:-1], right], axis=0)
        return np.stack([a, b], axis=0)

    return _rec(points)


# Walk directions: east, south, west, north, as (dx, dy). Left of d is (d - 1) % 4.
_STEPS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
# For each direction, these are the offsets from a corner (x, y) to the two
# pixels just ahead of it, as (ahead-left, ahead-right).
_AHEAD = [
    ((0, -1), (0, 0)),
    ((0, 0), (-1, 0)),
    ((-1, 0), (-1, -1)),
    ((-1, -1), (0, -1)),
]


def _trace_outline(binary_mask: NDArray[np.uint8]) -> List[Tuple[int, int]]:
    """Walk the outer outline of the component of the topmost-leftmost pixel.

    Returns the pixel corners (x, y) where the walk changes direction, in
    clockwise order on screen. The start corner is first and not repeated.
    """
    occupied_rows = np.any(binary_mask, axis=1)
    if not occupied_rows.any():
        return []
    start_y = int(occupied_rows.argmax())
    start_x = int((binary_mask[start_y] != 0).argmax())
    start = (start_x, start_y)

    # Pixels outside the image are background. Pixel (x, y) is padded[y + 1, x + 1].
    padded = np.pad(binary_mask != 0, pad_width=1)

    def is_mask(x: int, y: int) -> bool:
        return bool(padded[y + 1, x + 1])

    outline = [start]
    x, y = start
    d = 0  # The mask is on the right, so the start corner is entered heading east.
    while True:
        x, y = x + _STEPS[d][0], y + _STEPS[d][1]
        if (x, y) == start:
            return outline
        (lx, ly), (rx, ry) = _AHEAD[d]
        if is_mask(x + lx, y + ly):
            d = (d - 1) % 4
        elif is_mask(x + rx, y + ry):
            continue
        else:
            d = (d + 1) % 4
        outline.append((x, y))


def mask_to_multipolygon(
    binary_mask: NDArray[np.uint8], approx_epsilon: float = 0.0
) -> MultiPolygon:
    """Trace the outline of a mask and return it as a single-part polygon.

    Only the 8-connected component that holds the topmost-leftmost pixel is
    traced. Vertices are pixel corners, so the polygon
    encloses whole pixels. If the mask has several components, split it with
    `extract_instance_masks` first.

    The outline is the outer boundary, so holes are filled in the result.
    Where pixels touch only diagonally, the outline can pass the same corner
    twice, so the ring may touch itself (tools like shapely report such rings
    as invalid).

    Args:
        binary_mask: Mask of shape (height, width). Any non-zero pixel is
            part of the mask.
        approx_epsilon: Tolerance for Ramer-Douglas-Peucker simplification,
            as a fraction of the outline perimeter. 0.0 keeps every corner.

    Returns:
        A MultiPolygon with one part of (x, y) pixel corners, or no parts if
        the mask is empty.
    """
    outline = _trace_outline(binary_mask)
    if not outline:
        return MultiPolygon(polygons=[])

    pts: NDArray[np.float32] = np.array(outline, dtype=np.float32)

    if approx_epsilon > 0.0:
        diffs = np.diff(np.vstack([pts, pts[:1]]), axis=0)
        per = float(np.sqrt((diffs**2).sum(axis=1)).sum())
        simplified = _rdp(points=pts, epsilon=approx_epsilon * max(per, 1.0))
        # Too few points would not be a valid polygon, so keep the full outline.
        if len(simplified) >= 3:
            pts = simplified

    polygon_points = [(float(x), float(y)) for x, y in pts]
    return MultiPolygon(polygons=[polygon_points])


def multipolygon_to_mask(
    multipolygon: MultiPolygon, width: int, height: int
) -> NDArray[np.bool_]:
    """Rasterize a multipolygon to a (height, width) mask.

    Pixel (col, row) covers [col, col+1] x [row, row+1]. It is inside a part if
    its center (col+0.5, row+0.5) is inside the part. A center exactly on an
    edge is outside on a left or top edge and inside on a right or bottom edge,
    as in pycocotools, so parts that share an edge never both claim a pixel.
    Within a part the even-odd rule applies, and the result is the union of
    the parts. Pixels outside the image are dropped.

    Unlike pycocotools, vertices are not rounded to 1/5 px. Where an edge
    passes within about 0.1 px of a pixel center the two can disagree, so an
    object under about 2 px wide can get no pixels here and some in COCO.

    Raises:
        ValueError: If a part has fewer than 3 vertices, or a vertex is NaN,
            infinite or larger than 1e100 in absolute value.
    """
    out: NDArray[np.bool_] = np.zeros((height, width), dtype=bool)
    for polygon in multipolygon.polygons:
        if len(polygon) < 3:
            raise ValueError(
                f"Polygon must contain at least 3 points, got {len(polygon)}."
            )
        points = np.array(polygon, dtype=np.float64)
        # NaN fails this comparison too.
        if not (np.abs(points) <= _VERTEX_LIMIT).all():
            raise ValueError(
                "Polygon vertices must be finite and at most 1e100 in absolute value."
            )
        _fill_part(out=out, points=points)
    return out


# Larger than any image size, small enough for exact int64 conversion.
_COORD_LIMIT = 2.0**50
# Vertices up to this size cannot overflow the edge-crossing computation.
_VERTEX_LIMIT = 1e100


def _first_center_above(v: NDArray[np.float64]) -> NDArray[np.int64]:
    """Return the index of the first pixel whose center is greater than v."""
    # Clip first so huge values do not overflow the int64 cast. Any image is far
    # smaller than the clip bound.
    clipped = np.clip(v, -_COORD_LIMIT, _COORD_LIMIT)
    index: NDArray[np.int64] = np.floor(clipped - 0.5).astype(np.int64) + 1
    return index


def _center_range(lo: float, hi: float, size: int) -> Tuple[int, int]:
    """Return [start, stop) of the pixels whose centers lie in (lo, hi], clipped."""
    start, stop = np.clip(_first_center_above(np.array([lo, hi])), 0, size)
    return int(start), int(stop)


def _fill_part(out: NDArray[np.bool_], points: NDArray[np.float64]) -> None:
    """OR the pixels whose centers are inside one part into out."""
    height, width = out.shape
    xs, ys = points[:, 0], points[:, 1]
    # The part's bounding box in pixels, clipped to the image.
    c_lo, c_hi = _center_range(lo=xs.min(), hi=xs.max(), size=width)
    r_lo, r_hi = _center_range(lo=ys.min(), hi=ys.max(), size=height)
    if c_lo >= c_hi or r_lo >= r_hi:
        return

    # Edges (p[i], p[i+1]), with the closing edge. A vertical edge covers no
    # column center, so drop it.
    x0, y0 = xs, ys
    x1, y1 = np.roll(xs, -1), np.roll(ys, -1)
    keep = x0 != x1
    x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
    # Order each edge by x. Two parts that share an edge in opposite directions
    # then compute the same crossing bit for bit. Parity ignores direction.
    swap = x0 > x1
    x0, x1 = np.where(swap, x1, x0), np.where(swap, x0, x1)
    y0, y1 = np.where(swap, y1, y0), np.where(swap, y0, y1)

    # An edge counts at the columns whose center lies in (x0, x1].
    col_start = np.maximum(_first_center_above(x0), c_lo)
    col_stop = np.minimum(_first_center_above(x1), c_hi)
    counts = np.maximum(col_stop - col_start, 0)

    # One entry per (edge, column) pair: repeat each edge once per column and
    # add 0, 1, 2, ... within each edge to get the column.
    edge = np.repeat(np.arange(len(counts)), counts)
    offset = np.arange(int(counts.sum())) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    col = col_start[edge] + offset

    # Where the edge crosses the column center. It toggles every row whose
    # center is strictly below the crossing. A row of r_hi lands in the spare
    # row of the flips array and toggles nothing.
    cx = col + 0.5
    yc = y0[edge] + (cx - x0[edge]) * (y1[edge] - y0[edge]) / (x1[edge] - x0[edge])
    row = np.clip(_first_center_above(yc), r_lo, r_hi)

    # Count the crossings in each cell. An odd count toggles inside/outside;
    # XOR down each column turns the toggles into the fill. Counting with
    # bincount is faster than np.bitwise_xor.at when there are many crossings.
    box_height, box_width = r_hi - r_lo + 1, c_hi - c_lo
    counts = np.bincount(
        (row - r_lo) * box_width + (col - c_lo),
        minlength=box_height * box_width,
    )
    # The cast wraps modulo 256, which keeps the parity, and avoids a second
    # int64 array.
    flips = counts.astype(np.uint8).reshape(box_height, box_width)
    flips &= 1
    np.bitwise_xor.accumulate(flips, axis=0, out=flips)
    out[r_lo:r_hi, c_lo:c_hi] |= flips[:-1].view(bool)


def mask_to_binary_mask_segmentation(
    binary_mask: NDArray[np.uint8],
) -> BinaryMaskSegmentation:
    ys, xs = np.nonzero(binary_mask)
    if len(xs) == 0:
        bbox = BoundingBox.from_format(
            bbox=[0.0, 0.0, 1.0, 1.0], format=BoundingBoxFormat.XYWH
        )
    else:
        x0 = float(xs.min())
        y0 = float(ys.min())
        x1 = float(xs.max())
        y1 = float(ys.max())
        w = float(x1 - x0 + 1.0)
        h = float(y1 - y0 + 1.0)
        bbox = BoundingBox.from_format(
            bbox=[x0, y0, w, h], format=BoundingBoxFormat.XYWH
        )

    return BinaryMaskSegmentation.from_binary_mask(
        binary_mask=binary_mask.astype(np.int_),
        bounding_box=bbox,
    )


def match_image_mask_pairs(
    image_glob: str,
    mask_glob: str,
    base_path: Path,
    pairing_mode: str = "stem",
) -> List[Tuple[Path, Path]]:
    """Match image files to mask files using a pairing strategy."""
    import re

    image_paths = sorted(base_path.glob(image_glob))
    mask_paths = sorted(base_path.glob(mask_glob))

    if not image_paths:
        raise ValueError(f"No images found matching pattern: {image_glob}")
    if not mask_paths:
        raise ValueError(f"No masks found matching pattern: {mask_glob}")

    pairs: List[Tuple[Path, Path]] = []

    if pairing_mode == "stem":
        mask_dict = {path.stem: path for path in mask_paths}
        for image_path in image_paths:
            if image_path.stem in mask_dict:
                pairs.append((image_path, mask_dict[image_path.stem]))

    elif pairing_mode == "index":
        min_count = min(len(image_paths), len(mask_paths))
        for i in range(min_count):
            pairs.append((image_paths[i], mask_paths[i]))

    elif pairing_mode == "regex":
        id_pattern = re.compile(r"(\d+)")
        image_dict = {}
        for path in image_paths:
            m = id_pattern.search(path.stem)
            if m:
                image_dict[m.group(1)] = path
        mask_dict = {}
        for path in mask_paths:
            m = id_pattern.search(path.stem)
            if m:
                mask_dict[m.group(1)] = path
        for file_id in sorted(image_dict.keys()):
            if file_id in mask_dict:
                pairs.append((image_dict[file_id], mask_dict[file_id]))

    else:
        raise ValueError(f"Invalid pairing mode: {pairing_mode}")

    if not pairs:
        raise ValueError(
            f"No matching image/mask pairs found using pairing mode '{pairing_mode}'"
        )

    return pairs
