# Polygon to mask with the pixel-center rule

Labelformat part of STU-237 (studio:
`lightly-studio/.experimental/superpowers/specs/2026-12-09-stu-237-polygon-segmentation-evaluation-design.md`).

## Why

Studio will evaluate segmentation with polygons by rasterizing each polygon to a mask and
reusing its mask IoU code, as COCOeval does. For its IoUs to be close to COCOeval's, a polygon
must give nearly the same pixels as pycocotools.

Labelformat rasterizes polygons with PIL, in the Pascal VOC semantic writer. PIL also fills
every pixel the edge touches, so its masks are too large, most of all on small objects.
pycocotools fills only pixels whose center is inside. We add a public `multipolygon_to_mask`
that uses the same rule, and the writer calls it.

The new rule exposes two bugs in `mask_to_multipolygon`, which PIL hides today: a conversion from
maskpair to Pascal VOC writes empty or shrunk masks. PR 1 fixes them first.

## Goals

- `multipolygon_to_mask`: a pixel is inside if its center is inside the polygon, with
  pycocotools' rules for edges, self-crossing parts and overlapping parts.
- `mask_to_multipolygon` returns a polygon that `multipolygon_to_mask` turns back into the
  original mask, holes filled. A hole is a background pixel that cannot reach the image border
  through up, down, left and right steps (4-connected background, which matches the
  8-connectivity of the mask).
- The Pascal VOC semantic writer rasterizes polygons with `multipolygon_to_mask`.

## Non-goals

- Pixel-exact agreement with pycocotools (see Known difference).
- Polygon holes. `MultiPolygon` has none, and `mask_to_multipolygon` keeps dropping holes.
- Keeping the old PIL pixels. No parameter, no second function: no known user needs them.
- A pycocotools dependency, at runtime or in dev.
- Faster connected components or other mask utilities.

## Anti-goals

- Code that a reader can understand only with the pycocotools C source. The rule must read as geometry.
- Work per polygon that grows with image width times edges (the parent design rejected a
  version that checked all columns for every edge).

## Constraints

- Python 3.8+.
- numpy and Pillow only at runtime. Labelformat avoids OpenCV on purpose.
- No changelog file: release notes come from PR titles, so behavior changes go in the PR title
  and description.

## Approaches

**Rasterizer rule.**
- *Pixel-center rule (picked).* Reads as geometry, about 25 lines. Differs from pycocotools near
  the outline and on slivers.
- Alternatives considered:
  - Exact port of pycocotools' `rleFrPoly`. It rounds every 1/5 px step along each edge, not only
    the vertices. So the port is opaque without the C code and hard to vectorize (about 40
    lines). And exactness, its main advantage, holds on x86-64 only: on arm64 the compiler fuses
    `ys + s*t` into one multiply-add, so pycocotools itself differs by a pixel at half-pixel ties.
  - PIL, as today: fills border pixels.
  - Depend on pycocotools: compiled, and wheels can be missing for some of Python 3.8 to 3.15.

**Tracer.**
- *Walk along pixel edges (picked).* Follows the outline corner to corner and decides each step
  from the two pixels ahead. Each step is local, so correctness is easy to see. Shorter than
  the current tracer.
- Alternatives considered:
  - Collect all pixel edges with numpy and chain them through a corner → edges lookup. Same
    outline, but the lookup duplicates the mask and costs about 100 bytes per edge as a dict.
  - Patch the current walk to emit each pixel's outer edges and fix its stop rule. Smaller diff,
    but correctness depends on turn order and special cases such as 1 px lines.
  - Push the current outline out by half a pixel: needs special cases exactly where the bug shows
    (1 px lines, single-pixel spikes).
  - OpenCV or scikit-image contours: a new dependency.

## Design

Two PRs, then a version bump PR (as #101), then studio raises its pin.

**Coordinates.** Pixel `(col, row)` covers `[col, col+1] × [row, row+1]`, with its center at
`(col+0.5, row+0.5)`. y points down.

### PR 1: `mask_to_multipolygon` traces pixel edges

**The bugs in the current tracer** (`_trace_outer_contour`, which adds each visited border
pixel `(col, row)` as a vertex):

1. *Doubled outline.* It stops on the second visit to the start pixel, so it lists most
   outlines twice in one part. Under the even-odd rule, the copies cancel to an empty mask.
   Not always doubled: a `^` shape passes the start mid-loop and stops after one loop.
2. *Vertices on pixel corners, not around pixels.* `(col, row)` is the pixel's top-left corner,
   so the polygon is too small on the right and bottom. A 4×4 square comes back 3×3, and a 1 px
   line comes back empty:

   ```
   mask       polygon today              pixel-center rule
   . . . .    (1,1) (2,1) (2,2) (1,2)    . . . .
   . # # .                               . # . .
   . # # .                               . . . .
   . . . .                               . . . .
   ```

**The new tracer** replaces `_trace_outer_contour` and `_find_boundary_pixels`. Input stays a
`(height, width)` bitmask of 0 and 1, with the same signature. Pixels outside the image are background.
A walk's state is a corner `(x, y)` and a direction (east, south, west, north). The mask is
always on the walk's right, so outer outlines run clockwise on screen and holes
counterclockwise.

*Finding the outlines:*

1. With numpy, find every *start corner*: the top-left corner of a mask pixel whose left, upper
   and upper-left neighbors are background. Every 8-connected component's outer outline has
   one start corner, at its topmost, then leftmost, pixel. An empty mask has none and returns
   `MultiPolygon(polygons=[])`.
2. Go through the start corners in row, then column order. Skip those in a *visited* set. Walk
   from the others and add every start corner the walk passes to the set.
3. Keep the outline if the walk's right turns minus left turns is +4 (outer), drop it at −4
   (hole). The walk follows a hole when the hole passes a start corner, for example a 5×5 frame around a 3×3
   hole with an extra mask pixel in the hole's bottom-right corner. Each kept outline is one
   part, in start-corner order.
4. If `approx_epsilon > 0`, simplify each kept outline with RDP, as today. If that leaves fewer
   than 3 vertices (a 2×2 mask with `approx_epsilon=0.3` keeps only `(0,0) (0,2)`), keep the
   unsimplified outline, so the part stays valid for `multipolygon_to_mask` and the writers.
   Today the same input fails in the writer.

*One walk*, from a start corner heading east:

1. Move one unit.
2. Read the two pixels just ahead:

   | heading | ahead-left pixel | ahead-right pixel |
   |---------|------------------|-------------------|
   | east    | `(x, y-1)`       | `(x, y)`          |
   | south   | `(x, y)`         | `(x-1, y)`        |
   | west    | `(x-1, y)`       | `(x-1, y-1)`      |
   | north   | `(x-1, y-1)`     | `(x, y-1)`        |

   Ahead-left is mask → turn left. Else ahead-right is mask → go straight. Else turn right.
3. On a change of direction, add the corner as a vertex. The start corner is one too (north to
   east).
4. Stop back at the start corner. It has only one mask pixel around it, so the walk passes it once.

The left turn keeps pixels that touch only diagonally in one outline. This matches the
8-connectivity of `extract_instance_masks`. Two L shapes touching at two corners:

```
   x: 0   1   2   3
y=0   +---+---+   +
      | #   # |
y=1   +   +---+---+
      | # | . | # |
y=2   +---+---+   +
          | #   # |
y=3   +   +---+---+
```

At `(2,1)`, heading south, the ahead-left pixel `(2,1)` is mask, so the walk turns east. At
`(1,2)`, heading north, it turns west. The outline is
`(0,0) (2,0) (2,1) (3,1) (3,3) (1,3) (1,2) (0,2)`: one part, middle pixel filled like any hole.
A right turn there keeps the middle empty, but splits a thin diagonal line into one part
per pixel, and YOLO joins parts with connecting segments.

**Output.** Vertices are whole-number pixel corners, one per change of direction. A corner can
appear twice where the outline passes a diagonal touch. With the default `approx_epsilon=0`
every edge is horizontal or vertical and the round trip is exact. RDP adds diagonal edges and
gives up exactness.

**Decisions I made:**
- *The tracer keeps every outer outline.* Today it traces only the component that holds the
  topmost-leftmost pixel. Maskpair passes one component at a time, so it still gets one part.
- *An island inside a hole* comes out as its own part: redundant, since the outer outline
  already fills it, but harmless.
- *Start corner and direction are fixed*, so tests can compare exact vertex lists.
- *The RDP fallback* in step 4.

**Effect on users** (in the PR title): maskpair polygons, exported to COCO, YOLO and other formats, grow by
about one pixel at the right and bottom and no longer list the outline twice.

**Tests.** Exact vertex lists for: a single pixel, a 2×2 square, a 1 px line, an L shape, a
`^` shape, two diagonal pixels, a ring with a hole (outer outline only), two separate
components (two parts), the frame whose hole the walk passes (hole dropped), an island in a
hole (two parts), the two L shapes (one outline), a mask touching the image border, an empty
mask, and the 2×2 mask with `approx_epsilon=0.3` (unsimplified outline). Update
`test_simple_rectangle` to an exact vertex list.

### PR 2: `multipolygon_to_mask` and the Pascal VOC writer

```python
def multipolygon_to_mask(
    multipolygon: MultiPolygon, width: int, height: int
) -> NDArray[np.bool_]:
```

In `mask_utils.py`, next to `mask_to_multipolygon`. Returns a `(height, width)` mask.

**The rule.**
- Pixel `(col, row)` is inside a part if its center is inside it.
- A center exactly on an edge is outside on a left or top edge, inside on a right or bottom
  edge, as in pycocotools. Half-pixel vertices are common, and with the opposite rule their
  masks shift by one pixel (IoU 0.39 for a 4×4 square). Parts sharing an edge never both claim
  a pixel, and none is lost. One way to get this: an edge counts for column centers in the
  half-open range `(xmin, xmax]` of its x span and toggles the rows whose center lies strictly
  below its crossing.
- Within a part: even-odd rule, as pycocotools. Matters only for self-crossing outlines.
- Across parts: union, as pycocotools.
- Vertices can be outside the image. Pixels outside the image are dropped.
- A part with fewer than 3 vertices raises `ValueError`, as the writer does today. An empty
  `MultiPolygon` gives an all-false mask.

**Known difference from pycocotools.** pycocotools rounds vertices and every step along an
edge to 1/5 px, so where an edge passes within about 0.1 px of a pixel center the two can
disagree. Objects under about 2 px wide can get no pixels here and one in COCO. Their IoU then
drops from 1 to 0. Accepted (see Approaches).

**Performance.**
- Each edge checks only the pixel columns its x span covers, vectorized across edges: work
  grows with the outline length.
- The function fills each part separately within its bounding box, clipped to the image (for
  example a cumulative sum of its crossing counts along rows, mod 2), and ORs it into the
  output. This keeps even-odd within a part and union across parts. With one shared count, two
  identical parts cancel. Fill work grows with the parts' bounding-box areas.

**Pascal VOC writer.** It calls `multipolygon_to_mask`. We delete `_multipolygon_to_binary_mask`.
Polygon masks shrink by about one border pixel (in the PR title).

**Tests.**
- *Hand-made cases, full expected masks* (not pixel counts, which can match for different
  masks): rectangle, triangle, partly outside the image (including negative coordinates),
  overlapping parts, two identical parts (same as one), parts sharing an edge, self-crossing
  part, half-pixel vertices, diagonal edge through pixel centers, reversed direction, repeated
  vertices, a closed ring (first vertex repeated), a sub-pixel sliver (the known difference),
  fewer than 3 vertices (raises), empty multipolygon. Work out the masks by hand. Write any mask
  taken from pycocotools into the test, so the tests do not need pycocotools.
- *Round trip*, fixed seed: random masks → `mask_to_multipolygon` → `multipolygon_to_mask`
  equals the mask with holes filled (holes found by a 4-neighbor flood fill from the border).
- *Writer:* update the expected mask in
  `test_save__rasterizes_polygon_masks_and_adds_background_class`.
- *One-off pycocotools check*, outside the suite: a script comparing a few hundred random
  polygons (fixed seed) with pycocotools. It reports the mean IoU and the worst cases. Script and
  results go in the PR description.

## Left to the builder

- The rasterizer's vectorization, within the performance bounds above.
