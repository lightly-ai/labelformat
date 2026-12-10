# Polygon to mask with the pixel-center rule: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the `mask_to_multipolygon` tracer with a pixel-edge walk (PR 1), then add a public `multipolygon_to_mask` with the pixel-center rule and use it in the Pascal VOC semantic writer (PR 2).

**Architecture:** Both functions live in `src/labelformat/mask_utils.py`. The tracer walks pixel corners with the mask on its right and emits a vertex at each turn. The rasterizer, per part, toggles a parity array at the first pixel row below each edge crossing at each column center, takes a cumulative sum down the rows mod 2, and ORs the part into the output.

**Tech Stack:** Python 3.8+, numpy, Pillow, pytest, mypy strict. Run everything through `uv run`.

**Spec:** `.superpowers/specs/2026-12-10-multipolygon-to-mask-design.md`

All expected values below were checked against a throwaway prototype of both algorithms. The round trip held for 1194 random components.

## Global Constraints

- Python 3.8+: use `typing.List`/`Tuple`, no `list[...]` in runtime annotations of `mask_utils.py`, no `match`.
- Runtime dependencies: numpy and Pillow only. No OpenCV, scipy or pycocotools in `src/`. Tests can use `cv2` (it is in the dev group), but none of the tests below need it.
- No pycocotools dependency, runtime or dev. The comparison script in Task 3 runs with `uv run --with pycocotools` from outside the repo.
- No changelog file. Behavior changes go in the PR title and description.
- Coordinates: pixel `(col, row)` covers `[col, col+1] × [row, row+1]`. Its center is `(col+0.5, row+0.5)`. y points down.
- Checks before each PR: `make format`, `make static-checks`, `make test`.

## Review Focus

1. **Vertices far outside the image** (for example `(-1e4, -1e4)` in a 4×4 image). Expected: no allocation sized by the polygon. The part's bounding box is clipped to the image first. Test: `test_multipolygon_to_mask__huge_polygon_outside_image` (Task 2).
2. **Float vertices from COCO/YOLO input** (for example `(0.3, 0.7)`, normalized YOLO scaled by width). Expected: the result depends only on centers and edges, with no rounding of vertices. The half-pixel test and the triangle test cover this. Test: `test_multipolygon_to_mask__non_integer_vertices` (Task 2).
3. **A polygon fully outside the image, or an image with zero width or height.** Expected: an all-false mask of shape `(height, width)`, no exception. Test: `test_multipolygon_to_mask__part_fully_outside` (Task 2).
4. **A large maskpair mask (for example 1000×1000 with one big blob).** Expected: the tracer is a Python loop over outline steps only, never over every pixel. Test: `test_mask_to_multipolygon__large_mask_round_trips` (Task 2), a 300×400 filled ellipse that must round-trip.
5. **A mask with values >1 (for example 255 from a PNG).** Expected: any non-zero pixel counts as mask, as the current `np.nonzero` start search implies. The signature stays `NDArray[np.uint8]`, and bool input is not promised. Test: `test_mask_to_multipolygon__nonbinary_values` (Task 1).

## PR Plan

Three stacked PRs. Each one is based on the PR before it and retargets to `main` after that PR merges.

| PR | Branch | Base | Contents | LOC added (est.) | Title (states the behavior change) |
|----|--------|------|----------|---------------------|------------------------------------|
| 0 | `michal-stu-363-multipolygon-to-mask-design` (exists) | `main` | Spec and this plan, no code | 0 | Add design and plan for multipolygon_to_mask |
| 1 | `michal-stu-363-pixel-edge-tracer` | PR 0 | Task 1 | +45 | Fix mask_to_multipolygon: trace pixel edges, polygons grow by 1 px at right and bottom |
| 2 | `michal-stu-363-multipolygon-to-mask` | PR 1 | Tasks 2–3 | +50 | Add multipolygon_to_mask; Pascal VOC polygon masks shrink by one border pixel |

The LOC counts cover `src/` only, docstrings and blank lines included. They come from the prototype.
- PR 1: `_trace_outline` is about 35 lines (the prototype walk is 16 lines before types, the direction table and the docstring). `mask_to_multipolygon` adds about 10 lines for the RDP fallback and the docstring.
- PR 2: `multipolygon_to_mask` is about 50 lines (about 35 of code once vectorized, plus the docstring).

PR 1 stands on its own: it fixes the empty and shrunk maskpair polygons, and maskpair → COCO/YOLO gets better without PR 2. PR 2 depends on PR 1: with the old tracer, maskpair → Pascal VOC would write empty masks once the writer uses the pixel-center rule.

### Task 0: Open PR 0 (spec and plan)

- [ ] **Step 1: Commit the plan on the design branch**

```bash
git switch michal-stu-363-multipolygon-to-mask-design
git add .superpowers/plans/2026-12-10-multipolygon-to-mask.md
git commit -m "Add implementation plan for multipolygon_to_mask"
```

- [ ] **Step 2: Push and open a draft PR against `main`**

The description links STU-363/STU-237 and summarizes the spec's "Why" section.

- [ ] **Step 3: Create the PR 1 branch on top**

```bash
git switch -c michal-stu-363-pixel-edge-tracer
```

---

## PR 1: `mask_to_multipolygon` traces pixel edges

Branch: `michal-stu-363-pixel-edge-tracer`, based on PR 0 (see PR Plan).

### Task 1: Pixel-edge tracer

**Files:**
- Modify: `src/labelformat/mask_utils.py`: delete `_find_boundary_pixels` and `_trace_outer_contour` (lines ~222–269). Add `_trace_outline`. Update `mask_to_multipolygon` (lines ~272–290).
- Test: `tests/unit/test_mask_utils.py`, class `TestMaskToMultipolygon`.

**Interfaces:**
- Produces: `mask_to_multipolygon(binary_mask: NDArray[np.uint8], approx_epsilon: float = 0.0) -> MultiPolygon` (signature unchanged). It returns `MultiPolygon(polygons=[])` for an empty mask, otherwise exactly one part of float `(x, y)` corners.
- Produces (private): `_trace_outline(binary_mask: NDArray[np.uint8]) -> List[Tuple[int, int]]`. Corners in walk order, start corner first, not repeated at the end.

- [ ] **Step 1: Write the failing tests**

Replace `test_simple_rectangle` and add a parametrized test. Masks are rows of 0/1. Expected vertex lists are float tuples:

```python
@pytest.mark.parametrize(
    "mask, expected",
    [
        # single pixel
        ([[0, 0, 0], [0, 1, 0], [0, 0, 0]], [(1, 1), (2, 1), (2, 2), (1, 2)]),
        # 2x2 square (replaces test_simple_rectangle)
        ([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
         [(1, 1), (3, 1), (3, 3), (1, 3)]),
        # 1 px line
        ([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]],
         [(1, 1), (4, 1), (4, 2), (1, 2)]),
        # L shape
        ([[1, 0], [1, 0], [1, 1]],
         [(0, 0), (1, 0), (1, 2), (2, 2), (2, 3), (0, 3)]),
        # ^ shape
        ([[0, 1, 0], [1, 0, 1]],
         [(1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (2, 2), (2, 1), (1, 1),
          (1, 2), (0, 2), (0, 1), (1, 1)]),
        # two diagonal pixels
        ([[1, 0], [0, 1]],
         [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (1, 2), (1, 1), (0, 1)]),
        # ring with a hole: outer outline only
        ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], [(0, 0), (3, 0), (3, 3), (0, 3)]),
        # two components: only the topmost-leftmost one
        ([[1, 0, 0], [0, 0, 1]], [(0, 0), (1, 0), (1, 1), (0, 1)]),
        # two L shapes touching at two corners: one outline
        ([[1, 1, 0], [1, 0, 1], [0, 1, 1]],
         [(0, 0), (2, 0), (2, 1), (3, 1), (3, 3), (1, 3), (1, 2), (0, 2)]),
        # touches the image border
        ([[1, 1], [1, 1]], [(0, 0), (2, 0), (2, 2), (0, 2)]),
    ],
)
def test_mask_to_multipolygon__exact_outline(self, mask, expected) -> None:
    result = mask_to_multipolygon(binary_mask=np.array(mask, dtype=np.uint8))
    assert result.polygons == [[(float(x), float(y)) for x, y in expected]]
```

Also add:
- `test_mask_to_multipolygon__empty_mask`: a 3×3 zero mask gives `MultiPolygon(polygons=[])`.
- `test_mask_to_multipolygon__rdp_fallback_keeps_outline`: `[[1, 1], [1, 1]]` with `approx_epsilon=0.3` gives `[[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]]`. RDP alone would give `(0,0) (0,2)`.
- `test_mask_to_multipolygon__nonbinary_values`: the 2×2-square mask above times 255 gives the same outline as the 0/1 mask.

Type the parametrized test's arguments (`mask: List[List[int]], expected: List[Tuple[int, int]]`) for mypy strict.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/test_mask_utils.py::TestMaskToMultipolygon -v`
Expected: FAIL. The current tracer returns pixel top-left corners, for example `[(1.0, 1.0), (2.0, 1.0), ...]` repeated for the square, and `[]` for the single pixel.

- [ ] **Step 3: Implement `_trace_outline` and update `mask_to_multipolygon`**

`_trace_outline` follows the spec's "The new tracer" and "The walk" sections exactly:
- Start: the topmost, then leftmost, non-zero pixel, found with `np.nonzero` plus `np.lexsort((xs, ys))` as today. The start corner is its top-left corner. Heading east.
- Pixels outside the image are background. Pad the mask with one zero pixel on each side, as `np.pad(binary_mask != 0, 1)`, so lookups need no bounds checks. Shift the indices by 1.
- Each step: move one unit, then read the ahead-left and ahead-right pixels with the spec's table. Turn left / go straight / turn right. Append the corner when the direction changes. Stop when back at the start corner. The start corner is the list's first element.
- Store the directions as an index 0..3 (E, S, W, N). Left is `(d - 1) % 4`, right is `(d + 1) % 4`.

`mask_to_multipolygon`:
- If the outline is empty, return `MultiPolygon(polygons=[])`.
- Keep the existing RDP block (perimeter-scaled epsilon). If RDP leaves fewer than 3 points, use the unsimplified outline.
- Docstring: it traces only the 8-connected component that holds the topmost-leftmost pixel, holes are dropped, vertices are pixel corners, and callers with several components should split with `extract_instance_masks` first.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `uv run pytest tests/unit/test_mask_utils.py -v`
Expected: all PASS.

- [ ] **Step 5: Run the full suite and static checks**

Run: `make format && make static-checks && make test`
Expected: all green. The maskpair integration tests (`tests/integration/test_maskpair_integration.py`, `test_maskpair_cli.py`) must still pass. If one asserts a polygon count or coordinates that changed, update it to the new outline and give the reason in the commit message.

- [ ] **Step 6: Commit**

```bash
git add src/labelformat/mask_utils.py tests/unit/test_mask_utils.py
git commit -m "Trace pixel edges in mask_to_multipolygon"
```

Then push and open PR 1 (draft, base `michal-stu-363-multipolygon-to-mask-design`). The description states the user-visible effect from the spec's "Effect on users".

---

## PR 2: `multipolygon_to_mask` and the Pascal VOC writer

Branch: `michal-stu-363-multipolygon-to-mask`, based on PR 1 (see PR Plan). Create it with `git switch -c michal-stu-363-multipolygon-to-mask` from the PR 1 branch.

### Task 2: `multipolygon_to_mask`

**Files:**
- Modify: `src/labelformat/mask_utils.py`: add `multipolygon_to_mask` right after `mask_to_multipolygon`.
- Test: `tests/unit/test_mask_utils.py`, new class `TestMultipolygonToMask`.

**Interfaces:**
- Produces: `multipolygon_to_mask(multipolygon: MultiPolygon, width: int, height: int) -> NDArray[np.bool_]`, with shape `(height, width)`. Raises `ValueError(f"Polygon must contain at least 3 points, got {n}.")` for a part with fewer than 3 vertices (the same message as the writer's today).

- [ ] **Step 1: Write the failing tests**

One parametrized test, `test_multipolygon_to_mask__expected_mask(polygons, width, height, expected)`. It asserts `np.array_equal(multipolygon_to_mask(MultiPolygon(polygons=polygons), width=width, height=height), np.array(expected, dtype=bool))` and checks the dtype is `np.bool_`. Give each case a pytest `id`:

| id | polygons | w×h | expected rows |
|----|----------|-----|---------------|
| rectangle | `[[(1,1),(4,1),(4,3),(1,3)]]` | 5×4 | `00000 / 01110 / 01110 / 00000` |
| triangle | `[[(0,0),(4,0),(0,4)]]` | 4×4 | `1111 / 1110 / 1100 / 1000` |
| partly_outside_negative | `[[(-2,-1),(2,-1),(2,2),(-2,2)]]` | 4×3 | `1100 / 1100 / 0000` |
| overlapping_parts | `[[(0,0),(3,0),(3,2),(0,2)], [(1,1),(4,1),(4,3),(1,3)]]` | 4×3 | `1110 / 1111 / 0111` |
| identical_parts | square `[(1,1),(3,1),(3,3),(1,3)]` twice | 4×4 | `0000 / 0110 / 0110 / 0000` |
| shared_edge | `[[(0,0),(2,0),(2,2),(0,2)], [(2,0),(4,0),(4,2),(2,2)]]` | 4×2 | `1111 / 1111` |
| self_crossing | `[[(0,0),(4,4),(4,0),(0,4)]]` | 4×4 | `0000 / 1001 / 1111 / 1001` |
| half_pixel_vertices | `[[(0.5,0.5),(2.5,0.5),(2.5,2.5),(0.5,2.5)]]` | 4×4 | `0000 / 0110 / 0110 / 0000` |
| diagonal_through_centers | `[[(0.5,0.5),(3.5,3.5),(0.5,3.5)]]` | 4×4 | `0000 / 0000 / 0100 / 0110` |
| reversed | rectangle's vertices reversed | 5×4 | same as rectangle |
| repeated_vertices | `[[(1,1),(1,1),(4,1),(4,3),(4,3),(1,3)]]` | 5×4 | same as rectangle |
| closed_ring | `[[(1,1),(4,1),(4,3),(1,3),(1,1)]]` | 5×4 | same as rectangle |
| subpixel_sliver | `[[(1.2,0),(1.4,0),(1.4,3),(1.2,3)]]` | 3×3 | all zero (the known difference: pycocotools gives pixels here) |
| empty | `[]` | 3×2 | all zero |

Also add:
- `test_multipolygon_to_mask__fewer_than_3_vertices_raises`: `[[(0,0),(1,1)]]` raises `ValueError` matching `"at least 3 points"`.
- `test_multipolygon_to_mask__part_fully_outside`: `[[(10,10),(12,10),(12,12)]]` in 4×3 gives all false. Also the rectangle `[[(1,1),(4,1),(4,3),(1,3)]]` gives an empty mask of shape `(0, 0)` for `width=0, height=0`, `(3, 0)` for `width=0, height=3` and `(0, 4)` for `width=4, height=0`.
- `test_multipolygon_to_mask__huge_polygon_outside_image`: `[[(-1e4,-1e4),(1e4,-1e4),(1e4,1e4),(-1e4,1e4)]]` in 4×3 gives all true.
- `test_multipolygon_to_mask__non_integer_vertices`: `[[(0.3,0.7),(2.6,0.7),(2.6,2.4),(0.3,2.4)]]` in 3×3. All three column centers are inside (0.3 < 0.5, 2.5 ≤ 2.6). Only row 1 is inside: center 0.5 < 0.7 and center 2.5 > 2.4. So the rows are `000 / 111 / 000`.

- [ ] **Step 2: Run the tests to make sure they fail**

Run: `uv run pytest tests/unit/test_mask_utils.py::TestMultipolygonToMask -v`
Expected: FAIL with `ImportError: cannot import name 'multipolygon_to_mask'`.

- [ ] **Step 3: Implement `multipolygon_to_mask`**

Per part (after the `< 3` check):
1. Edges are `(p[i], p[i+1])` with the closing edge. Drop edges with `x0 == x1`: their half-open x span is empty.
2. Clip the part's bounding box to the image: columns `[c_lo, c_hi)`, the columns whose centers lie in the part's x range, and rows `[r_lo, r_hi)` in the same way. Skip the part if either range is empty. The parity array has shape `(r_hi - r_lo + 1, c_hi - c_lo)`, with one spare row. Measured: clipping the rows too is 1.3–2.5× faster than using all image rows, and the gain is largest on small objects.
3. For each edge, the columns are those whose center `cx = col + 0.5` lies in `(xmin, xmax]`: `col` from `floor(xmin - 0.5) + 1` to `floor(xmax - 0.5)`, clipped to the image columns. At each such column the crossing is `yc = y0 + (cx - x0) * (y1 - y0) / (x1 - x0)`. The first toggled row is `floor(yc - 0.5) + 1` (center strictly below the crossing), clipped to `[r_lo, r_hi]`. A clipped value of `r_lo` toggles from the top of the box, which matches a crossing above it. A value of `r_hi` lands in the spare row and toggles nothing inside the box.
4. Vectorize across edges. This is required for speed: a Python loop over edges was measured at 2–5× slower. Compute the per-edge column counts, then `np.repeat` the edge data and use an arange offset per edge to build flat `(row, col)` arrays. Count them with `np.bincount((row - r_lo) * box_width + (col - c_lo), minlength=parity.size)`, reshaped to the parity shape. The indices must be local to the box: image-space indices overflow the parity array. That is faster than `np.add.at`. Work is proportional to the number of (edge, column) pairs. Put a short comment over the repeat/offset block that says what it builds.
5. `inside = np.cumsum(parity, axis=0)[:-1] % 2 == 1`. OR it into `out[r_lo:r_hi, c_lo:c_hi]`.

Docstring: the pixel-center rule, the edge tie rule (outside on left and top edges, inside on right and bottom), even-odd within a part, union across parts, and the known difference from pycocotools on sub-2 px slivers.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `uv run pytest tests/unit/test_mask_utils.py::TestMultipolygonToMask -v`
Expected: all PASS.

- [ ] **Step 5: Write the round-trip tests**

These need both functions, so they live here and not in Task 1.
- Helper `_fill_holes(mask: NDArray[np.bool_]) -> NDArray[np.bool_]`: a BFS from every border background pixel through 4-neighbor background pixels. It returns `mask | ~reached`. Use plain Python or numpy, no scipy.
- `test_mask_to_multipolygon__round_trip`: `rng = np.random.default_rng(0)`, 200 masks of shape 12×15 with `(rng.random(...) < 0.45).astype(np.uint8)`. For each component from `extract_instance_masks`: `multipolygon_to_mask(mask_to_multipolygon(c), width=15, height=12)` equals `_fill_holes(c != 0)`.
- `test_mask_to_multipolygon__large_mask_round_trips`: a filled ellipse in a 300×400 mask (`(((yy-150)/120)**2 + ((xx-200)/170)**2 <= 1).astype(np.uint8)`) round-trips exactly. Both tests convert to uint8, because the functions are typed `NDArray[np.uint8]` and mypy strict rejects bool arrays.

- [ ] **Step 6: Run them**

Run: `uv run pytest tests/unit/test_mask_utils.py -k round_trip -v`
Expected: PASS. It held for all 1194 components in the prototype. A failure here is a real bug in Task 1 or in this task. Debug it, don't loosen the test.

- [ ] **Step 7: Commit**

```bash
git add src/labelformat/mask_utils.py tests/unit/test_mask_utils.py
git commit -m "Add multipolygon_to_mask with the pixel-center rule"
```

### Task 3: Pascal VOC writer uses `multipolygon_to_mask`, and the pycocotools check

**Files:**
- Modify: `src/labelformat/formats/semantic_segmentation/pascalvoc.py`: call `multipolygon_to_mask` at line ~301. Delete `_multipolygon_to_binary_mask` (lines ~318–329) and any `ImageDraw` import that is no longer used.
- Test: `tests/unit/formats/semantic_segmentation/test_pascalvoc.py:358-367`.
- Scratch (not committed): `<scratchpad>/compare_pycocotools.py`.

**Interfaces:**
- Consumes: `multipolygon_to_mask(multipolygon, width, height) -> NDArray[np.bool_]`. The caller already does `binary_mask > 0` and a shape check, and both work on bool.
- mypy: in `_segmentation_to_binary_mask`, the BinaryMaskSegmentation branch assigns a uint8 array to `binary_mask`, so a bool polygon branch fails `[assignment]`. Make both branches bool: `binary_mask = segmentation.get_binary_mask() > 0` for RLE, `multipolygon_to_mask(...)` for polygons. Then return `binary_mask` without the `> 0`.

- [ ] **Step 1: Update the expected mask (failing test)**

In `test_save__rasterizes_polygon_masks_and_adds_background_class`, the car square `(1,1)–(3,3)` and the person square `(2,2)–(4,4)` (the person is written last):

```python
expected_mask = np.array(
    [
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0],
        [0, 1, 2, 2, 0, 0],
        [0, 0, 2, 2, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ],
    dtype=np.int_,
)
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `uv run pytest tests/unit/formats/semantic_segmentation/test_pascalvoc.py -v`
Expected: the one test FAILS (PIL still fills the border pixels).

- [ ] **Step 3: Switch the writer to `multipolygon_to_mask`**

- [ ] **Step 4: Run the full suite and static checks**

Run: `make format && make static-checks && make test`
Expected: all green. Check `grep -rn "_multipolygon_to_binary_mask\|ImageDraw" src tests`: no references to the deleted helper remain.

- [ ] **Step 5: Commit**

```bash
git add src/labelformat/formats/semantic_segmentation/pascalvoc.py tests/unit/formats/semantic_segmentation/test_pascalvoc.py
git commit -m "Rasterize Pascal VOC polygons with multipolygon_to_mask"
```

- [ ] **Step 6: One-off pycocotools comparison (outside the suite)**

Script in the scratchpad, run with `uv run --project /Users/michal/repos/labelformat --with pycocotools python -I <script>`. Do not use `PYTHONPATH`, because `-I` ignores it. The script prints `labelformat.mask_utils.__file__` first, to show that it uses the branch's code. Use a fixed seed (`default_rng(0)`) and 300 random polygons in a 64×64 image: 3–12 vertices, float coordinates in `[-4, 68]`, sorted by angle around a random center so most are simple, plus about 20% unsorted (self-crossing). For each polygon, compare `multipolygon_to_mask` with `pycocotools.mask.decode(frPyObjects([flat], 64, 64))` and compute the IoU. Treat two empty masks as IoU 1. Report the mean IoU, the count of exact matches, and the 5 worst cases (vertices and pixel counts). Also report the mean time per polygon for `multipolygon_to_mask` and for pycocotools' `frPyObjects` + `decode`, on 640×480 images. Evaluation runs this per prediction, so the speed belongs in the PR description too. Note the machine architecture (the spec: arm64 pycocotools itself differs at half-pixel ties). Put the script and output in PR 2's description. Do not commit them.

Then push and open PR 2 (draft, base `michal-stu-363-pixel-edge-tracer`). The description states that Pascal VOC polygon masks shrink by about one border pixel.

---

## After both PRs merge

The version bump PR (as #101), then studio raises its labelformat pin. Neither is in this plan.
