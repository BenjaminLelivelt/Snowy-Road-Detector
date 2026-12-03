# Shadow or Object? Shadow-Edge Removal for Lane Detection on Snowy Roads

CS 566 (Fall 2026) final project, **Seunghoon Lee and Benjamin Lelivelt**.
Presentation video: **[link: add after upload]** · Code: this repository · Mid-term report: Oct 29

On a sunny winter road, low sun on white snow casts long, sharp, blue shadows of trees,
fences and railings. A lane detector fits straight lines to image edges, so it follows
those shadows instead of the road. We built a **training-free** method, using only
material from this course, that labels every edge in a photo as a **shadow edge** or an
**object edge**, and we used it to clean the edge map in front of a **road-edge finder
for snowy roads**.

## Final results at a glance

| | Baseline | Ours |
|---|---|---|
| **Shadow edges, ISTD test (540 photos, real labels)**: F1 | 0.38 (color-only) | **0.66** (blue shift + blur + contour vote) |
| Real object edges wrongly removed | 18.7% | **5.0%** |
| Per-image F1, median over 539 photos | 0.42 | **0.72** (better on 85% of photos) |
| Hough lines lying on shadow borders | 1,787 (raw Canny) | **181** (-90%) |
| **Snow stress test** (574 hand-labeled edge pixels on 30 snow photos): shadow-edge F1 | 0.16 (color-only) | **0.53** (better than every single cue) |
| Real object edges wrongly removed, snow | 30% | **8%** |
| **Road edges, 7 held-out snowy-road photos** (never used for tuning): found within 5% / 10% / 15% of image width | 0 / 2 / 3 of 13 (classic Hough lane finder) | **4 / 7 / 8 of 13** (our road model) |
| Median road-edge error, held-out photos | 100% of width (classic: mostly misses) | **7.6%** of width |
| Road edges, 10 development photos (settings tuned here) | 1 / 3 / 4 of 20 | 7 / 9 / 13 of 20 |

![Precision-recall and per-image F1](results/figures/pr_curves.png)

![Snow stress test](results/figures/snow_edge_f1.png)

![Road edges on held-out snowy roads](results/figures/lane_bars_test.png)

**Honest summary.** Step 2 (shadow-edge removal) works well and is measured on a large,
independently labeled dataset, and it holds up on snow, the proposal's stress test: on
hand-labeled snow edges, combining the two cues beats every single cue, as the proposal
predicted (contour voting, the proposal's other bet, adds nothing on snow). Step 3 (road edges) is a working prototype: on held-out
snowy-road photos, our road model clearly beats the classic lane recipe (median error 7.6%
vs. mostly missing), but it still finds only about a third to a half of the road edges
exactly. **Removing shadow edges did not measurably help step 3** once each version had its
own tuned settings (§3b): it fixes some photos and hurts others. The road photos are few
(10 + 7) and labeled by us.

---

## 0. The three steps

1. **Photo -> edges** (Gaussian + Canny).
2. **Remove shadow edges.** Label each edge pixel shadow or object with two physics cues
   (the shadow side is darker *and bluer*; a shadow border is *blurred*), then a vote per
   contour. Measured on ISTD (§3).
3. **Road edges on snowy roads.** Fit a road model (vanishing point + two road-edge rays +
   a uniform road surface) to the edges. Tuned on 10 snowy-road photos, tested on 7 others
   (§3b).

### What changed since the proposal and the mid-term

- **Proposal -> mid-term:** both proposed cues failed when measured. "Same color on both
  sides of a shadow" is backwards outdoors (the shadow side turns blue), and "wide edge"
  barely separates the classes (AUC 0.55). We replaced them with a blue-shift test and a
  multi-scale blur estimate.
- **Mid-term -> final:**
  - Built step 3. The mid-term showed that a plain lane finder (Hough on every edge)
    does not work on snowy roads: snow covers the paint, and fences, branches and shadows
    give the strongest lines. We replaced "every straight line" with a **road model**
    (vanishing point + road-edge rays + road-surface uniformity) on **coarse-scale
    edges** (sigma 2.5), where snow grain and twigs disappear and road borders remain.
  - Marked reference road edges on 10 development photos and on 7 **held-out** photos
    (traced before any tuning), and measured a 2 x 2 comparison (classic vs. road model,
    with vs. without shadow removal).
  - Tuned the road model with a grid search (432 settings) on the development photos only,
    separately for each edge map, with a leave-one-out check; then scored the held-out
    photos once.
  - Precision-recall curves and per-image F1 spread for step 2 on all of ISTD test.

### What we did not get to (from the mid-term plan)

- **Hand-correcting the 30 snow shadow masks pixel by pixel.** Instead, the snow stress test
  (§3) uses hand labels on 720 random edge pixels, which matches the proposal's wording
  ("hand-label shadow and object edges") and does not depend on the draft masks.
- **Our own campus photos.** There has been no sunny snow scene to photograph yet; all
  snow photos are CC-licensed Wikimedia Commons images (`data/CREDITS.md`).
- Scale-adaptive Canny for step 2, an overcast (gray-shadow) fallback, and a region-level
  test for sharp nearby shadows. The coarse-scale edges in step 3 partly cover the first.
- Grouping straight shadow edges with the Hough transform (proposal, step 4) was built and
  tested (`full_hough`), but it gives no gain (ISTD train 0.595 vs. 0.596, ISTD test 0.658 vs.
  0.657, snow 0.52 vs. 0.53), so it is not part of the final method.

---

## 1. What is done

| Item | Status | Where |
|---|---|---|
| Public shadow data | ISTD test (540) + every 10th training image (133) | `data/ISTD/` (not in git, see §7) |
| Snow photos | 30 CC-licensed snow scenes, 13 of them roads or paths | `data/snow_web/`, `data/CREDITS.md` |
| Snow shadow labels | **Hand labels on 720 random edge pixels** (snow stress test); pixel masks are still automatic drafts | `data/snow_edge_labels/`, `snow_edge_eval.py`, `tools/show_edge_labels.py`; drafts: `tools/draft_snow_masks.py` |
| Baseline: Gaussian + Canny, color-only test | Done | `shadow/edges.py`, method `color` |
| Cue 1: blue shift across the edge | Done (redesigned from the proposal) | `color_cue`, method `blue` |
| Cue 2: multi-scale blur | Done (redesigned from the proposal) | `multiscale_blur_cue`, method `msblur` |
| Contour-level voting | Done; small gain on ISTD, none on snow | `contour_vote` |
| Straight-line (Hough) grouping of shadow edges | Done; no gain, not used | `hough_vote`, method `full_hough`, `tune_hough.py` |
| Threshold tuning on a training split | Done | `tune.py` -> `results/params.json` |
| Evaluation, ablations, PR curves, per-image spread | Done on ISTD test | `eval.py`, `pr_curves.py` |
| **Step 3: road model on snowy roads** | **Done (prototype)** | `shadow/lanes.py`, `lane_eval.py`, `tune_lanes.py` |
| **Reference road edges** | 10 development photos (3 more skipped: no visible road edge) + 7 held-out test photos | `data/road_edges.json`, `data/road_edges_test.json`, `data/road_test/` |
| Qualitative figures incl. failure cases | Done | `results/figures/`, `results/lanes_final/` |

---

## 2. Pipeline and how it maps to the course

Every step uses material from the lectures so far. No learned model: four thresholds
plus one direction vector, all picked on the training split only.

| Step | Course topic | What we do | Code |
|---|---|---|---|
| 0. Working scale | Image formation & sensing | Resize every photo to 640 px on the long side so pixel widths (penumbra size) mean the same thing on every image | `classify.resize_to_work` |
| 1. Smoothing | Image filtering (convolution, Gaussian) | Gaussian blur, sigma 1.4, to suppress noise | `edges.detect_edges` |
| 2. Edges | Edge detection (gradients, Sobel, Canny) | Canny (40/100) for thin, linked edges; Sobel gives the gradient direction at each edge pixel, which tells us which side is dark and which is bright | `edges.detect_edges` |
| 3. Brightness test | Image formation: intensity = reflectance x illumination | A shadow only lowers illumination, so the dark side must be clearly darker (ratio < 0.8) | `cues.color_cue` |
| 4. Color test | Image formation, color / chromaticity | Shadowed ground is lit only by blue skylight, so across a shadow edge the log-chromaticity moves along one fixed sun->sky direction (Finlayson et al.). We test for that shift | `cues.color_cue`, `classify.SHADOW_DIR` |
| 5. Sharpness test | Filtering at several scales, Fourier view (blur = low-pass) | A blurred step loses gradient strength more slowly when smoothed again. From the gradient at sigma 1 and sigma 3 we solve for the edge's own blur width; soft penumbras give a large width | `cues.multiscale_blur_cue` |
| 6. Contour voting | Boundary detection, linking edges into contours | Link edge pixels into 8-connected curves, cut them at junctions, and let each curve take a majority vote | `classify.contour_vote` |
| 7. Downstream demo | Hough transform (HW2) | Line detection on the raw vs. cleaned edge map; count lines on shadow borders | `evaluate.hough_lines` |
| 8. Coarse edges for the road | Filtering at several scales, edge detection | Canny at sigma 2.5 (tuned) with thresholds from the image's own gradient statistics (90th percentile); each coarse edge pixel takes the majority step-2 label within 3 px, and shadow ones are dropped | `lanes.coarse_edges`, `lanes.transfer_shadow_labels` |
| 9. Vanishing point | Hough transform (voting), image formation (perspective) | Every Hough segment votes for the grid points it points at; road edges, tire tracks and path sides meet at one point. Top-5 candidates kept | `lanes.vanishing_point` |
| 10. Road model | Boundary detection, segmentation (region uniformity), RANSAC-style model fitting | For each candidate point, try every pair of rays (1 degree steps). Score = edge support along each ray (edge pixels with gradient perpendicular to it) + w_con x color contrast across each ray - w_reg x color spread of the road surface between the rays (weights tuned, see §3b). The area between the rays must contain the bottom-centre of the photo (the camera is on the road) | `lanes.road_model` |

The blur formula: a step blurred by width s, smoothed by a Gaussian of std sigma, has
peak gradient proportional to 1/sqrt(s^2 + sigma^2). With r = G(sigma2)/G(sigma1):

    s = sqrt((r^2 * sigma2^2 - sigma1^2) / (1 - r^2))

The road model in one line: a road seen in perspective is a wedge, two straight edges
meeting at a vanishing point, filled with a uniform surface. Fences, branches and
shadows give strong lines, but they do not form such a wedge around the camera.

---

## 3. Results

### Why we changed the proposal's cues

Each cue measured on 2.75 M training edge pixels (red = shadow border, blue = other edges):

![Cue distributions](results/figures/cue_histograms.png)

- **"Same chromaticity = shadow" is backwards outdoors.** Shadow borders show *larger*
  chromaticity changes than other edges, because the shadow side turns bluer. Testing
  for the blue shift instead gives AUC 0.81.
- **The 10-90% transition width barely separates the classes (AUC 0.55).** The
  multi-scale blur estimate is the best single cue (AUC 0.85).

### ISTD test set (540 images, real ground truth)

| Method | Precision | Recall | F1 | Object edges wrongly removed | Hough lines | Lines on shadow borders |
|---|---|---|---|---|---|---|
| `canny` (keep all) | - | - | - | 0% | 22,611 | 1,787 |
| `color` (baseline) | 0.28 | 0.58 | 0.38 | 18.7% | 12,597 | 513 |
| `width` (proposal cue) | 0.32 | 0.59 | 0.42 | 15.7% | 13,247 | 417 |
| `blue` | 0.62 | 0.65 | 0.64 | 5.0% | 19,548 | 267 |
| `msblur` | 0.52 | 0.60 | 0.56 | 7.1% | 18,668 | 219 |
| `full` | 0.62 | 0.69 | 0.65 | 5.4% | 19,260 | 158 |
| `full_vote` | 0.63 | 0.69 | **0.66** | 5.0% | 19,324 | 181 |
| `full_hough` (+ straight-line grouping, not used) | 0.64 | 0.68 | 0.66 | 4.9% | 19,484 | 212 |

Scored per Canny edge pixel; a shadow edge = within 3 px of the shadow-mask border.
Each method uses its own best thresholds from the training split.

Green = kept as object edge, red = labeled shadow. Rows: test images at the 90th, 75th
and 50th percentile of per-image F1, then a failure case (a painted mural whose dark
blue regions look like bluish shadows):

![ISTD examples](results/figures/istd_qualitative.jpg)

### Hough demo

Left: lines found on raw Canny edges (red = lines on the shadow border). Right: after
removing our shadow edges.

![Hough demo](results/figures/hough_demo.jpg)

### Precision-recall and per-image spread (ISTD test, `pr_curves.py`)

Each method's main threshold is swept while its brightness test stays at the tuned value.
Best F1 anywhere on each curve: color-only 0.39, width 0.42, multi-scale blur 0.56,
blue shift 0.64, **blue shift + blur 0.65**. Our tuned operating point (chosen on the
training split only) sits at the best point of its curve, so the thresholds were not
overfit. Per image, ours beats the color-only baseline on **85%** of the 539 test photos
that contain a shadow edge (median F1 0.42 -> 0.72); the spread is wide in both, and
photos with dark blue or dark painted surfaces stay hard (the mural failure case below).

![PR curves](results/figures/pr_curves.png)

### Snow stress test: hand-labeled edges (`snow_edge_eval.py`)

The proposal called snow "a deliberate stress test" for its claim that two independent
cues, decided per contour, beat any single cue. The draft snow masks cannot test that
claim: they were made with a blue-shift rule, the same idea as our blue cue. So we
hand-labeled edges instead, as the proposal planned:

- **Sample:** 24 Canny edge pixels per snow photo, drawn uniformly at random (seed 566, at
  least 25 px apart), 720 in all. Random sampling does not favour any method.
- **Labels:** each point judged by eye on a zoomed crop, before any method was scored on
  it: **S** = border of a cast shadow (164), **O** = object, material, texture or shading
  edge (410), **U** = cannot tell (146, not scored). Review them with
  `python tools/show_edge_labels.py`; labels are in `data/snow_edge_labels/labels.json`.
- **Score:** each method's label at those pixels, with all thresholds exactly as tuned on
  ISTD training images (nothing was tuned on snow). 95% intervals: bootstrap over photos.

| Method | Precision | Recall | **F1** [95% interval] | Object edges wrongly removed |
|---|---|---|---|---|
| Plain Canny (keeps every edge) | - | 0.00 | 0.00 | 0% |
| Color-only (baseline) | 0.17 | 0.15 | 0.16 [0.07-0.25] | 30% |
| Edge width (proposal cue) | 0.24 | 0.21 | 0.23 [0.12-0.34] | 27% |
| Blue shift only | 0.57 | 0.38 | 0.46 [0.34-0.57] | 12% |
| Multi-scale blur only | 0.43 | 0.31 | 0.36 [0.26-0.45] | 16% |
| Blue shift + blur | 0.66 | 0.46 | 0.54 [0.43-0.64] | 9% |
| **Blue shift + blur + contour vote (ours)** | 0.67 | 0.43 | **0.53** [0.42-0.62] | **8%** |
| ... + straight-line (Hough) grouping | 0.67 | 0.43 | 0.52 [0.41-0.61] | 8% |
| Draft masks (blue-shift rule), for reference | 0.68 | 0.45 | 0.54 [0.41-0.64] | 8% |

![Snow stress test](results/figures/snow_edge_f1.png)

What this says about the proposal's claim (paired bootstrap over photos, `results/snow_edges/comparisons.csv`):

- **Combining two cues beats any single cue: confirmed.** Ours vs. color-only +0.37 F1
  [+0.28, +0.45]; vs. blur only +0.17 [+0.09, +0.25]; vs. width +0.30 [+0.21, +0.39]; vs.
  blue shift only +0.07 [-0.02, +0.17], better in 93% of resamples (likely, not certain).
- **Deciding per contour helps: not confirmed on snow** (-0.015 [-0.05, +0.02]). On snow,
  contours run through snow grain and branches, so a vote mixes shadow and texture pixels.
- **The color-only baseline collapses on snow** (F1 0.16, removes 30% of real edges), which
  is exactly the failure on white surfaces the proposal predicted.
- **Recall is the weak side:** ours finds 43% of the labeled shadow borders. Soft, mottled
  tree shadows on snow are the misses (snow_10, snow_16, snow_20).
- **The draft masks agree with the hand labels about as well as our method does** (F1
  0.54), so the old draft-label snow numbers were not badly off, but they could not show it.

### Snow photos (30 images, DRAFT labels; superseded by the stress test above)

Same thresholds as ISTD, no re-tuning. F1: color baseline 0.24, blue 0.44, full 0.45,
full + vote 0.45. These labels are auto-generated drafts, so treat the numbers as
preliminary.

![Snow examples](results/figures/snow_qualitative.jpg)

### Problems we hit

- **OpenCV crash on real photos.** `cv2.remap` refuses maps longer than 32,767 px, and a
  real photo has more edge pixels than that. Fixed by laying the samples out as a 2-D grid.
- **Snow texture.** Canny fires on snow grain and branches, which dilutes precision.
- **Dark clothing on snow.** Where a shadow touches a person, the vote can spread red
  onto the body outline.
- **Faint, wide shadows** often produce no Canny edge at all.
- **Contour voting adds little** (+0.004 F1). Cutting at junctions matters, though:
  without the cut, F1 drops to 0.56 on the training split.

---

## 3b. Step 3 results: road edges on snowy roads (`lane_eval.py`, `tune_lanes.py`)

**Data.** Most snowy roads have no visible paint, so we score **road edges**, the lane
evidence that remains in snow. We marked the left and right road edge as straight lines,
by eye on a 40-px grid (about +-15 px):

- **Development set:** 10 of the 13 road photos from our snow set (`data/road_edges.json`;
  3 show no visible road edge and are skipped). Settings were chosen on these.
- **Held-out test set:** 7 more snowy-road photos from Wikimedia Commons, 2 of them Madison
  streets (`data/road_edges_test.json`, `data/road_test/`). Their edges were traced
  **before** any tuning, and they were scored once, after the settings were fixed.
  13 edges: one edge is slush and not traceable; one photo (test_102) was taken from the
  sidewalk, so the camera is not on the road; one (test_157) is overcast.

**Score.** For each predicted edge: the mean horizontal distance to the reference edge over
the near road (from a quarter of the way below the vanishing point to the bottom of the
photo), as a fraction of image width. A missing edge counts as 100%.

**Four variants:** classic lane finder (Hough in the lower 55%, split by slope, average each
side; the recipe of the CS 639 "Road Lane Detection" project) vs. our road model, each on
raw edges and with shadow edges removed.

**Tuning.** `tune_lanes.py` tries 432 settings (edge scale, which part of the photo votes for
the vanishing point, weights of the color-contrast and road-uniformity terms, a filter for
cluttered tree areas, a bonus for low segments) on the development photos only, separately
for raw and shadow-removed edges, so neither gets an unfair advantage. A leave-one-out check
(tune on 9 photos, score the 10th) estimates how well the tuning carries over.

**Held-out test (7 photos, 13 edges): the number to trust**

| Variant | Found (< 5% of width) | < 10% | < 15% | Median error | Median vanishing-point error |
|---|---|---|---|---|---|
| Classic Hough, raw edges | 0 / 13 | 2 | 3 | 100% | - |
| Classic Hough, shadows removed | 0 / 13 | 2 | 3 | 100% | - |
| **Road model, raw edges** | **4 / 13** | **7** | **8** | **7.6%** | 13% |
| Road model, shadows removed | 2 / 13 | 6 | 8 | 10.5% | 11% |

**Development photos (10 photos, 20 edges)**

| Variant | Found < 5% | < 10% | < 15% | Median error | Leave-one-out (< 5 / 10 / 15%) |
|---|---|---|---|---|---|
| Classic Hough, raw edges | 1 / 20 | 3 | 4 | 24% | - |
| Classic Hough, shadows removed | 0 / 20 | 2 | 3 | 69% | - |
| Road model, raw edges | 7 / 20 | 9 | 13 | 10% | 6 / 8 / 11 |
| Road model, shadows removed | 5 / 20 | 10 | 11 | 10% | 5 / 10 / 11 |
| *Before tuning (mid-way version):* raw / shadows removed | 3 / 6 | 5 / 8 | | 30% / 15% | |

![Road edges on held-out photos](results/figures/lanes_test.jpg)

Each row: reference edges (white) | classic Hough, raw | road model, raw | road model,
shadows removed. Green = edge found (< 5%), red = missed, magenta dot = vanishing point,
orange = Hough segments.

**What the results say**

- **The road model is the real gain.** On photos it never saw, the classic lane recipe finds
  no edge within 5% and mostly misses entirely; the road model finds about a third exactly,
  and most within 10-15%. test_032 is the clean case: both edges found on a road it was
  never tuned on.
- **Shadow removal does not measurably help step 3.** Before tuning it looked like it doubled
  the edges found; once each version had its own tuned settings, the two are about equal on
  the development photos and raw edges are slightly ahead on the held-out photos (4 vs. 2
  edges within 5%, equal at 15%). The two versions also ended up with different tuned
  settings, so a difference on one photo cannot be credited to shadow removal alone. With
  13 test edges the difference is within noise. Step 2's value is clear on ISTD (§3); its
  effect on this road finder is not proven.
- **Failure modes:** the vanishing point lands in the trees when trunks and branches supply
  more straight edges than the road (test_094, snow_01); soft snow margins give no edge to
  find (snow_05 left, test_026 right); the camera is not on the road (test_102); the road
  curves (test_032's far end, snow_00).

**How sure are we?** 17 photos in total, labeled by us; one photo more or less changes a
percentage a lot. The held-out numbers are honest but small.

**What would come next:** curved roads (fit two parabolas instead of rays), tire tracks as
extra lane evidence, a temporal model on dashcam video, a sky/tree mask before voting for the
vanishing point, and many more labeled photos, ideally our own from Madison.

---

### Every cue we measured (ISTD training subset, 133 images, 2.75 M edge pixels)

AUC = how well one cue alone separates shadow-border edge pixels from all other edge
pixels (0.5 = useless, 1.0 = perfect). "Direction" says which way a shadow edge points.

| Cue | AUC | Shadow edges (median) | Other edges (median) | Used? |
|---|---|---|---|---|
| Multi-scale blur estimate (px) | **0.85** | 1.02 | 0.00 | yes (`msblur`) |
| Blue shift along sun->sky direction | **0.81** | 0.13 | 0.00 | yes (`blue`) |
| log(B) - log(R) change across edge | 0.81 | 0.18 | 0.00 | folded into blue shift |
| Brightness ratio dark/bright (lower = shadow) | 0.78 | 0.54 | 0.81 | yes (all methods) |
| Chromaticity difference (proposal: small = shadow) | 0.76 **reversed** | 0.077 | 0.020 | baseline only |
| Spread of per-channel log ratios | 0.75 reversed | 0.087 | 0.023 | no |
| Gradient magnitude | 0.65 | 119 | 87 | no |
| 10-90% transition width (px) | 0.55 | 5 | 5 | baseline only (`width`) |
| Texture contrast match (std/mean on both sides) | 0.52 | 0.56 | 0.50 | no, useless |

"Reversed" = the cue works, but in the opposite direction from the proposal's
assumption: shadow edges change color MORE, not less (they turn blue).

### Tuned thresholds (`results/params.json`, from the training split only)

| Method | Thresholds | Train F1 |
|---|---|---|
| `color` | dark ratio < 0.6, chroma diff < 0.3 | 0.348 |
| `width` | dark ratio < 0.6, width > 2 px | 0.361 |
| `blue` | dark ratio < 0.7, blue shift > 0.08 | 0.523 |
| `msblur` | dark ratio < 0.7, blur > 0.8 px | 0.477 |
| `full` | dark ratio < 0.8, blue shift > 0.05, blur > 0.4 px | 0.593 |
| `full_vote` | `full` + contour is shadow if > 60% of its pixels vote shadow | 0.596 |
| darker-only reference (no color/shape cue) | dark ratio < 0.6 | 0.336 |

Shadow direction in (log R/G, log B/G): (-0.526, 0.850), estimated from training
shadow borders. Note the `color` baseline's best chroma threshold (0.3) is so loose
that it is almost the "darker-only" test: the "same color" check adds only +0.012 F1.

### Other experiments (kept out of the final method)

| Experiment | Result | Decision |
|---|---|---|
| Voting without cutting contours at junctions | train F1 0.555 (vs 0.596 with cuts) | keep the cuts |
| Voting on the mean of a soft cue score per contour | train F1 0.51-0.56 | dropped |
| Vote threshold 0.3 / 0.5 / 0.6 | train F1 0.592 / 0.594 / 0.596 | 0.6 |
| Color samples 6 px from the edge instead of 4 | ISTD train 0.597, snow 0.439 | keep 4 px |
| Color samples 8 px from the edge | ISTD train 0.585, snow 0.414 | keep 4 px |
| Processing snow photos at full size (800-960 px) | many penumbras too wide for 4 px sampling | fixed: resize everything to 640 px |

### Synthetic sanity check (`make_synthetic.py`, 6 images)

| Method | P | R | F1 | Object edges removed |
|---|---|---|---|---|
| color | 0.94 | 0.99 | 0.97 | 12.1% |
| width | 0.78 | 0.99 | 0.87 | 57.9% |
| blue | 0.74 | 0.63 | 0.68 | 46.0% |
| msblur | 1.00 | 1.00 | 1.00 | 0.1% |
| full | 0.78 | 0.94 | 0.85 | 55.1% |
| full_vote | 0.78 | 0.98 | 0.87 | 55.3% |

The synthetic images use gray shadows and random-colored boxes, so the color-only
baseline looks almost perfect there, while on real photos it is the worst method.
Lesson: the synthetic set was built on the same wrong assumption as the baseline;
we now only report real data.

### How we got the data

1. ISTD: the official Google Drive link cannot be scripted, so we downloaded the same
   files from a Hugging Face mirror (`CK234/tmp_ISTD`) in the browser: all 540 test
   images + masks and every 10th of the 1,330 training images + masks. Counts match
   the official release.
2. Snow: searched Wikimedia Commons ("shadows on snow", "snowy road shadows", tree
   shadows, Madison snow, ...), downloaded 197 candidates, looked at contact sheets and
   kept 30 snow scenes with clear cast shadows + 3 dry roads. Credits: `data/CREDITS.md`.
3. Snow draft labels: `tools/draft_snow_masks.py` (brightness 20-85% of sunlit snow and
   0.12 bluer in log(B/R), morphology, sky blobs removed). Visually checked; known errors:
   blue roofs and sky, missed gray shadows. To be hand-corrected.

### Open questions we raised at the mid-term

1. The shadow direction and four thresholds are fit on 133 ISTD training images (test set
   never touched). Does that still count as "training-free", or should the direction come
   from physics (sun vs. sky color temperature) or be estimated per image?
2. Our draft snow labels use a blue-shift rule, which favors our own blue cue. Is hand
   correction enough, or should someone who has not seen the method label from scratch?
3. Per-edge-pixel scoring with a 3 px band: OK, or would you prefer per-contour scores or
   a precision-recall curve?
4. Contour voting gives only +0.004 F1. Worth more time, or focus on snow problems?
5. Should we also run one published deep shadow detector as an upper-bound reference?
6. If there is no sunny snow in Madison before late November, are Commons snow photos OK
   as the main snow test, with our own campus photos on dry pavement?

---

## 4. All results (every image)

Every photo we ran, side by side: **input | color-only baseline | ours (full + contour vote)**.
Green = kept as object edge, red = labeled shadow edge. F1 = shadow-edge F1 for that one image
(snow: against the DRAFT labels). Regenerate with `python make_gallery.py`.

### ISTD test images (12 examples, real ground truth)

**100-1**: baseline F1 0.80, ours F1 0.81

![ISTD 100-1](results/gallery/istd_100-1.jpg)

**103-2**: baseline F1 0.53, ours F1 0.83

![ISTD 103-2](results/gallery/istd_103-2.jpg)

**106-3**: baseline F1 0.89, ours F1 0.94

![ISTD 106-3](results/gallery/istd_106-3.jpg)

**110-3**: baseline F1 0.91, ours F1 0.97

![ISTD 110-3](results/gallery/istd_110-3.jpg)

**111-12**: baseline F1 0.49, ours F1 0.90

![ISTD 111-12](results/gallery/istd_111-12.jpg)

**114-1**: baseline F1 0.09, ours F1 0.26

![ISTD 114-1](results/gallery/istd_114-1.jpg)

**117-4**: baseline F1 0.82, ours F1 1.00

![ISTD 117-4](results/gallery/istd_117-4.jpg)

**120-10**: baseline F1 0.10, ours F1 0.72

![ISTD 120-10](results/gallery/istd_120-10.jpg)

**121-13**: baseline F1 0.02, ours F1 0.13

![ISTD 121-13](results/gallery/istd_121-13.jpg)

**124-2**: baseline F1 0.09, ours F1 0.41

![ISTD 124-2](results/gallery/istd_124-2.jpg)

**127-1**: baseline F1 0.17, ours F1 0.37

![ISTD 127-1](results/gallery/istd_127-1.jpg)

**130-3**: baseline F1 0.67, ours F1 0.86

![ISTD 130-3](results/gallery/istd_130-3.jpg)

### Snow photos (all 30)

**snow_00**: baseline F1 0.19, ours F1 0.51 (draft labels). Photo: [Curve and stripes.jpg](https://commons.wikimedia.org/wiki/File:Curve_and_stripes.jpg), Maasaak, CC BY-SA 4.0

![snow_00](results/gallery/snow_00.jpg)

**snow_01**: baseline F1 0.22, ours F1 0.40 (draft labels). Photo: [Snowy Shadows (4359488535).jpg](https://commons.wikimedia.org/wiki/File:Snowy_Shadows_(4359488535).jpg), Michael from Calgary, AB, Canada, CC BY 2.0

![snow_01](results/gallery/snow_01.jpg)

**snow_02**: baseline F1 0.26, ours F1 0.60 (draft labels). Photo: [Kanata Winter (3240572735).jpg](https://commons.wikimedia.org/wiki/File:Kanata_Winter_(3240572735).jpg), missbossy from Singapore, Singapore, CC BY 2.0

![snow_02](results/gallery/snow_02.jpg)

**snow_03**: baseline F1 0.17, ours F1 0.25 (draft labels). Photo: [Pollarded avenue of trees, snow and long shadows - geograph.org.uk - 1651017.jpg](https://commons.wikimedia.org/wiki/File:Pollarded_avenue_of_trees,_snow_and_long_shadows_-_geograph.org.uk_-_1651017.jpg), Peter Barr, CC BY-SA 2.0

![snow_03](results/gallery/snow_03.jpg)

**snow_04**: baseline F1 0.21, ours F1 0.29 (draft labels). Photo: [Tree shadows, Gortaclare - geograph.org.uk - 4793418.jpg](https://commons.wikimedia.org/wiki/File:Tree_shadows,_Gortaclare_-_geograph.org.uk_-_4793418.jpg), Kenneth Allen, CC BY-SA 2.0

![snow_04](results/gallery/snow_04.jpg)

**snow_05**: baseline F1 0.17, ours F1 0.12 (draft labels). Photo: [Tree shadows in the snow, Garvaghy - geograph.org.uk - 6389674.jpg](https://commons.wikimedia.org/wiki/File:Tree_shadows_in_the_snow,_Garvaghy_-_geograph.org.uk_-_6389674.jpg), Kenneth Allen, CC BY-SA 2.0

![snow_05](results/gallery/snow_05.jpg)

**snow_06**: baseline F1 0.09, ours F1 0.38 (draft labels). Photo: [Tree shadows along Augher Point Road - geograph.org.uk - 7428506.jpg](https://commons.wikimedia.org/wiki/File:Tree_shadows_along_Augher_Point_Road_-_geograph.org.uk_-_7428506.jpg), Kenneth Allen, CC BY-SA 2.0

![snow_06](results/gallery/snow_06.jpg)

**snow_07**: baseline F1 0.37, ours F1 0.48 (draft labels). Photo: [Shadows on the snow - geograph.org.uk - 1651063.jpg](https://commons.wikimedia.org/wiki/File:Shadows_on_the_snow_-_geograph.org.uk_-_1651063.jpg), Roger Cornfoot, CC BY-SA 2.0

![snow_07](results/gallery/snow_07.jpg)

**snow_08**: baseline F1 0.36, ours F1 0.48 (draft labels). Photo: [Snow and shadows (3266886793).jpg](https://commons.wikimedia.org/wiki/File:Snow_and_shadows_(3266886793).jpg), Tim Green from Bradford, CC BY 2.0

![snow_08](results/gallery/snow_08.jpg)

**snow_09**: baseline F1 0.20, ours F1 0.31 (draft labels). Photo: [Shadows on the snow - geograph.org.uk - 7359532.jpg](https://commons.wikimedia.org/wiki/File:Shadows_on_the_snow_-_geograph.org.uk_-_7359532.jpg), Graham Hogg, CC BY-SA 2.0

![snow_09](results/gallery/snow_09.jpg)

**snow_10**: baseline F1 0.46, ours F1 0.55 (draft labels). Photo: [Pinus Ponderosa Shadow 70226.JPG](https://commons.wikimedia.org/wiki/File:Pinus_Ponderosa_Shadow_70226.JPG), Wars, CC BY-SA 3.0

![snow_10](results/gallery/snow_10.jpg)

**snow_11**: baseline F1 0.23, ours F1 0.50 (draft labels). Photo: [010 Winter am Orankesee.jpg](https://commons.wikimedia.org/wiki/File:010_Winter_am_Orankesee.jpg), Geoprofi Lars, CC BY-SA 4.0

![snow_11](results/gallery/snow_11.jpg)

**snow_12**: baseline F1 0.24, ours F1 0.36 (draft labels). Photo: [Schnee am Obersee (1).jpg](https://commons.wikimedia.org/wiki/File:Schnee_am_Obersee_(1).jpg), Geoprofi Lars, CC BY-SA 4.0

![snow_12](results/gallery/snow_12.jpg)

**snow_13**: baseline F1 0.12, ours F1 0.27 (draft labels). Photo: [Schnee am Obersee (2).jpg](https://commons.wikimedia.org/wiki/File:Schnee_am_Obersee_(2).jpg), Geoprofi Lars, CC BY-SA 4.0

![snow_13](results/gallery/snow_13.jpg)

**snow_14**: baseline F1 0.23, ours F1 0.50 (draft labels). Photo: [Tree Shadows in the Snow - geograph.org.uk - 1161074.jpg](https://commons.wikimedia.org/wiki/File:Tree_Shadows_in_the_Snow_-_geograph.org.uk_-_1161074.jpg), David Lally, CC BY-SA 2.0

![snow_14](results/gallery/snow_14.jpg)

**snow_15**: baseline F1 0.06, ours F1 0.40 (draft labels). Photo: [Long shadows on the snow - geograph.org.uk - 1658044.jpg](https://commons.wikimedia.org/wiki/File:Long_shadows_on_the_snow_-_geograph.org.uk_-_1658044.jpg), Richard Humphrey, CC BY-SA 2.0

![snow_15](results/gallery/snow_15.jpg)

**snow_16**: baseline F1 0.06, ours F1 0.30 (draft labels). Photo: [Snow and shadows - geograph.org.uk - 1651052.jpg](https://commons.wikimedia.org/wiki/File:Snow_and_shadows_-_geograph.org.uk_-_1651052.jpg), Dave Croker, CC BY-SA 2.0

![snow_16](results/gallery/snow_16.jpg)

**snow_17**: baseline F1 0.00, ours F1 0.06 (draft labels). Photo: [Snow shadows , , Snöskuggor - Flickr - northofsweden.jpg](https://commons.wikimedia.org/wiki/File:Snow_shadows_,_,_Sn%C3%B6skuggor_-_Flickr_-_northofsweden.jpg), northofsweden from Sweden, CC BY 2.0

![snow_17](results/gallery/snow_17.jpg)

**snow_18**: baseline F1 0.27, ours F1 0.63 (draft labels). Photo: [Tree shadow on snow in Tuntorp.jpg](https://commons.wikimedia.org/wiki/File:Tree_shadow_on_snow_in_Tuntorp.jpg), W.carter, CC BY-SA 4.0

![snow_18](results/gallery/snow_18.jpg)

**snow_19**: baseline F1 0.21, ours F1 0.45 (draft labels). Photo: [Shadows on the snow - geograph.org.uk - 5672535.jpg](https://commons.wikimedia.org/wiki/File:Shadows_on_the_snow_-_geograph.org.uk_-_5672535.jpg), Richard Sutcliffe, CC BY-SA 2.0

![snow_19](results/gallery/snow_19.jpg)

**snow_20**: baseline F1 0.23, ours F1 0.41 (draft labels). Photo: [Tree shadows on the snow near to Brickkiln Cottage - geograph.org.uk - 6061275.jpg](https://commons.wikimedia.org/wiki/File:Tree_shadows_on_the_snow_near_to_Brickkiln_Cottage_-_geograph.org.uk_-_6061275.jpg), Peter S, CC BY-SA 2.0

![snow_20](results/gallery/snow_20.jpg)

**snow_21**: baseline F1 0.14, ours F1 0.35 (draft labels). Photo: [Snow shadows, Trent Park, London N14 - geograph.org.uk - 1790851.jpg](https://commons.wikimedia.org/wiki/File:Snow_shadows,_Trent_Park,_London_N14_-_geograph.org.uk_-_1790851.jpg), Christine Matthews, CC BY-SA 2.0

![snow_21](results/gallery/snow_21.jpg)

**snow_22**: baseline F1 0.16, ours F1 0.20 (draft labels). Photo: [Long shadows and weasel tracks near a lone tree.jpg](https://commons.wikimedia.org/wiki/File:Long_shadows_and_weasel_tracks_near_a_lone_tree.jpg), Jacob W. Frank, Public domain

![snow_22](results/gallery/snow_22.jpg)

**snow_23**: baseline F1 0.56, ours F1 0.91 (draft labels). Photo: [Gillie in the snow (383804324).jpg](https://commons.wikimedia.org/wiki/File:Gillie_in_the_snow_(383804324).jpg), Dwight Sipler from Stow, MA, USA, CC BY 2.0

![snow_23](results/gallery/snow_23.jpg)

**snow_24**: baseline F1 0.17, ours F1 0.72 (draft labels). Photo: [Skyggemennesker i snøen.JPG](https://commons.wikimedia.org/wiki/File:Skyggemennesker_i_sn%C3%B8en.JPG), Øyvind Holmstad, CC BY-SA 3.0

![snow_24](results/gallery/snow_24.jpg)

**snow_25**: baseline F1 0.33, ours F1 0.80 (draft labels). Photo: [Lobster lift shadows.jpg](https://commons.wikimedia.org/wiki/File:Lobster_lift_shadows.jpg), internets_dairy, CC BY 2.0

![snow_25](results/gallery/snow_25.jpg)

**snow_26**: baseline F1 0.01, ours F1 0.01 (draft labels). Photo: [Gaudi's Staircase (16007531644).jpg](https://commons.wikimedia.org/wiki/File:Gaudi%27s_Staircase_(16007531644).jpg), Michael Pardo from Niagara, Canada, CC BY 2.0

![snow_26](results/gallery/snow_26.jpg)

**snow_27**: baseline F1 0.07, ours F1 0.33 (draft labels). Photo: [Sunny day in winter ,.jpg](https://commons.wikimedia.org/wiki/File:Sunny_day_in_winter_,.jpg), Vitold Muratov, CC BY-SA 4.0

![snow_27](results/gallery/snow_27.jpg)

**snow_28**: baseline F1 0.18, ours F1 0.47 (draft labels). Photo: [Тень от куста.jpg](https://commons.wikimedia.org/wiki/File:%D0%A2%D0%B5%D0%BD%D1%8C_%D0%BE%D1%82_%D0%BA%D1%83%D1%81%D1%82%D0%B0.jpg), Vitaliy VK, CC BY-SA 4.0

![snow_28](results/gallery/snow_28.jpg)

**snow_29**: baseline F1 0.59, ours F1 0.65 (draft labels). Photo: [Следы на снегу 04.jpg](https://commons.wikimedia.org/wiki/File:%D0%A1%D0%BB%D0%B5%D0%B4%D1%8B_%D0%BD%D0%B0_%D1%81%D0%BD%D0%B5%D0%B3%D1%83_04.jpg), Vitaliy VK, CC BY-SA 4.0

![snow_29](results/gallery/snow_29.jpg)

### Dry-road photos (no labels, qualitative only)

**dry_00**. Photo: [Shadows on snowy road, Barton - geograph.org.uk - 1692986.jpg](https://commons.wikimedia.org/wiki/File:Shadows_on_snowy_road,_Barton_-_geograph.org.uk_-_1692986.jpg), Derek Harper, CC BY-SA 2.0

![dry_00](results/gallery/dry_00.jpg)

**dry_01**. Photo: [The Avenue, shadows and winter branches - geograph.org.uk - 6402137.jpg](https://commons.wikimedia.org/wiki/File:The_Avenue,_shadows_and_winter_branches_-_geograph.org.uk_-_6402137.jpg), John Sutton, CC BY-SA 2.0

![dry_01](results/gallery/dry_01.jpg)

**dry_02**. Photo: [Lichfield Road, a tree's shadow - geograph.org.uk - 7951928.jpg](https://commons.wikimedia.org/wiki/File:Lichfield_Road,_a_tree%27s_shadow_-_geograph.org.uk_-_7951928.jpg), John Sutton, CC BY-SA 2.0

![dry_02](results/gallery/dry_02.jpg)

---

### Final road-edge results, development photos (all 13 road photos)

Top row: input | classic Hough, raw | classic Hough, shadows removed. Bottom row: road model,
raw | road model, shadows removed. White = reference edges. Per-image numbers:
`results/lanes_final/lane_eval.csv` (held-out: `results/lanes_test/`).

**snow_00**

![snow_00 road edges](results/lanes_final/snow_00.jpg)

**snow_01**

![snow_01 road edges](results/lanes_final/snow_01.jpg)

**snow_02**

![snow_02 road edges](results/lanes_final/snow_02.jpg)

**snow_03**

![snow_03 road edges](results/lanes_final/snow_03.jpg)

**snow_04**

![snow_04 road edges](results/lanes_final/snow_04.jpg)

**snow_05**

![snow_05 road edges](results/lanes_final/snow_05.jpg)

**snow_06**

![snow_06 road edges](results/lanes_final/snow_06.jpg)

**snow_07**

![snow_07 road edges](results/lanes_final/snow_07.jpg)

**snow_08**

![snow_08 road edges](results/lanes_final/snow_08.jpg)

**snow_09**

![snow_09 road edges](results/lanes_final/snow_09.jpg)

**snow_11**

![snow_11 road edges](results/lanes_final/snow_11.jpg)

**snow_12**

![snow_12 road edges](results/lanes_final/snow_12.jpg)

**snow_13**

![snow_13 road edges](results/lanes_final/snow_13.jpg)

### Mid-term lane demo (fine-scale edges, plain Hough; all 13 road photos)

Input | Hough on raw edges | Hough after shadow removal. Numbers per image are in `results/lanes/lanes.csv`.

**snow_00**: raw 10 lines (3 on shadows) -> cleaned 0 lines (0 on shadows)

![snow_00 lanes](results/lanes/snow_00.jpg)

**snow_01**: raw 0 lines (0 on shadows) -> cleaned 0 lines (0 on shadows)

![snow_01 lanes](results/lanes/snow_01.jpg)

**snow_02**: raw 22 lines (5 on shadows) -> cleaned 13 lines (2 on shadows)

![snow_02 lanes](results/lanes/snow_02.jpg)

**snow_03**: raw 9 lines (2 on shadows) -> cleaned 8 lines (1 on shadows)

![snow_03 lanes](results/lanes/snow_03.jpg)

**snow_04**: raw 8 lines (2 on shadows) -> cleaned 5 lines (0 on shadows)

![snow_04 lanes](results/lanes/snow_04.jpg)

**snow_05**: raw 2 lines (0 on shadows) -> cleaned 4 lines (0 on shadows)

![snow_05 lanes](results/lanes/snow_05.jpg)

**snow_06**: raw 20 lines (4 on shadows) -> cleaned 11 lines (1 on shadows)

![snow_06 lanes](results/lanes/snow_06.jpg)

**snow_07**: raw 14 lines (6 on shadows) -> cleaned 12 lines (4 on shadows)

![snow_07 lanes](results/lanes/snow_07.jpg)

**snow_08**: raw 7 lines (2 on shadows) -> cleaned 5 lines (1 on shadows)

![snow_08 lanes](results/lanes/snow_08.jpg)

**snow_09**: raw 30 lines (12 on shadows) -> cleaned 31 lines (10 on shadows)

![snow_09 lanes](results/lanes/snow_09.jpg)

**snow_11**: raw 2 lines (0 on shadows) -> cleaned 0 lines (0 on shadows)

![snow_11 lanes](results/lanes/snow_11.jpg)

**snow_12**: raw 21 lines (8 on shadows) -> cleaned 14 lines (4 on shadows)

![snow_12 lanes](results/lanes/snow_12.jpg)

**snow_13**: raw 69 lines (3 on shadows) -> cleaned 59 lines (3 on shadows)

![snow_13 lanes](results/lanes/snow_13.jpg)

## 5. Methods (`--method`)

| name | what it does |
|---|---|
| `canny` | baseline: keep every edge |
| `color` | color-only baseline: darker + same chromaticity on both sides |
| `width` | proposal sharpness cue: 10-90% transition wider than `WIDTH_T` |
| `blue` | darker + chromaticity shifts along the sun->skylight direction |
| `msblur` | darker + multi-scale blur estimate above `BLUR_T` (soft penumbra) |
| `full` | `blue` AND `msblur`, per pixel |
| `full_vote` | `full` + majority vote per contour (contours cut at junctions) |
| `full_hough` | `full_vote` + straight Hough segments vote as one group (tested, no gain) |

## 6. Code

- `shadow/edges.py` - Gaussian blur + Canny + gradient direction
- `shadow/cues.py` - cross-edge color, transition width, multi-scale blur, texture contrast
- `shadow/classify.py` - working scale, thresholds, combining cues, contour voting
- `shadow/evaluate.py` - ground-truth border band, P/R/F1, Hough lines
- `tune.py` - shadow direction + threshold grid search on the training split
- `eval.py` - all methods on a folder of images + masks -> CSV
- `run.py` - overlays for any image or folder
- `make_figures.py` - summary figures in `results/figures/` (needs matplotlib)
- `make_gallery.py` - one side-by-side result image per photo in `results/gallery/`
- `lane_demo.py` - mid-term step-3 preview: plain Hough on raw vs. shadow-removed edges
- `shadow/lanes.py` - step 3: coarse edges, shadow-label transfer, classic lane finder, vanishing point, road model, scoring
- `lane_eval.py` - step 3 evaluation (2 x 2 variants); `--set test` for the held-out photos -> `results/lanes_final/`, `results/lanes_test/`, `results/figures/lanes_*.jpg`, `lane_bars*.png`
- `tune_lanes.py` - grid search of the road model's settings on the development photos only, with leave-one-out -> `results/lanes_final/tuning*.csv/json`
- `pr_curves.py` - step 2 precision-recall curves and per-image F1 -> `results/pr/`, `results/figures/pr_curves.png`
- `snow_edge_eval.py` - snow stress test on hand-labeled edge pixels -> `results/snow_edges/`, `results/figures/snow_edge_f1.png`
- `data/snow_edge_labels/labels.json`, `tools/show_edge_labels.py` - the 720 labeled points and a review tool
- `tune_hough.py` - tunes the straight-line grouping (`full_hough`) on ISTD training images
- `data/road_edges.json`, `data/road_edges_test.json`, `data/road_test/`, `tools/show_road_edges.py` - reference road edges (development and held-out), held-out photos with credits, and a viewer
- `tools/draft_snow_masks.py`, `tools/label_masks.py` - draft snow labels + hand-labeling tool

## 7. Setup and reproduction (macOS)

```bash
cd snowy-road-detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install matplotlib          # only for make_figures.py
```

Quick check, no dataset needed:

```bash
python make_synthetic.py
python eval.py --images data/synthetic/images --masks data/synthetic/masks
python run.py data/synthetic/images/syn_1.png    # overlays in results/
```

**ISTD.** The official copy is on Google Drive (ST-CGAN repo,
https://github.com/DeepInsight-PCALab/ST-CGAN). We used an unofficial mirror with the same
files on Hugging Face (`CK234/tmp_ISTD`). Put the test set in `data/ISTD/test/{test_A,test_B}`
and every 10th training image in `data/ISTD/train/{train_A,train_B}` (gitignored, 370 MB).

Full reproduction (about 1.5 minutes):

```bash
python tune.py --images data/ISTD/train/train_A --masks data/ISTD/train/train_B
python eval.py --images data/ISTD/test/test_A --masks data/ISTD/test/test_B --out results/eval_istd_test.csv
python eval.py --images data/snow_web --masks data/snow_masks_draft --out results/eval_snow_draft.csv
python make_figures.py
python make_gallery.py
python lane_demo.py
python pr_curves.py --images data/ISTD/test/test_A --masks data/ISTD/test/test_B   # about 1 minute
python tune_lanes.py                                                                # ~15 minutes, development photos only
python snow_edge_eval.py                                                            # snow stress test, a few seconds
python lane_eval.py                                                                 # a few seconds, no ISTD needed
python lane_eval.py --set test                                                      # held-out photos: run once settings are fixed
```

Hand-correcting the snow labels (saves to `data/snow_masks/`):

```bash
python tools/label_masks.py data/snow_web data/snow_masks_draft data/snow_masks
```

Our own photos: put them in `data/own/`, then `python run.py data/own/ --method full_vote`.
