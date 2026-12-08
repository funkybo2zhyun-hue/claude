# v03 07-1 lotus pond: 10 s loop test

Plate: `C:\gl\v03\up\07-1_plate.png`, 2640x960 (Lanczos from 07-1.png 3616x1312).
Loop: 60 fps, T = 5400 (90 s). Every cycle count is an integer per T. Frame 5400 equals frame 0 (max diff 0).
This test is frames 0-599. The full 90 s render has not been started.

## Files
- `v03_07_test10s.mp4`: preview, 1980x720 H.264 crf16 intra-refresh (same line as run_loop.ps1), 22.8 MB.
- `seg_map.jpg`: SAM 2.1 element map (24 leaves L01-L24, 6 flowers F1-F6, 2 buds B1-B2).
- `layers.jpg`: layer split (water plate, vegetation, flowers, insects).
- `still_0000/0300/0599.jpg`: full-resolution stills.
- `crops100_a/b.png`: 100% crops. Columns: original plate, frame 150, frame 450.
- `motion_map.jpg`: vis.py motion map.
- `f6_stem_before_after.png`: frame 450 around F6 (full-res x 2253-2600, y 200-547). Columns: plate, previous push 9d159fa (doubled left stem with a hooked stub), this push. Bottom row: 2x zoom.
- `stems100_a/b.png`: every stem (F1, F2 main + side stalk, F4, F5, both F6 stems, B1, B2) at 100%. Plate, then frames 0, 50, ..., 550, 599.

## Tools
- SAM 2.1 hiera-large with point/box prompts per element, run on CPU (the GPU was busy with another render).
- Big-LaMa fills on CPU:
  - water plate at 0.5 scale;
  - under the flowers, LaMa again at full resolution on small crops round each flower, so the fill uncovered by the sway is sharp.
- The fills get the silk's own weave grain added back (line art filtered out).
- Matte refinement: soft alpha by local colour unmix on a 4-5 px band.
- Renderer: OpenCV/numpy. One remap per frame for the vegetation field; each flower has its own affine. No crossfades.
- Not used: Depth Anything (VRAM was busy). Depth comes from vertical position: lower in the frame counts as nearer and swings more.

## Element values
- **Leaves (36 labels: 24 SAM + 12 k-means patches)**
  - Rotation about a stem pivot under each leaf, plus bob and fore-aft tilt.
  - Rim swing 8-35 px, median about 19 px. Peak up to about 1.07× that with the wind term.
  - Own sway period 3.2-5.0 s (k1 18-28 per T), plus a small 2-2.9 s term.
  - Shared wind is 55% of the motion: a 5 s swell travels right to left across the pond, with a 12.9 s gust, so neighbouring leaves move together.
- **Flowers (F1-F6)**
  - Sway 20 px about a virtual stem pivot, period 3.6-5.6 s, plus the shared wind.
  - Nod 2.2° about the receptacle, 2.5-3.6 s.
  - Petal flutter 1.4 px travelling round the bloom.
- **Buds (B1-B2)**: sway 14 px, nod 3°.
- **Stems** are polylines traced on 3x grid zooms (`code_pc/v03_07_stems.py`, shared by prep and render). They run from under the petals to the water or leaf they stand in. Each stem's full length is in the moving layer (17 px band), so the water plate under every stem is clean.
  - The top follows the flower's transform. The foot blends into the field it stands in (leaf or water), so the joint does not shear.
- **Ripples**: rings from 12 insect sources plus 7 free sources.
  - Each ring lives 7.5 s inside the loop.
  - Amplitude 1.6-2.6 px, wavelength 20-28 px, speed 34-46 px/s.
- **Painted water striders (12)**: slow closed skates, radius 15-35 px, 2-4 laps per T. No glow.
- **Fireflies (34)**
  - Warm light points on closed Lissajous paths.
  - Speed 17 / 43 / 91 px/s (10th percentile / median / 90th percentile). Reference: 15 / 45 / 120.
  - Glow breathes ±20% on an uneven 4.5-6 s rhythm (two beats, k 15-26).
- **Grade**: soft knee from 214 up to a ceiling of 236. Measured max is 235; no pixel is above 236.

## QC (final render, after the stem fix)
- **Frame count**: 600 of 600.
- **Loop closure**: frame 5400 vs frame 0, max diff 0.
- **loopqc** (60 tail frames 5340-5399 + 600 frames):
  - in-loop step 0.436 vs neighbours 0.436, ratio 1.00 (target ≤ 1.2);
  - keyframe ratio mean 1.00, max 1.01.
- **Time wrap**: jump 5399→5400 (= frame 0) is a mean |diff| of 1.80 at full res. A normal neighbour step is mean 1.83, max 2.10, so the wrap step is no larger than any other step.
- **Periodic arrays**: nothing periodic is stored and then filtered.
  - Wind, firefly paths, twinkle, glow breathing and the ripple rings are all computed from t mod 1 every frame.
  - The three blurs (leaf weights, insect alpha, firefly glow) work on ordinary screen images that do not repeat across x, so the default border is correct there.
  - Each ripple lives 0.083 of the period, so it is gone long before the wrap.
- **Seam detector** (column and row profile of mean |gradient| vs the plate, every 2nd frame, 300 frames):
  - column spike robust z max 5.9 (median 4.6);
  - row spike z max 5.7 (median 3.9);
  - no frame stands out, so there is no sliding line.
- **vis.py**:
  - 1 s lag: mean 8.0, more than 8 levels in 26% of pixels;
  - 3 s lag: mean 9.1, 30% (gate 15%).
- **Highlights**: max 235; no pixel is above 236.
- **qc.py**:
  - step mean 0.44, max 0.50.
  - It flags about 80 dark pixels per frame. Each flagged pixel equals the painted water plate under it (median diff 0, p5 -1). This is dark painted water uncovered by a swaying flower or leaf, not a hole. The minimum frame value is 15 and the water plate minimum is 16.
- **Stems, all 600 frames**: stem-coloured area per stem box vs the plate.

  | Stem | min | max |
  |---|---|---|
  | F6 left | 0.93 | 1.09 |
  | F6 right | 0.95 | 1.08 |
  | B1 | 0.93 | 1.04 |
  | B2 | 0.84 | 1.04 |
  | F5 | 0.88 | 1.26 |
  | F2 | 0.88 | 1.36 |
  | F2 side stalk | 0.84 | 1.40 |
  | F4 | 0.82 | 1.38 |
  | F1 | 0.96 | 1.52 |

  - The peaks (F1 frame 18, F2 frame 200, F4 frame 403) were looked at: each is a firefly passing through the box (its warm glow has the stem's hue). None is a doubled stem.
  - The water plate around every stem was checked: no stem is left in it. Moving-layer alpha on the stem centre lines is mean 0.99-1.00.
- **100% crops**: stem sheets (14 frames per stem) and edge crops (petals, seams, 4 borders, fireflies): no doubled stems, halos or border streaks.
## Fixed during the test
- Fill under F2/F3 was blurry (0.5-scale LaMa). Fixed with the full-res crop fill.
- A copy of the F1 stem stayed static in the water plate. Fixed: stems are added to the moving layer.
- Bottom-edge streaks from edge replication. Fixed: reflect at the borders.
- Firefly glow was too faint at a distance. Raised the halo.
- Highlights reached 255 at firefly cores. Fixed with the soft knee capped at 236.

- F6 left stem doubled with a hooked stub (reported on 9d159fa). The stem lines had been placed by eye: the F6 lines were 5-14 px off and started below the petals, so the top of the stem stayed in the static fill. Fixed: polylines traced on 3x grid zooms for every stem, full length into the moving layer.
- A new bug, caught in this re-check: float error at a polyline's end gave NaN displacement and a flat olive triangle at the F2/F4/F5 stem feet. It is clipped now, and the renderer stops if any displacement is not finite.
- F4/F5 stem feet folded against the leaf below. Fixed: the foot now follows the leaf/water field.

## Remaining weaknesses
- No real depth map. Near/far is guessed from height.
- Leaves near the bottom edge show a reflected strip of their own texture at the edge at peak swing. It looks natural in the crops but has not been seen on the LED.
- K-means patches for the unlabelled vegetation (K00-K11) move as broad zones, not single leaves.
- The fill under each flower is new LaMa content and only shows during the swing (20 px). It looks plausible at 100%, but it is not the original painting.
