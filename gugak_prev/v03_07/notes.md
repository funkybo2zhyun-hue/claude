# v03 07-1 lotus pond: 10 s loop test

Plate: `C:\gl\v03\up\07-1_plate.png`, 2640x960 (Lanczos from 07-1.png 3616x1312).
Loop: 60 fps, T = 5400 (90 s). Every cycle count is an integer per T. Frame 5400 equals frame 0 (max diff 0).
This test is frames 0-599. The full 90 s render has not been started.

## Files
- `v03_07_test10s.mp4`: preview, 1980x720 H.264 crf16 intra-refresh (same line as run_loop.ps1), 20.8 MB.
- `seg_map.jpg`: first SAM 2.1 element map (24 leaves L01-L24, 6 flowers F1-F6, 2 buds B1-B2; the rest in 12 k-means zones).
- `seg_map_v2.jpg`: current element map. Every leaf has its own colour and id: 99 leaves (L01-L24 + L25-L99), with flowers outlined.
- `leaf_table.md`: per-leaf values (area, rim swing, own period, pin position).
- `clumps100_a/b.png`: 100% crops of the former k-means zones. Columns: plate, then frames 0, 150, 300, 450, 599.
- `layers.jpg`: layer split (water plate, vegetation, flowers, insects).
- `still_0000/0300/0599.jpg`: full-resolution stills.
- `crops100_a/b.png`: 100% crops. Columns: original plate, frame 150, frame 450.
- `motion_map.jpg`: vis.py motion map.
- `f6_stem_before_after.png`: frame 450 around F6 (full-res x 2253-2600, y 200-547). Columns: plate, previous push 9d159fa (doubled left stem with a hooked stub), this push. Bottom row: 2x zoom.
- `stems100_a/b.png`: every stem (F1, F2 main + side stalk, F4, F5, both F6 stems, B1, B2) at 100%. Plate, then frames 0, 50, ..., 550, 599.

## Tools
- SAM 2.1 hiera-large with point/box prompts per element. The first pass ran on CPU because the GPU was busy.
- The leaf split ran on the GPU (10.5 GB free): one positive point per candidate leaf on a 40 px lattice inside the old zones, and negatives on the 3 nearest known leaves/flowers. That gave 196 prompts and 188 masks, 71 after removing duplicates (IoU > 0.6). The smallest covering mask wins each pixel, separate pieces become separate leaves, and pieces under 1500 px join their neighbour. Script: `code_pc/v03_07_leaves2.py`.
- Big-LaMa fills on CPU:
  - water plate at 0.5 scale;
  - under the flowers, LaMa again at full resolution on small crops round each flower, so the fill uncovered by the sway is sharp.
- The fills get the silk's own weave grain added back (line art filtered out).
- Matte refinement: soft alpha by local colour unmix on a 4-5 px band.
- Renderer: OpenCV/numpy. One remap per frame for the vegetation field; each flower has its own affine. No crossfades.
- Not used: Depth Anything (VRAM was busy). Depth comes from vertical position: lower in the frame counts as nearer and swings more.

## Element values
- **Leaves (99, each its own values; full list in `leaf_table.md`)**
  - Each leaf is pinned at its stem attachment, the lower centre of the blade where a lotus stalk meets it. Displacement is 0 at the pin and grows as (r/R)^1.5 to the rim, so edges flex and the leaf does not slide. There is no whole-leaf translation.
  - Rotation about the pin, plus a fore-aft lift of the rim.
  - Rim swing = (15 + 17·size) × lower-in-frame (0.8-1.3) × outer (1-1.2), clipped to 12-38 px. Minimum 14.1, median 22.2, max 38.0 px. Bigger leaves, lower ones and outer ones swing more.
  - Own period 30 − 12·size cycles per T (±1), i.e. 3.0-4.74 s, median 3.46 s. Bigger leaves are slower; correlation of size with period is 0.93, with swing 0.75.
  - A quicker flutter (k1 + 11..17) and a lift beat of 4.5-7.5 s are added on top.
  - Shared wind is 55% of the motion: a 5 s swell travelling right to left plus a 12.9 s gust, so neighbouring leaves read as one breeze.
  - Size examples:

    | Leaf | Area px | Swing px | Period s |
    |---|---|---|---|
    | L23 | 1342 | 21.9 | 3.10 |
    | L87 | 4110 | 23.8 | 3.10 |
    | L30 | 9476 | 19.7 | 3.46 |
    | L16 | 20901 | 25.7 | 3.75 |
    | L15 | 245594 | 38.0 | 4.74 |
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

## QC (final render, per-leaf version)
- **Frame count**: 600 of 600.
- **Loop closure**: frame 5400 vs frame 0, max diff 0.
- **loopqc** (60 tail frames + 600 frames): in-loop step 0.379 vs neighbours 0.381, ratio 1.00; keyframe ratio max 1.03.
- **Time wrap**: jump 5399→5400 (= frame 0) is a mean |diff| of 1.41 at full res. A normal neighbour step is mean 1.22, max 1.45, so the wrap is inside the normal range.
- **Periodic arrays**: nothing periodic is stored and then filtered.
  - Wind, firefly paths, twinkle, glow breathing and the ripple rings are all computed from t mod 1 every frame.
  - The three blurs (leaf weights, insect alpha, firefly glow) work on ordinary screen images that do not repeat across x.
  - Each ripple lives 0.083 of the period, so it is gone long before the wrap.
- **Seam detector** (every 2nd frame, 300 frames): column spike z max 6.0 (median 4.7), row spike z max 4.8 (median 3.6). Nothing stands out, so there is no sliding line.
- **vis.py**:
  - 1 s lag: mean 6.5, 19% of pixels;
  - 3 s lag: mean 7.5, 23% (gate 15%).
  - This is lower than the 30% of the clump version, because pinned leaves no longer slide as a whole: their centres stay still and their edges move.
- **Highlights**: max 235; no pixel is above 236.
- **qc.py**: step mean 0.33, max 0.39. The dark-pixel flags all equal the painted water plate (median diff 0, min frame value 16, plate min 16): uncovered water, not holes.
- **Stems, all 600 frames**: stem-coloured area vs the plate.

  | Stem | min | max |
  |---|---|---|
  | F6 left | 0.94 | 1.11 |
  | F6 right | 0.99 | 1.13 |
  | B1 | 0.92 | 1.07 |
  | B2 | 0.85 | 1.04 |
  | F1 | 0.93 | 1.08 |
  | F2 | 0.81 | 1.17 |
  | F2 side stalk | 0.79 | 1.21 |
  | F5 | 0.91 | 1.52 |
  | F4 | 0.70 | 1.68 |

  - The peaks (F4 frame 196, F5 frame 273) were looked at: each is a firefly on the stem. The F4 minimum is the leaf below swinging over the stem foot.
- **100% crops of the former clumps** (top-left, top-middle, F6 backdrop upper and lower, right edge, bottom right, left of F2, right of F1; frames 0/150/300/450/599): the leaves bend separately with no gaps, doubling or stretched seams between neighbours.
- **Also checked**: stem sheets (14 frames per stem) and edge crops.
## Fixed during the test
- Fill under F2/F3 was blurry (0.5-scale LaMa). Fixed with the full-res crop fill.
- A copy of the F1 stem stayed static in the water plate. Fixed: stems are added to the moving layer.
- Bottom-edge streaks from edge replication. Fixed: reflect at the borders.
- Firefly glow was too faint at a distance. Raised the halo.
- Highlights reached 255 at firefly cores. Fixed with the soft knee capped at 236.

- F6 left stem doubled with a hooked stub (reported on 9d159fa). The stem lines had been placed by eye: the F6 lines were 5-14 px off and started below the petals, so the top of the stem stayed in the static fill. Fixed: polylines traced on 3x grid zooms for every stem, full length into the moving layer.
- A new bug, caught in this re-check: float error at a polyline's end gave NaN displacement and a flat olive triangle at the F2/F4/F5 stem feet. It is clipped now, and the renderer stops if any displacement is not finite.
- F4/F5 stem feet folded against the leaf below. Fixed: the foot now follows the leaf/water field.

- The 12 k-means zones (K00-K11) moved as clumps with one value each. They are now split into single SAM leaves (L25-L99), each with its own pin, swing and period.

## Remaining weaknesses
- No real depth map. Near/far is guessed from height.
- Leaves near the bottom edge show a reflected strip of their own texture at the edge at peak swing. It looks natural in the crops but has not been seen on the LED.
- The fill under each flower is new LaMa content and only shows during the swing (20 px). It looks plausible at 100%, but it is not the original painting.
- Leaf pieces hidden under flowers were split by nearest-leaf assignment, so their borders are straight. They only show in the 20 px sway margin.
- Leaf pin positions follow one rule (lower centre of the blade), not a traced stalk per leaf. Leaves cut off by the frame edge are pinned at their visible lower centre.
- At 100%, F4's stem foot shows a small notch in the leaf edge at peak swing (frame 196).
