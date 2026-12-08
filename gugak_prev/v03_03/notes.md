# v03 03-2 달빛강 (moon river): 10 s test (frames 0-599 of a T=5400 loop)

- Plate: `C:\gl\v03\up\03-2_plate.png` (2640x960, Lanczos from the 3616x1312 MJ upscale).
- Loop spec: 60 fps, T = 5400 (90 s), forward only. Every period is an integer count per T. Nothing is crossfaded, ping-ponged or tiled.
- Only the 10 s test has been rendered (PC CPU, below-normal priority, 2 parts of 300 frames). The full 90 s render has NOT been started.
- Preview: `v03_03_test10s_1980x720.mp4` (1980x720 H.264 intra-refresh, crf 16, 15.6 MB). The lossless master is at `E:\gugak_tmp\v03_03\test10s.mkv` (ffv1).

## Elements (see element_map.jpg)

| element | how it is cut | what it does (values) |
|---|---|---|
| Panel seams (x = 670 / 1332 / 1992) | Column high-pass finds them. The line profile is a 101-row vertical median of (plate − row interpolation) in a 9 px band. Over the hull at 1992 it uses the median from rows above and below. | Static top layer, never moves |
| Silk weave | Two parts. (1) A light FFT notch (sky and boat). (2) On the water, a σ1.1 high-pass of the boat-free water outside glint fields (rms 8.8). | Static top layer, so the weave does not swirl with the water warp. Over glint fields it stays in the moving layer, so dimmed glints leave no static outline. |
| Mist (sky) | Alpha against the LaMa clean sky (0.5 scale), with a per-row mist colour. The alpha is smoothed (σ3); the painted grain stays in a static residual. | Density = painted α × (1 + 2·(noise − 0.5)). Three height layers with periodic noise of 2700, 3300 and 3600 px, each 1 lap per T, give 30, 37 and 40 px/s leftward. Nothing is shown twice. |
| Moon disc + far shore and trees | Kept static (soft mask K) | Halo = Gaussian 38 and 110 of the disc, ×0.20 and ×0.11, breathing ±30% at 2 cycles per T (45 s) |
| Single glints | Found on a weave-free copy (σ0.8): hl = clip((L − eroded floor − 8)/22). Glints sink to the surrounding water level (normalised blur of glint-free water), not the local minimum. The lift is signed, so the ink lines between strokes fade with them. | 787 strokes. Each twinkles at 16-48 cycles per T (1.9-5.6 s), with its own phase and depth 0.55-0.95. gain = min(1 + dep·2.2·(tw³ − 0.3125), 1.6), so the mean is the plate's brightness: long low dips, short flashes. |
| Glade (lit field) | One continuous painted field, split into 14,161 cells by watershed from jittered seeds over the painting's darkness. Cells are 9-35 px wide and 3-11 px tall, smaller toward the horizon. Cell borders follow the dark gaps, so a stroke dims or flashes as one piece. | Each cell: 16-48 cycles per T, depth 0.5-0.95, gain 1 + dep·1.2·(tw³ − 0.3125). Only the bright part twinkles; the gaps stay dark. |
| Moon column near the horizon | Too bright for a local floor: 50% of its light is put on the swell only | Swell, below |
| Swell (whole water) | Phase coordinate Zp: local wavelength 160 px at the front row, shrinking to 0.3× at the horizon | Crests roll toward the viewer at 45 cycles per T: 80 px/s at the front, ~0.3-0.45× further back. Glints ×(1 + 0.22·s1 + 0.10·s2); whole water ×(1 + 0.07·s1). |
| Water warp | Lanczos remap, mirror border | dy = (0.4 + 5.5·dn^1.3) px; dx = (0.3 + 3·dn) px, 45-90 cycles per T |
| Boat + rower + rope | Difference key against the boat-free LaMa fill: α = (B − L_blur − 6)/(B − ink). This keeps soft edges and thin lines (pole, rails, rope at partial alpha). The SAM 2.1 large mask is used only for the region and the solid core. The rope comes from a ridge filter. | Stays in place. Bob 4.5 px at 30 cycles per T (3 s). Roll 1.4°·sin(30t − 1.1) + 0.5°·sin(9t). Sway 3 px at 9 cycles per T. Lanczos warp. |
| Boat reflection | The painted dark reflection (plate ÷ fill ratio, limited to just under the hull) | Moves with the boat, ripple-broken 2 + 1 px |
| Wake rings | 3 staggered half-ellipses from the hull, one per bob cycle | Fade in and out (3.2·q·(1 − q)^1.5), colour +[9, 13, 17] |
| Grade | Soft knee from 215 | Max 236 (measured over all 600 frames) |
| Plate defect | Lighter wobbly strip on the left edge (x < 30, rows 440-700) plus an orange fleck in the water | Levelled to the water beside it, keeping its weave texture |

## QC numbers (10 s test)

- Frames: 600 in the master and 600 in the preview (ffprobe count). 1980x720 at 60 fps.
- Full-res every-frame step (`stats.json`): mean 0.662, max 0.698 (frame 102), p99/median 1.052. That is smooth: no pops.
  - Part join at frame 300: 0.654, the same as its neighbours (0.652 / 0.655 / 0.656).
- Max pixel value: 236.
- vis.py (440x160 thumbnails): 1 s lag mean 7.6, 28% of pixels > 8; **3 s lag mean 8.1, 29% > 8** (gate is 15%).
- qc.py on the preview: step mean 0.35, max 0.48.
  - The "dark-hole" flags are at (888, 1056) and (700, 1000): front glade, where the dark ink gaps ripple across bright strokes. I checked them against the temporal median at 2×. They are moving gaps, not holes.
- Not run: loopqc. This is a 10 s test, not a full loop. Every period divides T, so the wrap at 5400 is exact by construction, but it has not been rendered.

## What I looked at

- Every frame: per-frame full-res step statistics for the whole frame and for regions (boat, seam 670, bottom rows, left, right and top edges, horizon).
- At 100% or more, frames 0, 45, 180, 300 and 599:
  - boat edges (rope, rails, pole, hat tip ghost)
  - seam over the hull
  - water under the hull (brightness profile against the plate)
  - seams in the sky (column profile against the plate at 3 heights)
  - weave on the water (compared with the plate)
  - glint dimming (no outlines, no rings)
  - glade cells
  - mist edge
  - left edge defect
  - bottom rows: replicate streaks fixed with a mirror border
  - moon
- Crops: `crop100_*.png`, each showing frames 0, 300 and 599.

## Weak points

- The cap at 236 makes the glade about 7 levels darker on average than the plate. The plate's glade sits at 255 in about half its pixels. Twinkle with the cap takes another ~7.
- The moon column near the horizon only swells. It has no individual sparkle: watershed cells on a flat bright area become straight-edged patches. At 100% the dimming swell shows a few soft brownish patches in it.
- Weave over glint fields still moves slightly with the warp. It is hidden by the glints at normal viewing size.
- A dimmed isolated glint becomes a soft greyish stroke for a moment.
- The far shore and trees, and the moon disc, are fully static. Only the halo breathes.
- The wake rings are very faint at preview scale.
- The seam at x=1992 crosses the bobbing boat as a static line, which is physically correct for a screen seam.
- On the left edge a tiny 3 px stub of the defect outline remains (rows ~530).

## Tools

- SAM 2.1 large (boat region)
- Big-LaMa: boat fill at 1:1; sky at 0.5 scale
- numpy / OpenCV: watershed, distance transform, Lanczos remap, FFT notch, periodic FFT noise
- ffmpeg: ffv1, then x264

No Depth Anything, AE or Trapcode.

Code: `code/` (`v03_03_render.py` is the renderer; prep1, prep2 and prep3 are the cutouts and fills; prep5 is the boat difference key).
