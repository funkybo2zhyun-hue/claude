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
- **Stems**: carry the flower's motion down to the water line. They are now part of the moving layer, so no static copy is left in the water.
- **Ripples**: rings from 12 insect sources plus 7 free sources.
  - Each ring lives 7.5 s inside the loop.
  - Amplitude 1.6-2.6 px, wavelength 20-28 px, speed 34-46 px/s.
- **Painted water striders (12)**: slow closed skates, radius 15-35 px, 2-4 laps per T. No glow.
- **Fireflies (34)**
  - Warm light points on closed Lissajous paths.
  - Speed 17 / 43 / 91 px/s (10th percentile / median / 90th percentile). Reference: 15 / 45 / 120.
  - Glow breathes ±20% on an uneven 4.5-6 s rhythm (two beats, k 15-26).
- **Grade**: soft knee from 214 up to a ceiling of 236. Measured max is 235; no pixel is above 236.

## QC (final render)
- **Frame count**: 600 of 600.
- **Loop closure**: frame 5400 vs frame 0, max diff 0.
- **loopqc** (60 tail frames 5340-5399 + 600 frames):
  - in-loop step 0.422 vs neighbours 0.424, ratio 1.00 (target ≤ 1.2);
  - keyframe ratio mean 1.00, max 1.04.
- **vis.py**:
  - 1 s lag: mean 7.9, more than 8 levels in 26% of pixels;
  - 3 s lag: mean 9.1, 30% (gate 15%).
- **qc.py**:
  - step mean 0.44, max 0.49 (no jumps).
  - It flags dark pixels in 595 frames, about 80 px at 660x240. Each flagged pixel equals the painted water plate under it (median diff 0, p5 -2). This is dark painted water uncovered by a swaying flower or leaf, not a hole. The minimum frame value is 15 and the water plate minimum is 16.
- **100% crops** (petal edges, stem joints, two-stem F6, leaf-leaf seams, four frame borders, fireflies over ripples):
  - no halos and no border streaks;
  - stems stay attached.

## Fixed during the test
- Fill under F2/F3 was blurry (0.5-scale LaMa). Fixed with the full-res crop fill.
- A copy of the F1 stem stayed static in the water plate. Fixed: stems are added to the moving layer.
- Bottom-edge streaks from edge replication. Fixed: reflect at the borders.
- Firefly glow was too faint at a distance. Raised the halo.
- Highlights reached 255 at firefly cores. Fixed with the soft knee capped at 236.

## Remaining weaknesses
- No real depth map. Near/far is guessed from height.
- Leaves near the bottom edge show a reflected strip of their own texture at the edge at peak swing. It looks natural in the crops but has not been seen on the LED.
- K-means patches for the unlabelled vegetation (K00-K11) move as broad zones, not single leaves.
- The fill under each flower is new LaMa content and only shows during the swing (20 px). It looks plausible at 100%, but it is not the original painting.
