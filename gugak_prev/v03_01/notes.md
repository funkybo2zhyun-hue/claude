# v03 01-1 운해 — 10 s test (v2c)

Plate: MJ 01-1 upscaled → 2640x960. Loop length T = 90 s (5400 frames); every motion has a whole number of cycles in T.
Script: `C:\gl\code_pc\v03_01_render2.py` (K=1.6 WOP=1.8 WTH=-0.25 SHAMP=0.15 SHL=2).

## Elements (element_map.jpg: blue far / amber mid / red near rock layers from Depth Anything V2,
## sand = open painted cloud that may move, green = pine cutouts; bottom = depth map)
| Element | Motion | Values |
|---|---|---|
| Sky band, far ranges, all rock | still | pinned (rock + small veiled pinnacles + dark mist = "solid" mask) |
| Painted cloud sea | travelling swell, keeps the painting's own scalloped texture | 6 waves, wavelength 320-760 px, 3-7 cycles/T, up to ~37 px near, less far; samples only from cloud (rock never dragged) |
| Cloud shadows | large soft darker patches sliding left→right over cloud and rock | 2 laps/T, darken up to 15 %, never brighten |
| Mist sheets ×4 | thin drifting mist, in front of farther rock, behind nearer rock (by continuous depth) | far 31 / 30 / mid 50 / near 89 px/s (reference: near 60-90, far 1/3) |
| Pines ×4 | sway about own root | 3-7 px, 6-9 cycles/T, own phase |

## QC (10 s, frames 0-599)
- frames 600, dark holes 0, part seam step 0.221 vs normal step 0.224
- visibility gate: 3 s >8 levels **24 %** (1 s 6 %)
- max channel 230 (≤ 236 ceiling, soft knee)
- 100 % crops at f0 / f300 / f599: pines clean (no ghost of old position), mist edges soft, no vertical cut on cliffs that span two depth layers, cloud texture not smeared

## Rejected on the way (my own QC)
1. v1 opaque airbrush cloud banks: hid the painted cloud detail, gate 2 %.
2. strong swell on the full plate: small grey pinnacles were dragged into the cloud as dark blobs → solid mask + cloud-only source.
3. mist bands had a hard top/bottom edge, and stopped in a vertical line where a cliff straddled two depth layers → sin² band envelope + depth-based occlusion.
4. cloud shadows also brightened cloud past white (255) → darken-only + hard ceiling 236.
5. gate 14 % → cloud swell ×1.6, shadows 0.15.
6. (re-render v2d) the cloud-shadow noise strip was blurred without wrap padding, so its period had a seam (jump 0.22σ vs 0.002σ normal) that would slide across the screen as a faint vertical line twice per loop. Fixed with wrap-padded blur (jump now ≈ normal step); mist-wisp lighting blur fixed the same way. QC unchanged: 600 frames, 0 holes, seam step 0.221 vs 0.224, gate 24 %, max 230; moving-line detector max 2.63 (pine sway, not a line).

Note: a thick mist sheet can hide the pale right-hand cliff completely for a few seconds, then reveal it again (crops row 3). This is meant to read as the cloud sea rolling over it.
