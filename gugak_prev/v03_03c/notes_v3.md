# 03-2 v3 test (10 s) — calm but visible water, near/far each its own value

File: 03-2_v3_test10s.mp4 (first 10 s of the 90 s loop, 2640x960 60 fps, H.264 preview)

Water values (each its own, not uniform):
| piece | value |
|---|---|
| wave train 1 (long, near-weighted) | 14 cycles / 90 s = 6.4 s, gain ±16 % |
| wave train 2 (opposite heading) | 17 / 90 s = 5.3 s, ±10 % |
| wave train 3 (short, far) | 11 / 90 s = 8.2 s, ±7 % |
| vertical heave | 0.5 px at the horizon .. ~15 px at the front |
| sideways sway | 0.3 px far .. 4.3 px near |
| calm-patch field | 1 lap / 90 s, makes some stretches livelier (0.5–1.0x) |
| glints (reflections) | each glint swells in/out on its own tempo by depth, peak 1.55x |

Fixes since v2 (checked at 100 % on frames 0 / 1 / 300 / 599):
- muddy blurred blotches in the sunlit path: gone (dimming now shades the whole water, floor 0.85)
- vertical smear column at the old panel seams: low-pass fill + the weave grain from beside it
- chevrons at the bottom edge: gone (motion tapers to 0 over the last 60 px)
- glints cut in two at a seam: gain interpolated across ±14 px

QC (every frame of the 10 s): step mean 0.29, max 0.31 (p99/median 1.08, no jumps), max pixel 235, 0 over 236.

Still visible: a small cut at the seam x≈1335, rows ~900–960 (the painting's own strokes don't line up there).
