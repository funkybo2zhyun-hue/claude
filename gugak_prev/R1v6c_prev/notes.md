# R1v6c — R1v6b + rock crevice fix (ship candidate; R1v6b is withdrawn)

- 2640x960, 60 fps, 5400 frames (4 parts x 1350, counted). Preview R1v6c_prev.mp4 = 1980x720, 100 s (first 10 s repeat after 1:30).

## Fix
- R1v6b: the tree/cliff alpha had an open crevice at the bottom right (x 2510-2640, y 890-960); the new right cloud layer showed through it as a white chunk in every frame.
- R1v6c: cliff mask made solid (closing + hole fill, frame bottom/right edges treated as closed), but only where the painting is dark rock,
  so the real sky gaps between the small plum trees still show the moving cloud. Those crevice pixels stay painted rock.
- Before/after: crevice_v6b_vs_v6c_f1800_*.png (2x). Leak in that box (dark rock turned bright): v6b ~1900 px each frame, v6c 8-10 px (static painted texture) on frames 0/1/1800/3600/5398/5399.
- Every rock / branch edge the right cloud layer meets checked at 100 % on frames 0/1800/3600 (edge100_*.png): clean.

## QC (masters)
- Loop: 5399->0 = 0.327, normal 0->1 = 0.326.
- Max 233, 0 px over 236 (6 frames).
- vis.py 3 s lag: >8 = 28 %, >20 = 8 %.
- Everything else as R1v6b (right-side far cloud layer, no on-screen duplicate, peaks above the cloud sea).
