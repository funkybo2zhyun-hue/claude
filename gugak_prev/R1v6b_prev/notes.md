# R1v6b — R1v6 + moving clouds on the right side (behind the tree and cliff)

- 2640x960, 60 fps, 5400 frames (4 parts x 1350, counted). Preview R1v6b_prev.mp4 = 1980x720, 100 s (first 10 s repeat after 1:30 to watch the loop point).

## What changed from R1v6
- Right side (x 1480..2640) had no motion. It now has its own farther cloud layer:
  left cloud picture scaled 0.7 (farther = smaller), mirrored, hazed 25 % toward the painted haze, slower (about 30-45 px/s).
  Its repeat length 1309 px is wider than the part it shows in (1160 px): nothing appears twice on screen.
- Depth: clouds fill from the feet of the far right peaks down (y 620->710 soft), peaks stand above the cloud sea;
  cliff, small plum trees and branches stay in front. Left and right clouds hand over smoothly over x 1480->1800.
- Cloud shadows now cover the whole sea (never the tree or cliff).
- Fixed: vertical cut at the right peaks' feet (x~1857 y 640-720) from straight mask edges -> soft cover edge (crop300_*_fix.png).
- Repeat seam inside the cloud strips smoothed (column step 2.0 -> 1.4, normal 1.1).

## QC (masters, full resolution)
- Loop: 5399->0 = 0.327, normal 0->1 = 0.327. No jump.
- Max 233 on frames 0/1/1800/3600/5398/5399, 0 px over 236.
- vis.py 3 s lag: >8 = 28 %, >20 = 8 % (R1v6: 27 %). Motion map: the right lower half now moves.
- 100 % crops of the right side at 0 / 30 / 60 s: clean, no cuts, no doubled clouds.
