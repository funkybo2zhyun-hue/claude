# R1v6 — plum + cloud sea, full 90 s loop (preview)

- 2640x960, 60 fps, 5400 frames (4 parts x 1350, counted), forward-only loop.
- Preview: R1v6_prev.mp4 = H.264 1980x720, 100 s (the first 10 s repeat after 1:30 so the loop point can be watched).

## QC (masters, full resolution)
- Loop: step 5399->0 = 0.321, normal step 0->1 = 0.320, 5398->5399 = 0.286. No jump.
- Max level 233 on frames 0/1/1800/3600/5398/5399, 0 px over 236.
  First render had mist at 241; fixed with a soft ceiling under 236 (paper and everything below 226 unchanged), re-rendered.
- Visibility (vis.py, 3 s lag): >8 = 27 %, >20 = 8 %. 1 s lag: >8 = 9 %.
- 100 % crops: peaks, mist, branch, rocky foot clean. Near petals ~20 px (were 70 px discs in v6a).

## Moving elements
- Cloud sea in 3 depth layers flowing left (1/2/3 laps per 90 s), behind/in front of the peaks by depth.
- Cloud shadows over the sea (darken only), 2 laps.
- Plum tree: limbs, 30 sprays and blossoms each with own sway; petals fall from blossoms, near petals enter from off-screen right.

## Weak point
- Cloud sea motion fades out from x 1480 to x 1800; right of that (distant peaks behind the tree, x 1800-2640, y 500-900) the mist is still (see motmap). Mist there can be added if wanted.
