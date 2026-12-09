# 21-2 v02c (84 s, 5040 frames, 2640x960 60 fps)
- Fix: the top edge of the cloud-sea strip had blocky teeth (in the source layer since v01, so the current 21-2 final likely has them too; the final was not touched).
  Strip alpha opened+closed with a 31 px disc, edge re-feathered, edge/fill colour taken from solid cloud only (no red junk). 2075 px changed, 611 added.
- Full QC every frame: step mean 10.12, no jumps, loop 5039->0 ratio 1.011, max pixel 232 (none over 236).
- 100 % crops: seacloud_edge_100pct_* (strip top at 3 frames), moon_tail_100pct.png.
- Known: the new fill along the strip top is slightly soft (no painted outline) at 100 %.
- Preview: full loop + first 10 s again, 1980x720 H.264.
