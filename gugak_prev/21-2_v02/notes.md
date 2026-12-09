# 21-2 v02c (84 s, 5040 frames, 2640x960 60 fps)
- Fix: the top edge of the cloud-sea strip had blocky teeth (in the source layer since v01, so the current 21-2 final likely has them too; the final was not touched).
  Strip alpha opened+closed with a 31 px disc, edge re-feathered, edge/fill colour taken from solid cloud only (no red junk). 2075 px changed, 611 added.
- Full QC every frame: step mean 10.12, no jumps, loop 5039->0 ratio 1.011, max pixel 232 (none over 236).
- 100 % crops: seacloud_edge_100pct_* (strip top at 3 frames), moon_tail_100pct.png.
- Known: the new fill along the strip top is slightly soft (no painted outline) at 100 %.
- Preview: full loop + first 10 s again, 1980x720 H.264.

## v02d (replaces v02c)
- Defect in v02c: the left cloud of the moving cloud layer was cut by the source picture's edge (straight vertical alpha edge, a stub of
  another cloud's wisps, no left tail) - it read as a pasted rectangle while scrolling. before_v02c_leftcloud_cut_f1200.png.
- Fix (fixC2_cloudL.py): alpha trimmed to the cloud's own painted outline lines (the puffs now close with their white line), stubs removed,
  and a wispy tail added BEHIND it pointing left (the big cloud's right tail, mirrored, 0.82x, root hidden under the lower puff).
  Partial-alpha pixels with junk colour (red/orange specks from the cut-out) take the nearby solid cloud colour.
- All moving sprites checked: 3 clouds (other two have whole tails both ends), 4 gulls (closed edges); moon/sky are the static plate.
- Full QC every frame: step 10.16, loop ratio 1.011, max 232, no jumps.
- 100 %: leftcloud_edges_100pct_f300_1200_3000.png (over sky / passing the moon), leftcloud_alpha_bw.png (matte on black).
