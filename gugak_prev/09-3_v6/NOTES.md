09-3 v6b (internal QC): 140 BPM, T 5040. No warp on the painted sea: 13 foam groups cut out (LaMa under-plate), rigid drop 10-17 px +
slight tilt on 2/4/7-beat periods, phase by x. The curl-lip spray group (80k px, fused to the lip lines) stays painted.
Glints 0.25 s on crest lines + foam (6 per bar). Red pine: sideways sway only. Mac loopqc 1.06. 100 % crops at max drop: no gaps.

09-3 v6c (replaces v6b, withdrawn): the 7 painted 병풍 panel seams are removed from the plate (C:\gl\code_pc\v03_09_prep6c.py):
one paper-tone gain per side of each fold (bare paper only), fold stains divided out on paper pixels (grain kept), LaMa over a
20 px strip on each line; foam re-cut from the clean plate; fold-shading map no longer applied. All 7 spots checked at 100 % in sky,
mountains and sea (plate + rendered frame), strip in v6c_former_seams_strip.png. Mac loopqc 1.03.

09-3 v6d (replaces v6c): the source plate's dark frame border (top 3, bottom 3, left 7, right 6 px) is gone. The renderer no longer
pastes the original border back, and the plate carries the painting to every edge (C:\gl\code_pc\v03_09_prep6d.py). Each edge strip
continues the band just inside it, slid along the painting's own stroke direction (found per 128 px), so there's no crop, stretch,
mirror chevron or LaMa tone drift. Edge rows/cols now match the next rows in (preview: top 164-166, bottom 81-84, left 132-136, right 107-109).
4 corners at 300 % in v6d_corners_300pct.png. Mac loopqc 1.03.
