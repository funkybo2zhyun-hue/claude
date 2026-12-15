# 바람의 노래 최종 (재현 OK 12/15: ①②③④⑤⑦)
2640x960, 60fps, 1694 frames = 28.23 s seamless forward loop (16 bars @ 68 BPM). HEVC masters, CRF 14.
On the PC: HAP encode each master into F:\연말\바람의 노래\ (CPU only, no GPU):
  ffmpeg -i 바람의노래_N_xxx_master.mp4 -c:v hap -chunks 8 -an F:\연말\바람의 노래\바람의노래_N_xxx_HAP.mov
Check: 1694 frames, 60 fps, 2640x960; play the loop point in mpv. Then delete this clone's mp4s.
⑥-1/⑥-2 come later after his OK.
