"""stack v22 (top) / lens-bokeh test (bottom) -> H.264 mp4 + 4 s jpg + QC sheets"""
import subprocess, numpy as np, cv2, os
R = "E:/밤무대_버스정류장_PC/h5bk/run"; OUTD = "E:/밤무대_버스정류장_PC/h5bk/out"; os.makedirs(OUTD, exist_ok=True)
QC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qc", "seq"); os.makedirs(QC, exist_ok=True)
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), 1)
MP4 = os.path.join(OUTD, "H5_v22_vs_lensbokeh_test_v2.mp4")


def label(f, s):
    f = f.copy(); cv2.putText(f, s, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(f, s, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA); return f


enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1320x964", "-r", "30", "-i", "-",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "tmp.mp4"], stdin=subprocess.PIPE, cwd=OUTD)
th = []
for i in range(240):
    a = rd(f"{R}/v22/v_{i:04d}.png"); b = rd(f"{R}/comp/c_{i:04d}.png")
    st = np.vstack([label(a, "v22"), np.full((4, 1320, 3), 40, np.uint8), label(b, "TEST  Blender lens bokeh (85mm f/2, 7 blades) + per-light glow  v2")])
    enc.stdin.write(st.tobytes())
    if i == 120: cv2.imencode(".jpg", st, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(OUTD, "H5_v22_vs_lensbokeh_test_v2_f4s.jpg"))
    if i % 30 == 0: th.append(np.vstack([cv2.resize(a, (440, 160), interpolation=cv2.INTER_AREA), cv2.resize(b, (440, 160), interpolation=cv2.INTER_AREA)]))
enc.stdin.close(); enc.wait()
os.replace(os.path.join(OUTD, "tmp.mp4"), MP4)
cv2.imencode(".png", np.vstack([np.hstack(th[:4]), np.hstack(th[4:8])]))[1].tofile(os.path.join(QC, "thumbs.png"))
print(MP4, round(os.path.getsize(MP4) / 1e6, 1), "MB")
