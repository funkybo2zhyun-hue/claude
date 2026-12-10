import os, sys; os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2, numpy as np
def rd(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)[..., :3]
def disp(lin):
    x = np.maximum(lin, 0); y = np.where(x < 0.8, x, 0.8 + 0.2 * (1 - np.exp(-(x - 0.8) / 0.2)))
    return (np.power(y, 1 / 2.2) * 255 + 0.5).astype(np.uint8)
if __name__ == "__main__":
    a = rd(sys.argv[1]); print(a.shape, a.max(), np.percentile(a, [50, 99.9]))
    cv2.imwrite(sys.argv[2], disp(a))


def disp_cp(lin, knee=0.40, cap_disp=0.92):
    """colour-preserving display: the brightest channel goes through a soft shoulder that never passes cap_disp
    (display), all three channels are scaled by the same factor -> an orange light stays orange instead of
    clipping to white; below the knee nothing changes."""
    x = np.maximum(lin, 0); m = x.max(2)
    cap = cap_disp ** 2.2
    m2 = np.where(m < knee, m, knee + (cap - knee) * (1 - np.exp(-(m - knee) / (cap - knee))))
    y = x * (m2 / np.maximum(m, 1e-6))[..., None]
    return (np.power(y, 1 / 2.2) * 255 + 0.5).astype(np.uint8)
