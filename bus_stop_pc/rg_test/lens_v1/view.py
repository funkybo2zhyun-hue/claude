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
