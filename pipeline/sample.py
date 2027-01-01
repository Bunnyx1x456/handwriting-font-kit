"""python3 pipeline/sample.py 173 405 ...  -> work/view/samples.png: samples with a ruler (x from the first ink column, y from the writing line).
These are the coordinates for TOUCH, ADD, CROP, BOT in selection.py."""

import sys
import cfg
import cv2
import numpy as np
from glyphs import SAM, S
from osdep import imwrite


def view(ids, out, z=9, per=4, box=(-14, -32, 62, 66)):
    T = []
    for i in ids:
        s = SAM[i]
        x0, y0, x1, y1 = box
        W = (x1 - x0) * z
        H = (y1 - y0) * z
        g = np.clip(1 - s["f"].astype(np.float32) * 0.42, 0, 1)
        g = np.where(s["mask"], g, 1 - (1 - g) * 0.45) * 255
        k = z / S
        v = cv2.cvtColor(
            cv2.warpAffine(
                g.astype(np.float32),
                np.float32([[k, 0, -(x0 * z) - s["cl"] * k], [0, k, y1 * z - s["base"] * k]]),
                (W, H),
                borderValue=255,
                flags=cv2.INTER_LINEAR,
            ).astype(np.uint8),
            cv2.COLOR_GRAY2BGR,
        )
        for x in range(x0 - x0 % 5, x1, 5):
            X = (x - x0) * z
            v[:, X] = (v[:, X] * 0.6 + np.array((90, 90, 255) if x % 10 == 0 else (255, 205, 160)) * 0.4).astype(
                np.uint8
            )
            if x % 10 == 0:
                cv2.putText(v, str(x), (X + 1, 10), 0, 0.36, (0, 0, 200), 1, cv2.LINE_AA)
        for y in range(y0 - y0 % 5 + 5, y1, 5):
            Y = (y1 - y) * z
            v[Y] = (v[Y] * 0.6 + np.array((90, 90, 255) if y % 10 == 0 else (255, 205, 160)) * 0.4).astype(np.uint8)
            if y % 10 == 0:
                cv2.putText(v, str(y), (1, Y - 1), 0, 0.36, (0, 0, 200), 1, cv2.LINE_AA)
        cv2.putText(v, str(i), (40, H - 6), 0, 0.6, (0, 130, 0), 1, cv2.LINE_AA)
        T.append(cv2.copyMakeBorder(v, 0, 4, 0, 4, cv2.BORDER_CONSTANT, value=(80, 80, 80)))
    while len(T) % per:
        T.append(np.full_like(T[0], 225))
    im = np.vstack([np.hstack(T[i : i + per]) for i in range(0, len(T), per)])
    imwrite(out, im)
    print(out, im.shape)


if __name__ == "__main__":
    view([int(v) for v in sys.argv[1:]], cfg.path("work", "view", "samples.png"))
