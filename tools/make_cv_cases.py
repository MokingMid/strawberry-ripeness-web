"""生成 OpenCV 函数输出的样本，用来逐字节核对网页里的 JS 实现（tools/validate_node.mjs）。

在 github_web/ 下运行：

    python -B tools/make_cv_cases.py

样本写在 tools/_work/cv/（不随站点发布）：每个样本一个 JSON 说明加两个原始像素文件。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

WEB_DIR = Path(__file__).resolve().parents[1]
OUT = WEB_DIR / "tools" / "_work" / "cv"

RESIZE_SIZES = [
    (1280, 1280, 960, 960),  # 权重插值：1280 切片缩到 960
    (1280, 1280, 640, 640),  # B_init：正好缩小 2 倍，OpenCV 走面积平均
    (4000, 1800, 320, 144),  # 整图明度中位数的缩小图
    (4000, 1800, 320, 144),
    (400, 1280, 300, 960),  # 边缘的小切片
    (280, 1280, 210, 960),
    (500, 400, 960, 960),  # 小图放大
    (37, 53, 100, 71),
    (641, 480, 640, 640),
    (1280, 520, 960, 390),
    (3000, 4000, 320, 240),
    (1279, 1281, 959, 961),
    (3, 3000, 960, 960),
    (1, 5, 960, 960),
    (5, 1, 960, 960),
]


def main() -> None:
    rng = np.random.default_rng(20261223)
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    for _ in range(10):
        sw, sh, dw, dh = (int(v) for v in rng.integers(20, 1500, 4))
        RESIZE_SIZES.append((sw, sh, dw, dh))

    for i, (sw, sh, dw, dh) in enumerate(RESIZE_SIZES):
        src = rng.integers(0, 256, size=(sh, sw, 3), dtype=np.uint8)
        dst = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LINEAR)
        name = f"resize_{i}"
        src.tofile(OUT / f"{name}.in")
        dst.tofile(OUT / f"{name}.out")
        cases.append({"name": name, "kind": "resize", "sw": sw, "sh": sh, "dw": dw, "dh": dh})

    for i, (w, h) in enumerate([(1234, 777), (7, 5), (3, 3), (3000, 1), (1, 3000), (64, 64), (33, 33), (1, 1), (2, 2)]):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        if i < 2:  # 掺入灰色这些容易出现并列的情况
            target = img.reshape(-1, 3)[::2]
            target[:, 1] = target[:, 0]
            target[:, 2] = target[:, 0]
        name = f"hsv_{i}"
        img.tofile(OUT / f"{name}.in")
        cv2.cvtColor(img, cv2.COLOR_RGB2HSV).tofile(OUT / f"{name}.out")
        cases.append({"name": name, "kind": "hsv", "w": w, "h": h})

    for i, (w, h) in enumerate([(320, 144), (320, 93), (7, 9), (1, 300), (300, 1), (5, 5), (320, 1), (640, 480)]):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        name = f"gray_{i}"
        img.tofile(OUT / f"{name}.in")
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray.tofile(OUT / f"{name}.out")
        cases.append({"name": name, "kind": "gray", "w": w, "h": h, "mean": float(gray.mean()), "lap_var": float(cv2.Laplacian(gray, cv2.CV_64F).var())})

    (OUT / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    print(f"写出 {OUT}：{len(cases)} 个样本（OpenCV {cv2.__version__}）")


if __name__ == "__main__":
    sys.exit(main())
