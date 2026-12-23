"""生成 NMS 和预处理的样本，用来单独核对 JS 实现（tools/validate_node.mjs nms）。

在 github_web/ 下运行（需要显卡：ultralytics 的 NMS 在显卡上走的是和桌面版相同的代码路径）：

    python -B tools/make_nms_cases.py

做法：取真实照片的切片，用 ultralytics 自己的 LetterBox 做出输入，送进导出的 ONNX（onnxruntime）得到原始输出；
再把同一份原始输出交给 ultralytics 的 non_max_suppression（torch，在显卡上）和 scale_boxes，把结果存下来。
JS 那边用同一份像素做预处理、用同一份原始输出做 NMS 和坐标换算，两边逐个比较。
样本写在 tools/_work/nms/（不随站点发布）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
OUT = WEB_DIR / "tools" / "_work" / "nms"

sys.path.insert(0, str(SYSTEM_DIR))

import app_b2 as App  # noqa: E402
from b2 import config as C  # noqa: E402


def main() -> None:
    import cv2
    import onnxruntime as rt
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms, ops

    if not torch.cuda.is_available():
        raise SystemExit("需要显卡：桌面版的 NMS 是在显卡上跑的")
    OUT.mkdir(parents=True, exist_ok=True)
    reg = C.load_registry()
    samples = App.sample_photos(reg)[:3]
    cases = []
    for key, _ in App.model_options():
        model = C.load_model(key)
        yolo = YOLO(str(model.weight_path))
        stride = int(max(yolo.model.stride))
        sess = rt.InferenceSession(str(WEB_DIR / "models" / f"{key}.onnx"), providers=["CPUExecutionProvider"])
        conf = float(model.conf)
        iou = float(model.nms_iou)
        max_det = int(model.per_tile_cap)
        for si, s in enumerate(samples):
            img = cv2.imdecode(np.fromfile(str(s["path"]), np.uint8), cv2.IMREAD_COLOR)
            crop = img[:1800]
            size = model.tiling_size if model.merge == C.NATIVE_V1 else model.imgsz
            variants = {
                "square": crop[0:size, 0:size],  # 正方形的整片
                "wide": crop[0:420, 1200:4000],  # 扁的：照片边缘的切片
                "small": cv2.resize(crop[0:1280, 0:1280], (900, 700), interpolation=cv2.INTER_AREA),  # 小图放大
            }
            for vname, tile in variants.items():
                for batch in (1, 8):  # 一片一批和 8 片一批：ultralytics 在这两种情况下 NMS 的精度不同
                    letterbox = LetterBox((model.imgsz, model.imgsz), auto=True, stride=stride)
                    x = letterbox(image=tile)
                    x = np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
                    raw = sess.run(None, {sess.get_inputs()[0].name: x})[0].astype(np.float32)
                    raw_t = torch.from_numpy(np.repeat(raw, batch, axis=0)).cuda()
                    out = nms.non_max_suppression(raw_t, conf, iou, None, False, max_det=max_det, nc=2, end2end=False, rotated=False, return_idxs=True)
                    dets, idxs = out if isinstance(out, tuple) else (out, None)
                    probs = raw_t[0, 4:, idxs[0]].T.cpu().numpy() if idxs is not None else None
                    pred = dets[0].clone()
                    boxes = ops.scale_boxes(x.shape[2:], pred[:, :4], tile.shape)  # 与 DetectionPredictor.construct_result 相同
                    name = f"{key}_{si}_{vname}_b{batch}"
                    np.asarray(tile)[:, :, ::-1].tofile(OUT / f"{name}.rgb")  # RGB，与网页解码出来的顺序相同
                    x.tofile(OUT / f"{name}.input")
                    raw.tofile(OUT / f"{name}.raw")
                    cases.append(
                        {
                            "name": name,
                            "key": key,
                            "width": int(tile.shape[1]),
                            "height": int(tile.shape[0]),
                            "input_hw": [int(x.shape[2]), int(x.shape[3])],
                            "conf": conf,
                            "iou": iou,
                            "max_det": max_det,
                            "batch": batch,
                            "boxes": boxes.cpu().numpy().astype(float).tolist(),
                            "conf_out": pred[:, 4].cpu().numpy().astype(float).tolist(),
                            "cls": pred[:, 5].cpu().numpy().astype(int).tolist(),
                            "probs": probs.astype(float).tolist() if probs is not None else None,
                        }
                    )
                    print(f"{name}: 输入 {x.shape[2]}×{x.shape[3]}，{len(pred)} 个检出", flush=True)
    (OUT / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    print(f"写出 {OUT}：{len(cases)} 个样本")


if __name__ == "__main__":
    sys.exit(main())
