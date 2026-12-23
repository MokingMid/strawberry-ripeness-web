"""生成网页用的模型：三份权重的 ONNX，以及 models.json（网页推理要用的全部参数）。

在 github_web/ 下运行：

    python -B tools/build_models.py

- 推理参数不是手抄的：用 B2 系统自己的加载器（configs/models.json 注册表 → B1 的配置文件）读出来，
  与桌面版网页 app_b2.py 用的是同一套，每个数都能追溯到 B1 的配置文件。
- 导出前先把权重复制到系统临时目录（纯英文路径）再导出：导出文件写在权重旁边，交付目录里不能写东西。
- fp32、输入的高宽不写死（桌面版对不是正方形的切片只补边到最小矩形，输入就不一定是正方形）、opset 17、
  不做图简化（本机没有 onnxslim）。
- 导出后用 PyTorch 和 onnxruntime 各跑一遍同样的切片（正方形的、扁的、放大的都有），比较模型的原始输出，结果写进 models.json。
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.dont_write_bytecode = True  # 不往 B2 系统和交付工程里写 __pycache__

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
MODELS_DIR = WEB_DIR / "models"
OPSET = 17  # onnxruntime-web 的 wasm 和 WebGPU 都稳定支持

sys.path.insert(0, str(SYSTEM_DIR))

import app_b2 as App  # noqa: E402  WEB_MODELS：网页上的三套模型和显示名，与桌面版保持一致
from add_2023_area import merge_2023  # noqa: E402
from b2 import config as C  # noqa: E402
from b2.runtime import sha256_file  # noqa: E402


def export_onnx(weight: Path, imgsz: int, work: Path) -> tuple[Path, Path]:
    """导出一份权重。返回 (ONNX 文件, 临时目录里的权重副本)。"""
    from ultralytics import YOLO

    local = work / weight.name
    shutil.copyfile(weight, local)
    YOLO(str(local)).export(
        format="onnx", imgsz=imgsz, batch=1, opset=OPSET, simplify=False, dynamic=True, half=False, nms=False, device="cpu", verbose=False
    )
    out = local.with_suffix(".onnx")
    if not out.is_file():
        raise FileNotFoundError(f"没有生成 ONNX：{out}")
    return out, local


def inspect(onnx_path: Path) -> dict:
    import onnx

    model = onnx.load(str(onnx_path))
    graph = model.graph

    def shape(value) -> list:
        return [d.dim_value if d.dim_value else d.dim_param for d in value.type.tensor_type.shape.dim]

    return {
        "input": shape(graph.input[0]),
        "output": shape(graph.output[0]),
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
    }


def check_against_torch(pt: Path, onnx_path: Path, model: C.LoadedModel, images: list[Path]) -> dict:
    """同一批切片分别送进 PyTorch 和 onnxruntime，比较原始输出（框坐标和类别得分）。"""
    import cv2
    import numpy as np
    import onnxruntime as rt
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox

    from strawberry.detector import tile_coords

    yolo = YOLO(str(pt))
    net = yolo.model.fuse().eval()  # 导出的图是融合了 BN 的，这里也用融合后的比较
    names = [yolo.names[i] for i in sorted(yolo.names)]
    if names != list(model.classes):
        raise SystemExit(f"权重的类别 {names} 与配置的 {model.classes} 不一致")
    sess = rt.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    stride = int(max(net.stride))
    imgsz = model.imgsz
    if model.merge == C.NATIVE_V1:
        size = model.tiling_size
    else:
        size = imgsz
    worst = {"box": 0.0, "score": 0.0}
    tiles = 0
    shapes = set()

    def compare(tile_bgr: np.ndarray) -> None:
        nonlocal tiles
        letterbox = LetterBox((imgsz, imgsz), auto=True, stride=stride)
        x = letterbox(image=tile_bgr)
        x = np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        with torch.inference_mode():
            from_torch = net(torch.from_numpy(x))[0].numpy()
        from_onnx = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        if from_torch.shape != from_onnx.shape:
            raise ValueError(f"输出形状不同：PyTorch {from_torch.shape}，ONNX {from_onnx.shape}")
        diff = np.abs(from_torch - from_onnx)
        worst["box"] = max(worst["box"], float(diff[:, :4].max()))  # 框坐标：输入图上的像素
        worst["score"] = max(worst["score"], float(diff[:, 4:].max()))  # 类别得分：0–1
        shapes.add((x.shape[2], x.shape[3]))
        tiles += 1

    for path in images:
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = tile_coords(img.shape[0], img.shape[1], size, model.tile_overlap)[0]
        tile = img[y0:y1, x0:x1]
        compare(tile)  # 正方形的整片
        compare(tile[: tile.shape[0] * 3 // 8])  # 扁的：照片边缘的切片
        compare(cv2.resize(tile, (900, 700), interpolation=cv2.INTER_AREA))  # 小图放大
    return {"tiles": tiles, "input_shapes": sorted(shapes), "box_max_abs_diff_px": worst["box"], "score_max_abs_diff": worst["score"], "weight_classes": names}


def main() -> None:
    labels = dict(App.model_options())
    if not labels:
        raise SystemExit("注册表里没有可用的模型配置")
    reg = C.load_registry()
    samples = App.sample_photos(reg)[:2]  # 校验用的真实切片
    if not samples:
        raise SystemExit("找不到示例照片，无法做导出校验")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    with tempfile.TemporaryDirectory(prefix="b2_onnx_") as tmp:  # 系统临时目录：路径里没有中文
        work = Path(tmp)
        for key, label in labels.items():
            model = C.load_model(key)
            print(f"[{key}] 导出 {model.weight_path.name}（输入 {model.imgsz}）…", flush=True)
            onnx_path, pt = export_onnx(model.weight_path, model.imgsz, work)
            info = inspect(onnx_path)
            if info["input"] != ["batch", 3, "height", "width"]:
                raise SystemExit(f"[{key}] ONNX 的输入形状不对：{info['input']}")
            check = check_against_torch(pt, onnx_path, model, [s["path"] for s in samples])
            target = MODELS_DIR / f"{key}.onnx"
            shutil.copyfile(onnx_path, target)
            cfg = model.app_cfg.to_dict()
            print(
                f"    {target.name}  {target.stat().st_size / 1e6:.1f} MB  输出 {info['output']}"
                f"  输入形状 {len(check['input_shapes'])} 种  与 PyTorch 的最大差：框 {check['box_max_abs_diff_px']:.2e} 像素，"
                f"类别得分 {check['score_max_abs_diff']:.2e}",
                flush=True,
            )
            entries.append(
                {
                    "key": key,
                    "label": label,
                    "file": target.name,
                    "sha256": sha256_file(target),
                    "bytes": target.stat().st_size,
                    "input": info["input"],
                    "output": info["output"],
                    "source": {
                        "weight": model.weight_path.name,
                        "weight_sha256": model.weight_sha256,
                        "model_version": model.version,
                        "config_version": model.config_version,
                        "config_file": model.config_path.name,
                        "config_sha256": model.config_sha256,
                    },
                    "export": {"format": "onnx", "opset": OPSET, "half": False, "dynamic": True, "simplify": False, "nms": False, "device": "cpu"},
                    "check": check,
                    "imgsz": model.imgsz,
                    "conf": model.conf,
                    "nms_iou": model.nms_iou,
                    "merge_iou": model.merge_iou,
                    "merge": model.merge,
                    "tile_size": model.tile_size,
                    "tile_overlap": model.tile_overlap,
                    "tiling_size": model.tiling_size,
                    "tile_batch": model.tile_batch,
                    "per_tile_cap": model.per_tile_cap,
                    "global_cap": model.global_cap,
                    "min_box": model.min_box,
                    "classes": list(model.classes),
                    "observation_area": {cam: list(area) for cam, area in model.observation_area.items()},
                    "color": cfg["color"],
                    "score": cfg["score"],
                    "decision": cfg["decision"],
                }
            )
    out = {
        "generated": date.today().isoformat(),
        "note": "网页（index.html）用的模型清单，由 tools/build_models.py 生成，不要手改。"
        "推理参数取自 B2 推理系统的注册表 configs/models.json 和它引用的 B1 配置文件，与桌面版网页 app_b2.py 相同；"
        "权重是 B1 交付的同一份权重导出的 ONNX（fp32，数值不变），source 里记着原权重和配置的指纹。"
        " 2023 年的外部测试图按全图口径 [0, 0, 4000, 3000] 分析（B3《前端查看2023需求》，2026-12-23），"
        "观察区对应桌面版注册表里的 *_2023full 配置，来源记在每个模型的 observation_area_2023 里。",
        "first_selected": entries[0]["key"],
        "models": entries,
    }
    for entry in entries:  # 2023 机位的观察区（与 tools/add_2023_area.py 相同）
        merge_2023(entry)
    (MODELS_DIR / "models.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写出 {MODELS_DIR / 'models.json'}")


if __name__ == "__main__":
    main()
