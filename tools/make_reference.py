"""生成浏览器端推理的参考答案：用 B2 推理系统（桌面版网页用的同一套代码）实际跑一遍，把逐果结果存下来。

在 github_web/ 下运行：

    python -B tools/make_reference.py

- 图片只用 28 张已见开发图（configs/seen28.csv，开发诊断用，不是评价用图），不碰 31 张预留开发图和 2023 外测图；
- 另外造几种尺寸的照片（整图、小图、奇数尺寸、PNG），把切片和补边的各条分支都走到；
- 输出写在 tools/_work/ 下（已加入 .gitignore，不随站点发布）：JPEG 副本给浏览器测试用，原始像素给 Node 测试用。
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # 不往 B2 系统和交付工程里写 __pycache__

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
WORK = WEB_DIR / "tools" / "_work"

sys.path.insert(0, str(SYSTEM_DIR))

import app_b2 as App  # noqa: E402
from b2 import config as C  # noqa: E402
from b2.inputs import UNKNOWN_CAMERA  # noqa: E402


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def record(analyser, image: np.ndarray, camera_id: str) -> dict:
    from strawberry.ripeness import color_features, ripeness_score, scene_brightness  # noqa: PLC0415

    r = analyser.analyse(image, camera_id)
    area = r.area or (0, 0, image.shape[1], image.shape[0])
    crop = image[area[1] : area[3], area[0] : area[2]]
    cfg = analyser.model.app_cfg
    scene_v = scene_brightness(crop)
    fruits = []
    for f in r.fruits:
        a = f.assessment
        # FruitResult 里的占比和得分只保留了 4 位、1 位小数；这里用同一套函数重算一遍，记下未舍入的值
        feats = color_features(crop[a.box[1] : a.box[3], a.box[0] : a.box[2]], cfg.color, scene_v)
        score, color_score = ripeness_score(f.p_ripe, feats["red_ratio"], cfg.score)
        fruits.append(
            {
                "box_global": [float(v) for v in f.box_global],
                "det_score": f.det_score,
                "det_class": f.det_class,
                "p_ripe": f.p_ripe,
                "state": f.state,
                "stage": a.stage,
                "score": float(score),
                "color_score": float(color_score),
                "red_ratio": feats["red_ratio"],
                "deep_red_ratio": feats["deep_red_ratio"],
                "overripe_flag": a.overripe_flag,
            }
        )
    return {
        "mature": r.mature,
        "fruit_boxes": r.fruit_boxes,
        "detection_boxes": r.detection_boxes,
        "tile_count": r.tile_count,
        "notes": list(r.notes),
        "scene_v": scene_v,
        "fruits": fruits,
    }


def main() -> None:
    reg = C.load_registry()
    base = C.REGISTRY_PATH.parent
    seen = rows(base / reg["seen28_manifest"])
    fixtures = WORK / "fixtures"
    raw_dir = WORK / "raw"
    fixtures.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ---- 测试图片：28 张已见开发图的原件 + 几种尺寸的变体 ----
    cases: list[dict] = []
    for r in seen:
        src = (base / r["image"]).resolve()
        dst = fixtures / src.name
        if not dst.is_file():
            shutil.copyfile(src, dst)
        cases.append({"id": src.stem, "file": f"fixtures/{dst.name}", "name": src.name, "camera_id": r["camera_id"], "source_time": r["source_time"].replace("T", " "), "raw": None})

    first = (base / seen[0]["image"]).resolve()
    image = Image.open(first).convert("RGB")
    w, h = image.size

    def derived(case_id: str, name: str, im: Image.Image, camera_id: str, want_raw: bool, **extra) -> None:
        dst = fixtures / name
        im.save(dst, **({"quality": 95} if name.endswith(".jpg") else {}))
        case = {"id": case_id, "file": f"fixtures/{name}", "name": name, "camera_id": camera_id, "source_time": "", "raw": None, **extra}
        if want_raw:
            # 原始像素取保存后重新解码的结果（RGB），与下面参考答案用的输入完全相同
            raw = raw_dir / f"{case_id}.rgb"
            cv2_decode(dst.read_bytes())[:, :, ::-1].tofile(raw)
            case["raw"] = f"raw/{raw.name}"
        cases.append(case)

    # 整图推理（未登记机位）：三套模型的切片都会遇到边缘的小切片
    derived("whole", "IMG_20261218_135341.jpg", image, UNKNOWN_CAMERA, True)
    # 小图（长边不超过 960）：原B 走整图一次推理，另外两套把小图放大
    derived("small", "IMG_20261219_091502.jpg", image.resize((900, 700), Image.BICUBIC), UNKNOWN_CAMERA, True)
    # 近照裁块 1600×2000
    derived("near", "IMG_20261219_101533.jpg", image.crop((1200, 600, 2800, 2600)), UNKNOWN_CAMERA, True)
    # 奇数尺寸 1600×1200 的 PNG（无损：浏览器解码出来的像素应与 OpenCV 完全相同）
    derived("png", "IMG_20261219_110201.png", image.crop((400, 300, 2000, 1500)), UNKNOWN_CAMERA, True)

    # ---- 三套模型各跑一遍 ----
    out = {"note": "由 tools/make_reference.py 生成：桌面版（PyTorch + OpenCV）的输出，用来核对浏览器端的实现。", "images": {}, "results": {}}
    for case in cases:
        info = {k: v for k, v in case.items() if k != "id"}
        decoded = cv2_decode((WORK / case["file"]).read_bytes())
        info["width"] = int(decoded.shape[1])
        info["height"] = int(decoded.shape[0])
        out["images"][case["id"]] = info
    keys = [k for k, _ in App.model_options()]
    for key in keys:
        analyser = App.load_analyser(key)
        res: dict[str, dict] = {}
        for case in cases:
            data = (WORK / case["file"]).read_bytes()
            img = cv2_decode(data)
            res[case["id"]] = record(analyser, img, case["camera_id"])
            print(f"[{key}] {case['id']}: {res[case['id']]['fruit_boxes']} 颗果，{res[case['id']]['mature']} 颗成熟，{res[case['id']]['tile_count']} 片", flush=True)
        out["results"][key] = res
    (WORK / "reference.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"写出 {WORK / 'reference.json'}：{len(cases)} 张图 × {len(keys)} 套模型")


def cv2_decode(data: bytes) -> np.ndarray:
    """与 app_b2.analyse 相同的解码方式。"""
    import cv2  # noqa: PLC0415

    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


if __name__ == "__main__":
    main()
