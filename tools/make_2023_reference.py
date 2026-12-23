"""生成 2023 年外部测试图的参考答案，用来核对网页端按全图口径分析 2023 照片的结果。

在 github_web/ 下运行：

    python -B tools/make_2023_reference.py

参考答案的来源：
- 权重插值、B_init：直接读 B2 交给 B3 的最终评分结果包（只读，不改不删）里的 external2023 运行，也就是 B3 打分用的那批
  桌面版结果（注册表里的 *_2023full 配置）。不重新推理。
- 原B：注册表里没有 baseline_demo_2023full，结果包里没有它的全图口径结果。所以在内存里给 baseline_demo 加上同一个
  2023 观察区（不改注册表文件、不写任何文件），用桌面版跑一遍选中的照片。
测试照片从数据集原图复制到 tools/_work/fixtures/（不入库）。选出的是每个机位、每个拍摄日期的第一张，共 9 张。
参考答案写在 tools/_work/reference_2023.json，格式与 make_reference.py 的 reference.json 相同。
"""

from __future__ import annotations

import csv
import dataclasses
import json
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

sys.dont_write_bytecode = True  # 不往 B2 系统和交付工程里写 __pycache__

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
PACKAGE = WEB_DIR.parent / "B2_交B3_最终评分结果包_20261222" / "runs"
WORK = WEB_DIR / "tools" / "_work"

sys.path.insert(0, str(SYSTEM_DIR))

from add_2023_area import areas_2023  # noqa: E402
from b2 import config as C  # noqa: E402
from b2.inference import ImageAnalyser  # noqa: E402
from make_reference import cv2_decode, record  # noqa: E402

# 结果包里的运行目录 → 网页上的模型
RUNS = {"external2023_candidate_interpolated_960": "candidate_interpolated_960", "external2023_baseline_eval_B_init": "baseline_eval_B_init"}


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(manifest: list[dict]) -> list[dict]:
    """每个机位、每个拍摄日期的第一张（3 个机位 × 3 个日期 = 9 张）。"""
    picked: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
    for r in manifest:
        picked.setdefault((r["camera_id"], r["source_time"][:10]), r)
    return list(picked.values())


def from_package(run: Path, key: str, images: list[dict]) -> dict[str, dict]:
    """从结果包的逐果表读出一个模型在所选照片上的结果。"""
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))
    model = C.load_model(key + "_2023full")
    size = model.tiling_size if model.merge == C.NATIVE_V1 else model.imgsz
    from strawberry.detector import tile_coords  # noqa: PLC0415

    per_image = {r["image_id"]: r for r in rows(run / "per_image.csv")}
    fruit_rows = rows(run / "per_fruit.csv")
    extra = {(r["image_id"], r["fruit_index"]): r for r in rows(run / "per_fruit_extra.csv")}
    if len(extra) != len(fruit_rows):
        raise SystemExit(f"{run.name}: per_fruit.csv 有 {len(fruit_rows)} 行，per_fruit_extra.csv 有 {len(extra)} 行")
    by_image: dict[str, list[dict]] = {}
    for r in fruit_rows:
        e = extra[(r["image_id"], r["fruit_index"])]
        by_image.setdefault(r["image_id"], []).append(
            {
                "box_global": [float(r[k]) for k in ("x1", "y1", "x2", "y2")],
                "det_score": float(r["det_score"]),
                "det_class": int(e["det_class"]),
                "p_ripe": float(e["p_ripe"]),
                "state": r["state"],
                "stage": e["stage"],
                "score": float(e["score"]),  # 结果包里只保留 1 位小数
                "red_ratio": float(json.loads(r["color_features"])["red_ratio"]),  # 4 位小数
            }
        )
    out = {}
    for im in images:
        image_id = im["image_id"]
        info = per_image[image_id]
        if info["observation_area"].replace(" ", "") != "[0,0,4000,3000]" or info["error_flag"]:
            raise SystemExit(f"{run.name}: {image_id} 的观察区或状态不对：{info}")
        out[Path(image_id).name] = {
            "mature": int(info["predicted_mature_count"]),
            "fruit_boxes": int(info["fruit_boxes"]),
            "detection_boxes": int(info["detection_boxes"]),
            "tile_count": len(tile_coords(int(im["height"]), int(im["width"]), size, model.tile_overlap)),
            "notes": [],
            "source": f"{run.name}（注册表配置 {key}_2023full，模型版本 {info['model_version']}）",
            "fruits": by_image.get(image_id, []),
        }
    print(f"[{key}] 从结果包读入 {len(out)} 张：{meta.get('model_key', meta.get('model', ''))}", flush=True)
    return out


def desktop_full_image(key: str, images: list[dict]) -> dict[str, dict]:
    """桌面版：在内存里给模型加上 2023 的观察区后跑一遍（注册表文件不动）。"""
    base = C.load_model(key)
    areas, info = areas_2023(key)
    model = dataclasses.replace(base, spec=dataclasses.replace(base.spec, areas={**base.spec.areas, **{c: tuple(a) for c, a in areas.items()}}))
    analyser = ImageAnalyser(model)
    out = {}
    for im in images:
        img = cv2_decode((WORK / "fixtures" / im["name"]).read_bytes())
        out[Path(im["image_id"]).name] = record(analyser, img, im["camera_id"])
        r = out[Path(im["image_id"]).name]
        print(f"[{key}] {im['name']}: {r['fruit_boxes']} 颗果，{r['mature']} 颗成熟，{r['tile_count']} 片", flush=True)
    for r in out.values():
        r["source"] = f"桌面版本次运行（{key} 加上注册表版本 {info['version']} 的 2023 观察区，仅在内存里）"
    return out


def main() -> None:
    fixtures = WORK / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    manifest = rows(PACKAGE / "external2023_candidate_interpolated_960" / "input_manifest.csv")
    images = select(manifest)
    for im in images:
        im["name"] = Path(im["image"]).name
        dst = fixtures / im["name"]
        if not dst.is_file():
            shutil.copyfile(im["image"], dst)  # 从数据集原样复制，只读源文件
    out = {"note": "由 tools/make_2023_reference.py 生成：2023 外部测试图按全图口径 [0,0,4000,3000] 的桌面版结果，用来核对网页端。", "images": {}, "results": {}}
    for im in images:
        out["images"][Path(im["image_id"]).name] = {
            "file": f"fixtures/{im['name']}",
            "name": im["name"],
            "camera_id": im["camera_id"],
            "source_time": im["source_time"].replace("T", " "),
            "width": int(im["width"]),
            "height": int(im["height"]),
        }
    for run, key in RUNS.items():
        out["results"][key] = from_package(PACKAGE / run, key, images)
    out["results"]["baseline_demo"] = desktop_full_image("baseline_demo", images)
    (WORK / "reference_2023.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"写出 {WORK / 'reference_2023.json'}：{len(images)} 张 2023 照片 × {len(out['results'])} 套模型")


if __name__ == "__main__":
    sys.exit(main())
