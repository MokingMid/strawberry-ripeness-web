"""给网页的三套模型登记 2023 机位的观察区（全图口径 [0, 0, 4000, 3000]）。

背景：B3《前端查看2023需求》（2026-12-23）要求前端直接允许分析 2023 年的外部测试图，不拦截、不加开关，
2023 用全图口径，对应桌面版注册表里的 *_2023full 配置（同一份权重和推理参数，只换了观察区）。

在 github_web/ 下运行：

    python -B tools/add_2023_area.py

做法：观察区不是手抄的，从 B2 推理系统的注册表读出来。
- 注册表里有 <key>_2023full 的（权重插值、B_init）：先核对它的权重和全部推理参数与 <key> 完全相同，再取它的观察区；
- 注册表里没有 baseline_demo_2023full（原B 是演示默认，2023 外测评分用的是另一个评价参照配置）：观察区取上面两条
  *_2023full 登记的同一个版本（external2023_full_image_v1），原B 的权重和推理参数不变。
结果写进 models/models.json：每个模型的 observation_area 里多出 2023_RGB-1/2/3，由 observation_area_2023 记着来源。
tools/build_models.py 重新生成 models.json 时也会做同样的合并。
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.dont_write_bytecode = True  # 不往 B2 系统和交付工程里写 __pycache__

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
MODELS_JSON = WEB_DIR / "models" / "models.json"

sys.path.insert(0, str(SYSTEM_DIR))

from b2 import config as C  # noqa: E402

# 与推理结果有关的全部参数（观察区除外）：<key> 和 <key>_2023full 必须逐项相同，才能只换观察区
PARAMS = (
    "imgsz",
    "conf",
    "nms_iou",
    "merge_iou",
    "tile_size",
    "tile_overlap",
    "tiling_size",
    "tile_batch",
    "merge",
    "per_tile_cap",
    "global_cap",
    "min_box",
    "classes",
    "weight_sha256",
)


def params_of(model: C.LoadedModel) -> tuple:
    return tuple(getattr(model, name) for name in PARAMS) + (json.dumps(model.app_cfg.to_dict(), sort_keys=True),)


def areas_2023(key: str) -> tuple[dict, dict]:
    """返回 ({机位: [x1, y1, x2, y2]}, 说明)。"""
    full_key = key + "_2023full"
    registered = {e.key for e in C.list_models()}
    base = C.load_model(key)
    if full_key in registered:
        full = C.load_model(full_key)
        if params_of(full) != params_of(base):
            raise SystemExit(f"{full_key} 的权重或推理参数与 {key} 不相同，不能只换观察区")
        areas = {cam: list(a) for cam, a in full.observation_area.items()}
        if {cam: tuple(a) for cam, a in base.observation_area.items()}.keys() & areas.keys():
            raise SystemExit(f"{key} 和 {full_key} 的观察区有重复的机位")
        return areas, {
            "registry_key": full_key,
            "version": full.observation_area_version,
            "source": str(full.spec.extras.get("observation_area_source") or "B2 注册表"),
        }
    # 注册表里没有这一条的：用其它 *_2023full 登记的同一个观察区版本
    versions = {}
    for other in sorted(registered):
        if not other.endswith("_2023full"):
            continue
        full = C.load_model(other)
        versions.setdefault(
            (full.observation_area_version, json.dumps({cam: list(a) for cam, a in sorted(full.observation_area.items())})),
            [],
        ).append(other)
    if len(versions) != 1:
        raise SystemExit(f"注册表里的 *_2023full 配置观察区不一致：{list(versions)}")
    (version, areas_json), keys = next(iter(versions.items()))
    return json.loads(areas_json), {
        "registry_key": None,
        "version": version,
        "source": f"注册表里没有 {full_key}；观察区取自已登记的 {'、'.join(keys)}（版本 {version}）。{key} 的权重和推理参数不变。",
    }


def merge_2023(entry: dict) -> dict:
    """把 2023 机位的观察区合并进 models.json 里的一个模型条目（原地修改并返回）。"""
    areas, info = areas_2023(entry["key"])
    entry["observation_area"] = {**entry["observation_area"], **areas}
    entry["observation_area_2023"] = {"cameras": areas, **info}
    return entry


def main() -> None:
    data = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    for entry in data["models"]:
        merge_2023(entry)
        print(f"[{entry['key']}] 2023 观察区：{entry['observation_area_2023']['cameras']}　来源：{entry['observation_area_2023']['source'][:60]}", flush=True)
    data["updated"] = date.today().isoformat()
    data["note"] = (
        data["note"].split("2023 年的外部测试图")[0].rstrip()
        + " 2023 年的外部测试图按全图口径 [0, 0, 4000, 3000] 分析（B3《前端查看2023需求》，2026-12-23），"
        "观察区对应桌面版注册表里的 *_2023full 配置，来源记在每个模型的 observation_area_2023 里。"
    )
    MODELS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已更新 {MODELS_JSON}")


if __name__ == "__main__":
    sys.exit(main())
