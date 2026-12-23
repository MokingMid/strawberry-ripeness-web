"""把桌面版页面上的示例照片放进网页：原样复制到 samples/，并写出 samples/samples.json。

在 github_web/ 下运行（需要桌面版的 B2 推理系统在上一级目录）：

    python -B tools/add_samples.py

示例照片和桌面版 app_b2.py 的 sample_photos() 取的是同一批：插值版交付自带的 5 张冒烟图（已见的开发图），
路径和机位取自 configs/seen28.csv。照片文件原样复制，不做任何修改（文件内容与数据集里的逐字节相同）。
页面打开时读到 samples/samples.json，左侧就会出现“示例照片”按钮，按钮下面写着照片的出处和许可。

网页是公开的：示例照片来自 TU Delft 的公开数据集（CC BY-NC-ND 4.0），要求署名、非商业、不改动后分发，
所以 samples.json 里带着出处说明，页面上必须显示。换别的照片之前先确认它的许可允许公开。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
OUT = WEB_DIR / "samples"

sys.path.insert(0, str(SYSTEM_DIR))

import app_b2 as App  # noqa: E402
from b2 import config as C  # noqa: E402

SOURCE = {
    "creators": "Junhan Wen, Camiel Verschoor, Thomas Abeel, Mathijs M. M. de Weerdt",
    "title": 'Extension of "The Growing Strawberries Dataset"',
    "publisher": "4TU.ResearchData",
    "year": 2025,
    "doi": "10.4121/73424098-2e29-4cc0-9fb2-86e379c8ced0.v1",
    "url": "https://doi.org/10.4121/73424098-2e29-4cc0-9fb2-86e379c8ced0.v1",
    "licence": "CC BY-NC-ND 4.0",
    "licence_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    reg = C.load_registry()
    photos = App.sample_photos(reg)
    if not photos:
        raise SystemExit("没有找到示例照片（检查桌面版的 configs/seen28.csv 和冒烟清单）")
    OUT.mkdir(parents=True, exist_ok=True)
    samples = []
    for i, p in enumerate(photos, 1):
        src = Path(p["path"])
        dst = OUT / p["name"]
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        digest = sha256(src)
        if sha256(dst) != digest:
            raise SystemExit(f"{dst.name} 复制后与原文件不一致")
        samples.append(
            {
                "name": p["name"],
                "camera_id": p["camera_id"],
                "source_time": p["source_time"],
                "sha256": digest,
                "bytes": dst.stat().st_size,
            }
        )
        print(f"示例 {i}：{p['name']}　机位 {p['camera_id']}　{p['source_time']}　{dst.stat().st_size / 1e6:.2f} MB", flush=True)
    attribution = (
        f"示例照片来自 {SOURCE['creators']} 的《{SOURCE['title']}》"
        f"（{SOURCE['publisher']}，{SOURCE['year']}，DOI {SOURCE['doi']}，许可 {SOURCE['licence']}），原样使用，未作修改。"
    )
    data = {
        "generated": "2026-12-23",
        "note": "网页左侧“示例照片”用的清单，由 tools/add_samples.py 生成。照片原样复制自课程数据集，出处和许可见 source；页面上要显示 attribution。",
        "attribution": attribution,
        "attribution_url": SOURCE["url"],
        "source": SOURCE,
        "samples": samples,
    }
    (OUT / "samples.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写出 {OUT / 'samples.json'}：{len(samples)} 张示例照片")


if __name__ == "__main__":
    sys.exit(main())
