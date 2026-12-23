"""生成 assets/cameras.json：数据集原图的文件名 → 机位。

在 github_web/ 下运行：

    python -B tools/build_camera_index.py

桌面版页面（app_b2.py）上传文件名是数据集原图的名字时（例如 2024_0419_085313_1748.JPG），
按 ``all/nosplit_data/gsd/<年>/RGB-N/`` 的目录归属查出机位，再套用该机位的观察区。
网页拿不到数据集目录，所以把这张表（只有文件名和机位编号，不含图片）随站点带上，
用的是 B2 系统里同一个函数 b2.inputs.build_camera_index。文件名对应多个机位的不收（桌面版把它们当未登记机位）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # 不往 B2 系统和交付工程里写 __pycache__

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
sys.path.insert(0, str(SYSTEM_DIR))

from b2 import config as C  # noqa: E402
from b2.inputs import build_camera_index  # noqa: E402


def main() -> None:
    root = C.dataset_root()
    index = build_camera_index(root) if root else {}
    single = {name: cams[0] for name, cams in sorted(index.items()) if len(cams) == 1}
    out = {"note": "由 tools/build_camera_index.py 生成：数据集原图的文件名 → 机位，与桌面版 app_b2.py 用的是同一张表。", "cameras": single}
    target = WEB_DIR / "assets" / "cameras.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写出 {target}：{len(single)} 个文件名")


if __name__ == "__main__":
    sys.exit(main())
