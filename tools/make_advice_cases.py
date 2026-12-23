"""生成采摘建议的样本，用来核对 JS 实现（tools/validate_node.mjs advice）。

在 github_web/ 下运行：

    python -B tools/make_advice_cases.py

做法：取各种（总果数、成熟果数、成熟得分、两个下限）的组合，用桌面版的 b2/advice.py 算出类型、标题和说明，存到 tools/_work/advice/。
JS 那边用同样的输入算一遍，逐字比较。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

WEB_DIR = Path(__file__).resolve().parents[1]
SYSTEM_DIR = WEB_DIR.parent / "B2_推理系统"
OUT = WEB_DIR / "tools" / "_work" / "advice"

sys.path.insert(0, str(SYSTEM_DIR))

from b2 import advice as A  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    score_sets = [[], [86.5], [89.0, 86.25], [60.0], [59.96], [66.875, 1.5, 99.9], [87.55, 87.65], [0.004, 100.0]]
    limits = [0.0, 0.05, 0.3, 0.5, 0.55, 0.125, 1 / 3]
    ripes = [0, 5, 60, 60.0, 65, 87, 87.5, 100]
    for total in [0, 1, 2, 3, 4, 7, 8, 13]:
        for mature in range(0, min(total, 8) + 1):
            for scores in score_sets:
                if len(scores) != mature:
                    continue
                for ratio_min in limits:
                    for ripeness_min in ripes:
                        cases.append(
                            {
                                "total": total,
                                "mature": mature,
                                "ripe_scores": scores,
                                "ratio_min": ratio_min,
                                "ripeness_min": ripeness_min,
                                "want": list(
                                    A.pick_advice(
                                        total=total, mature=mature, ripe_scores=scores, ratio_min=ratio_min, ripeness_min=ripeness_min
                                    )
                                ),
                            }
                        )
    # 标准说明：两个滑块上的各个取值
    rules = [
        {"ratio_min": pct / 100, "ripeness_min": ripe, "text": A.describe_rule(ratio_min=pct / 100, ripeness_min=ripe)}
        for pct in range(0, 101, 5)
        for ripe in (0, 5, 60, 60.0, 65, 100)
    ]
    (OUT / "cases.json").write_text(json.dumps({"cases": cases, "rules": rules}), encoding="utf-8")
    print(f"写出 {OUT}：{len(cases)} 个建议样本，{len(rules)} 条标准说明")


if __name__ == "__main__":
    sys.exit(main())
