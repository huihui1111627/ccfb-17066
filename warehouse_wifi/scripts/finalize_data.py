"""实验后处理：把旧版产物补齐为当前网页所需格式。

- 由 gaps.json 生成精简的 gap_summary.json，然后删除庞大的 gaps.json
- 用最新双场景诊断逻辑重建 diagnosis.json / controller_log.json
主实验脚本 run_experiments.py 已内置这些步骤，本脚本仅用于兼容中途升级的旧产物。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402

from wifisim.io_utils import dump_json  # noqa: E402
from run_diagnosis import main as run_diag  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "web", "data")


def main():
    gaps_path = os.path.join(DATA_DIR, "gaps.json")
    if os.path.exists(gaps_path):
        with open(gaps_path, encoding="utf-8") as f:
            gaps = json.load(f)
        by_truth = {}
        for g in gaps:
            by_truth.setdefault(g["truth"], []).append(g["duration_ms"])
        summary = {
            truth: dict(
                count=len(v),
                mean_ms=round(float(np.mean(v)), 1),
                p50_ms=round(float(np.percentile(v, 50)), 1),
                p95_ms=round(float(np.percentile(v, 95)), 1),
                max_ms=round(float(np.max(v)), 1),
                total_s=round(float(np.sum(v)) / 1000.0, 2))
            for truth, v in sorted(by_truth.items())
        }
        dump_json(summary, os.path.join(DATA_DIR, "gap_summary.json"))
        os.remove(gaps_path)
        print("gap_summary.json generated; gaps.json removed")
    else:
        print("gaps.json absent, skip")
    run_diag()


if __name__ == "__main__":
    main()
