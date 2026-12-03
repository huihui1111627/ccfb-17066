"""IO 工具：numpy 安全的 JSON 编解码。"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


class NpJSONEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def dump_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, cls=NpJSONEncoder)


def dumps_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, cls=NpJSONEncoder)
