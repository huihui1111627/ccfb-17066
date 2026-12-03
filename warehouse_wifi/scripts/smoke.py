"""快速冒烟测试：小规模跑通并打印汇总与对账。"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402
from wifisim import SimConfig, WarehouseLayout, RFModel, Simulator  # noqa: E402
from wifisim.io_utils import dumps_json  # noqa: E402


def main():
    t0 = time.time()
    cfg = SimConfig(duration_s=60, n_clients=30)
    layout = WarehouseLayout(seed=1, band="5g")
    rf = RFModel(layout, cfg.rf, seed=1)
    print("build rf:", round(time.time() - t0, 1), "s; grid", rf.mean_rssi.shape)
    paths = layout.generate_clients(30, cfg.walk_speed_mps)
    print("path lengths avg:", round(sum(p.length() for p in paths) / len(paths), 1), "m")

    sim = Simulator(cfg, layout, rf, paths, record_trace=False, record_logs=False)
    t0 = time.time()
    art = sim.run()
    print("sim 60s x30 clients:", round(time.time() - t0, 1), "s")
    print(dumps_json(art.summary))
    print(dumps_json(art.reconcile))
    labels = {}
    for g in art.gaps:
        labels[g["truth"]] = labels.get(g["truth"], 0) + 1
    print("truth labels:", labels)


if __name__ == "__main__":
    main()
