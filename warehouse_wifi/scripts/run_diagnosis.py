"""仅重跑任务 4（日志诊断，双场景合并），供主实验跑完后补数据。"""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from wifisim import SimConfig  # noqa: E402
from wifisim.experiments import build_world, run_once  # noqa: E402
from wifisim.diagnoser import LogDiagnoser  # noqa: E402
from wifisim.io_utils import dump_json  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "web", "data")


def main():
    cfg = SimConfig(duration_s=300.0, n_clients=120, seed=42)
    layout, rf, paths = build_world(cfg, band="5g", tx_power_dbm=17.0, seed=42)

    cfg_a = replace(cfg, auth=replace(cfg.auth, mode="full", radius_oneway_ms=120.0),
                    roam=replace(cfg.roam, sticky=False))
    cfg_b = replace(cfg, auth=replace(cfg.auth, mode="fast", radius_oneway_ms=40.0),
                    roam=replace(cfg.roam, sticky=True))
    art_a = run_once(cfg_a, layout, rf, paths, record_trace=False, record_logs=True)
    art_b = run_once(cfg_b, layout, rf, paths, record_trace=False, record_logs=True)

    shift = cfg.duration_s
    log_b = [dict(e, ts=e["ts"] + shift) for e in art_b.controller_log]
    gaps_b = [dict(g, ts_start=g["ts_start"] + shift, ts_end=g["ts_end"] + shift)
              for g in art_b.gaps]
    merged_log = art_a.controller_log + log_b
    merged_gaps = art_a.gaps + gaps_b

    diagnoser = LogDiagnoser(merged_log, cfg.roam.scan_interval_s)
    confusion = diagnoser.confusion_matrix(merged_gaps)
    dump_json(dict(
        confusion=confusion,
        controller_view=diagnoser.controller_view_summary(),
        truth_distribution={l: sum(1 for g in merged_gaps if g["truth"] == l)
                            for l in set(g["truth"] for g in merged_gaps)},
        scenario=dict(
            A="完整 EAP + RADIUS 单向 120ms + 普通终端",
            B="802.11r 快速切换 + 粘终端（日志时间整体后移 %ds 拼接）" % shift),
        summary=dict(A=art_a.summary, B=art_b.summary),
    ), os.path.join(DATA_DIR, "diagnosis.json"))
    dump_json(merged_log[:4000], os.path.join(DATA_DIR, "controller_log.json"))
    print("accuracy:", confusion["accuracy"])
    print("recall:", confusion["recall_by_truth"])
    print("truth:", {l: sum(1 for g in merged_gaps if g["truth"] == l)
                     for l in set(g["truth"] for g in merged_gaps)})


if __name__ == "__main__":
    main()
