"""主实验编排：跑全部任务并把结果写到 web/data/。

任务 1：布局/AP 配置 + 每条拣货路径的切换次数、断流时长、死角
任务 2：三种认证方式 × RADIUS 延迟扫描的语音质量对比
任务 3：漫游门限 × 扫描间隔网格（含粘终端），观察乒乓
任务 4：仅用控制器日志的诊断器，与仿真真值做混淆矩阵
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402

from wifisim import SimConfig  # noqa: E402
from wifisim.experiments import build_world, run_once, auth_sweep, roam_sweep, baseline  # noqa: E402
from wifisim.diagnoser import LogDiagnoser  # noqa: E402
from wifisim.io_utils import dump_json  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "web", "data")


def aisle_mask(layout, rf):
    mask = np.ones((rf.ny, rf.nx), dtype=bool)
    for r in layout.racks:
        mask[int(r.y0):int(r.y1), int(r.x0):int(r.x1)] = False
    return mask


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    t_start = time.time()
    cfg = SimConfig(duration_s=300.0, n_clients=120, seed=42)
    layout, rf, paths = build_world(cfg, band="5g", tx_power_dbm=17.0, seed=42)
    print(f"[world] 48 AP / {cfg.n_clients} clients / {cfg.duration_s:.0f}s")

    # ------------------------------------------------ 任务 1：基线 + 布局 + 死角
    print("[task1] baseline full run with trace...")
    base = baseline(cfg, layout, rf, paths, mode="fast", radius_ms=40.0)

    # 静态覆盖/干扰/死角网格（降采样到 2m 供网页绘制）
    best_rssi = rf.mean_rssi.max(axis=0)
    best_sinr = rf.sinr_map().max(axis=0)
    dz = rf.dead_zones()
    step = 2
    grid = dict(
        res=step, W=layout.W, H=layout.H,
        rssi=np.round(best_rssi[::step, ::step], 1).tolist(),
        sinr=np.round(best_sinr[::step, ::step], 1).tolist(),
        dead=dz["dead_mask"][::step, ::step].astype(int).tolist(),
    )

    # 每条拣货路径的切换统计
    per_path = {}
    for h in base["handoffs"]:
        c = h["client"]
        d = per_path.setdefault(c, dict(handoffs=0, outage_ms=0.0, pingpong=0))
        d["handoffs"] += 1
        d["outage_ms"] += h["auth_ms"] + h["scan_ms"]
        d["pingpong"] += int(h["pingpong"])
    path_rows = []
    for c, p in enumerate(paths):
        d = per_path.get(c, dict(handoffs=0, outage_ms=0.0, pingpong=0))
        path_rows.append(dict(
            client=c, length_m=round(p.length(), 1),
            handoffs=d["handoffs"], total_outage_ms=round(d["outage_ms"], 1),
            pingpong=d["pingpong"],
            avg_outage_ms=round(d["outage_ms"] / d["handoffs"], 1) if d["handoffs"] else 0.0))

    layout_payload = dict(
        warehouse=dict(W=layout.W, H=layout.H),
        racks=[vars(r) for r in layout.racks],
        walls=[vars(w) for w in layout.walls],
        aps=[vars(a) for a in layout.aps],
        h_lines=layout.h_lines, v_lines=layout.v_lines,
        grid=grid,
        dead_zone_fraction=dz["fraction"],
        path_stats=path_rows,
        baseline_summary=base["summary"],
        reconcile=base["reconcile"],
    )
    dump_json(layout_payload, os.path.join(DATA_DIR, "layout.json"))
    dump_json(base["trace"], os.path.join(DATA_DIR, "trace.json"))
    dump_json(base["handoffs"], os.path.join(DATA_DIR, "handoffs.json"))
    # gap 明细很大，网页只需按真值类别的聚合摘要
    gap_by_truth = {}
    for g in base["gaps"]:
        gap_by_truth.setdefault(g["truth"], []).append(g["duration_ms"])
    gap_summary = {
        truth: dict(
            count=len(v),
            mean_ms=round(float(np.mean(v)), 1),
            p50_ms=round(float(np.percentile(v, 50)), 1),
            p95_ms=round(float(np.percentile(v, 95)), 1),
            max_ms=round(float(np.max(v)), 1),
            total_s=round(float(np.sum(v)) / 1000.0, 2))
        for truth, v in sorted(gap_by_truth.items())
    }
    dump_json(gap_summary, os.path.join(DATA_DIR, "gap_summary.json"))
    print(f"  baseline: {base['summary']['handoffs']} handoffs, "
          f"loss {base['summary']['loss_rate']}, match={base['reconcile']['match']}")

    # ------------------------------------------------ 任务 2：认证方式 × RADIUS 延迟
    print("[task2] auth mode x RADIUS latency sweep...")
    auth_rows = auth_sweep(cfg, layout, rf, paths)
    dump_json(auth_rows, os.path.join(DATA_DIR, "auth_sweep.json"))

    # ------------------------------------------------ 任务 3：门限 × 扫描间隔
    print("[task3] roam threshold x scan interval sweep...")
    roam_rows = roam_sweep(cfg, layout, rf, paths)
    dump_json(roam_rows, os.path.join(DATA_DIR, "roam_sweep.json"))

    # ------------------------------------------------ 任务 4：日志诊断
    # 单一场景无法同时产生 auth-slow（full+高延迟，优先级最高）与 sticky 样本，
    # 因此跑两个互补场景后合并日志/断续，再让只看日志的诊断器分类：
    #   A：完整 EAP + RADIUS 120ms → 认证慢；B：802.11r + 粘终端 → 粘着不走
    # 两个场景都自然附带干扰/拥塞/扫描失聪样本。
    print("[task4] log-only diagnosis (two complementary scenarios)...")
    cfg_a = replace(cfg, auth=replace(cfg.auth, mode="full", radius_oneway_ms=120.0),
                    roam=replace(cfg.roam, sticky=False))
    cfg_b = replace(cfg, auth=replace(cfg.auth, mode="fast", radius_oneway_ms=40.0),
                    roam=replace(cfg.roam, sticky=True))
    art_a = run_once(cfg_a, layout, rf, paths, record_trace=False, record_logs=True)
    art_b = run_once(cfg_b, layout, rf, paths, record_trace=False, record_logs=True)
    # 合并（B 场景时间戳整体后移一个仿真时长，避免时间重叠）
    shift = cfg.duration_s
    log_b = [dict(e, ts=e["ts"] + shift) for e in art_b.controller_log]
    gaps_b = [dict(g, ts_start=g["ts_start"] + shift, ts_end=g["ts_end"] + shift)
              for g in art_b.gaps]
    merged_log = art_a.controller_log + log_b
    merged_gaps = art_a.gaps + gaps_b

    diagnoser = LogDiagnoser(merged_log, cfg.roam.scan_interval_s)
    confusion = diagnoser.confusion_matrix(merged_gaps)
    ctrl_view = diagnoser.controller_view_summary()
    dump_json(dict(
        confusion=confusion,
        controller_view=ctrl_view,
        truth_distribution={l: sum(1 for g in merged_gaps if g["truth"] == l)
                            for l in set(g["truth"] for g in merged_gaps)},
        scenario=dict(
            A="完整 EAP + RADIUS 单向 120ms + 普通终端",
            B="802.11r 快速切换 + 粘终端（日志时间整体后移 %ds 拼接）" % shift),
        summary=dict(A=art_a.summary, B=art_b.summary),
    ), os.path.join(DATA_DIR, "diagnosis.json"))
    dump_json(merged_log[:4000], os.path.join(DATA_DIR, "controller_log.json"))

    print(f"[done] {time.time() - t_start:.1f}s total; artifacts in {DATA_DIR}")
    print("  diagnosis strict acc:", confusion["strict_accuracy"],
          "channel-aware:", confusion["channel_aware_accuracy"])


if __name__ == "__main__":
    main()
