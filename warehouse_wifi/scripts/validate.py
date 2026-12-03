"""模型不变量与对账的自动化验证（每次改引擎后运行）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402
import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402

from wifisim import SimConfig, WarehouseLayout, RFModel, Simulator  # noqa: E402
from wifisim.experiments import build_world, run_once  # noqa: E402
from wifisim.diagnoser import LogDiagnoser  # noqa: E402

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}  {detail}")


def main():
    cfg = SimConfig(duration_s=120, n_clients=50, seed=7)
    layout, rf, paths = build_world(cfg, seed=7)

    print("[1] 事件级断流与逐包统计对账（三种认证模式）")
    for mode in ("full", "preauth", "fast"):
        c = replace(cfg, auth=replace(cfg.auth, mode=mode, radius_oneway_ms=100))
        art = run_once(c, layout, rf, paths)
        rc = art.reconcile
        check(f"{mode}: 事件 vs 逐包断流一致 (diff={rc['event_vs_packet_diff_s']}s)",
              rc["match"], str(rc))
        check(f"{mode}: 丢包四类归因之和=总丢包",
              sum(rc["loss_breakdown"].values()) == rc["packets_lost_total"])

    print("[2] RADIUS 延迟只影响 full 模式")
    arts = {}
    for lat in (5, 300):
        c = replace(cfg, auth=replace(cfg.auth, mode="full", radius_oneway_ms=lat))
        arts[lat] = run_once(c, layout, rf, paths).summary
    check("full: 300ms 的平均断续显著大于 5ms",
          arts[300]["mean_gap_ms"] > arts[5]["mean_gap_ms"] * 1.4,
          f'{arts[5]["mean_gap_ms"]} vs {arts[300]["mean_gap_ms"]}')
    fast_arts = {}
    for lat in (5, 300):
        c = replace(cfg, auth=replace(cfg.auth, mode="fast", radius_oneway_ms=lat))
        fast_arts[lat] = run_once(c, layout, rf, paths).summary
    check("fast: 两种 RADIUS 延迟下断续基本相同",
          abs(fast_arts[5]["mean_gap_ms"] - fast_arts[300]["mean_gap_ms"]) <
          max(15, 0.25 * fast_arts[5]["mean_gap_ms"]))

    print("[3] 粘终端 vs 普通终端")
    c_norm = replace(cfg, roam=replace(cfg.roam, sticky=False))
    c_stick = replace(cfg, roam=replace(cfg.roam, sticky=True))
    a_norm = run_once(c_norm, layout, rf, paths)
    a_stick = run_once(c_stick, layout, rf, paths)
    ho_n = np.array([h["rssi_old"] for h in a_norm.handoffs])
    ho_s = np.array([h["rssi_old"] for h in a_stick.handoffs])
    check("粘终端切换时服务 RSSI 中位数更差（更晚走）",
          np.median(ho_s) < np.median(ho_n),
          f"normal {np.median(ho_n)} vs sticky {np.median(ho_s)}")
    check("粘终端最大断续不短于普通终端",
          a_stick.summary["max_gap_ms"] >= a_norm.summary["max_gap_ms"] * 0.9)

    print("[4] 乒乓：激进门限比保守门限乒乓多")
    c_aggr = replace(cfg, roam=replace(cfg.roam, rssi_roam_threshold=-68,
                                       hysteresis_db=3, neighbor_dwell_s=0.1))
    c_safe = replace(cfg, roam=replace(cfg.roam, rssi_roam_threshold=-80,
                                       hysteresis_db=9, neighbor_dwell_s=0.8))
    a_aggr = run_once(c_aggr, layout, rf, paths)
    a_safe = run_once(c_safe, layout, rf, paths)
    check("激进配置乒乓数 >= 保守配置",
          a_aggr.summary["pingpong_handoffs"] >= a_safe.summary["pingpong_handoffs"],
          f'{a_aggr.summary["pingpong_handoffs"]} vs {a_safe.summary["pingpong_handoffs"]}')

    print("[5] 诊断器只用日志也能识别认证慢/粘着（两个互补场景）")
    # 场景 A：full + 高延迟 → 认证慢
    c_a = replace(cfg, auth=replace(cfg.auth, mode="full", radius_oneway_ms=150),
                  roam=replace(cfg.roam, sticky=False))
    art_a = run_once(c_a, layout, rf, paths, record_logs=True)
    cm_a = LogDiagnoser(art_a.controller_log).confusion_matrix(art_a.gaps)
    check("认证慢召回 >= 0.9", cm_a["recall_by_truth"]["auth-slow"] >= 0.9,
          str(cm_a["recall_by_truth"]["auth-slow"]))
    check("场景A 整体准确率 >= 0.75", cm_a["accuracy"] >= 0.75, str(cm_a["accuracy"]))
    # 场景 B：fast + 粘终端 → 粘着不走
    c_b = replace(cfg, auth=replace(cfg.auth, mode="fast", radius_oneway_ms=40),
                  roam=replace(cfg.roam, sticky=True))
    art_b = run_once(c_b, layout, rf, paths, record_logs=True)
    cm_b = LogDiagnoser(art_b.controller_log).confusion_matrix(art_b.gaps)
    check("粘着不走召回 >= 0.9", cm_b["recall_by_truth"]["sticky"] >= 0.9,
          str(cm_b["recall_by_truth"]["sticky"]))
    check("场景B 整体准确率 >= 0.75", cm_b["accuracy"] >= 0.75, str(cm_b["accuracy"]))

    print("[6] 2.4G 遗留部署比 5G 干扰严重")
    layout24 = WarehouseLayout(seed=7, band="2.4g")
    rf24 = RFModel(layout24, cfg.rf, seed=7)
    dz5 = rf.dead_zones()["fraction"]
    dz24 = rf24.dead_zones()["fraction"]
    check(f"2.4G 死角率({dz24:.2f}) > 5G({dz5:.2f})", dz24 > dz5)

    print(f"\n结果: {PASS} 通过 / {FAIL} 失败")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
