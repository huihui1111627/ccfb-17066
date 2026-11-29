"""四个问题的实验 runner: 每种配置都真跑仿真, 结果写 results/*.json."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import whsim

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

BASE = dict(n_terminals=100, duration=120.0, seed=3)


def run_one(kwargs):
    """跑一个配置, 返回轻量摘要(供多进程)."""
    kwargs = {k: v for k, v in kwargs.items() if k != "tag"}
    cfg = whsim.Cfg(**kwargs)
    out = whsim.Sim(cfg).run()
    summary, _ = whsim.analyze(out)
    summary["cfg"] = {k: v for k, v in kwargs.items() if k != "groups"}
    return summary


def q1():
    """Q1: 基线配置逐路径切换推演 + 死角分析 + 推演/逐包对账."""
    wh, rf = whsim.get_env()
    # 死角: 可行走区域(非货架)中最强 RSSI < -75 或 关联最强AP时 SNR < 6
    rack_mask = np.zeros((rf.ny, rf.nx), dtype=bool)
    for r in wh.racks:
        rack_mask[int(r.y):int(r.y + r.h) + 1, int(r.x):int(r.x + r.w) + 1] = True
    walkable = ~rack_mask
    dead_rssi = walkable & (rf.best_rssi < -75.0)
    dead_snr = walkable & (rf.serving_snr < 6.0)
    dead = dead_rssi | dead_snr
    # 分桶到 4m 网格报告位置
    zones = []
    for j in range(0, rf.ny, 4):
        for i in range(0, rf.nx, 4):
            blk = dead[j:j + 4, i:i + 4]
            if blk.mean() > 0.5:
                zones.append({"x": i, "y": j})
    # 基线: 完整认证, RTT=120ms(总部服务器), 长时仿真统计每条拣货路径
    cfg = whsim.Cfg(n_terminals=100, duration=300.0, seed=3,
                    auth_mode="full", server_rtt_ms=120.0)
    out = whsim.Sim(cfg).run()
    summary, gaps = whsim.analyze(out)
    per_path = {}
    for r in out["roams"]:
        key = (r["term"], r["path"])
        per_path.setdefault(key, []).append(r)
    path_stats = [len(v) for v in per_path.values()]
    gap_per_roam = [r["gap_meas_ms"] for r in out["roams"]]
    # 推演公式标定(本 seed)与验证(另一个 seed): pred = auth+8+pre+post
    ext = summary["ext_by_cause"]
    cfg2 = whsim.Cfg(n_terminals=100, duration=300.0, seed=11,
                     auth_mode="full", server_rtt_ms=120.0)
    out2 = whsim.Sim(cfg2).run()
    s2, _ = whsim.analyze(out2)
    errs = []
    for r in out2["roams"]:
        e = ext.get(r["cause"], {"pre_ms": 0.0, "post_ms": 0.0})
        pred = r["auth_ms"] + 8.0 + e["pre_ms"] + e["post_ms"]
        errs.append(abs(pred - r["gap_meas_ms"]))
    result = {
        "dead_zone": {
            "walkable_cells": int(walkable.sum()),
            "dead_cells": int(dead.sum()),
            "dead_pct": round(100.0 * dead.sum() / walkable.sum(), 2),
            "dead_rssi_pct": round(100.0 * dead_rssi.sum() / walkable.sum(), 2),
            "dead_snr_pct": round(100.0 * dead_snr.sum() / walkable.sum(), 2),
            "zones": zones,
        },
        "roams_per_path": {
            "n_paths": len(path_stats),
            "mean": round(float(np.mean(path_stats)), 2),
            "p50": int(np.percentile(path_stats, 50)),
            "p90": int(np.percentile(path_stats, 90)),
            "max": int(max(path_stats)),
        },
        "gap_per_roam_ms": {
            "mean": round(float(np.mean(gap_per_roam)), 1),
            "p50": round(float(np.percentile(gap_per_roam, 50)), 1),
            "p90": round(float(np.percentile(gap_per_roam, 90)), 1),
            "max": round(float(np.max(gap_per_roam)), 1),
        },
        "ext_by_cause": ext,
        "cross_seed_validation": {
            "n": len(errs),
            "mae_ms": round(float(np.mean(errs)), 1),
            "p90_err_ms": round(float(np.percentile(errs, 90)), 1),
        },
        "baseline_summary": summary,
        "second_seed_loss": s2["loss_pct"],
    }
    return result


def q2():
    """Q2: 三种认证方式 x 认证服务器时延扫描."""
    jobs = []
    rtts = [2, 10, 25, 50, 100, 200, 400]
    for mode in ("full", "preauth", "ft"):
        for rtt in rtts:
            kw = dict(BASE)
            kw.update(auth_mode=mode, server_rtt_ms=float(rtt))
            jobs.append(kw)
    with ProcessPoolExecutor(max_workers=4) as ex:
        sums = list(ex.map(run_one, jobs))
    out = []
    for s in sums:
        out.append({
            "mode": s["cfg"]["auth_mode"],
            "rtt_ms": s["cfg"]["server_rtt_ms"],
            "loss_pct": s["loss_pct"],
            "gaps60": s["gaps60"],
            "gap_time_s": s["gap_time_s"],
            "max_gap_ms": s["max_gap_ms"],
            "roam_gap_meas_ms": s["validation"]["meas_mean_ms"],
            "roam_gap_pred_ms": s["validation"]["pred_mean_ms"],
            "n_roams": s["n_roams"],
        })
    return {"runs": out, "rtts": rtts}


def q3():
    """Q3: 切换门限 x 扫描间隔. 三组终端: 完整认证 / 802.11r / 无质量触发的老式终端."""
    jobs = []
    thresholds = [-65, -68, -70, -72, -75, -78]
    scans = [2, 5, 10, 20]
    for mode, ov in (("full", {}), ("ft", {}), ("full_noq", {"quality_trigger": False})):
        for th in thresholds:
            for si in scans:
                kw = dict(BASE)
                kw.update(auth_mode="full" if mode == "full_noq" else mode,
                          server_rtt_ms=120.0,
                          roam_threshold=float(th), scan_interval=float(si),
                          quality_trigger=ov.get("quality_trigger", True))
                kw["tag"] = mode
                jobs.append(kw)
    with ProcessPoolExecutor(max_workers=4) as ex:
        sums = list(ex.map(run_one, jobs))
    out = []
    for s, kw in zip(sums, jobs):
        out.append({
            "mode": kw["tag"],
            "threshold": s["cfg"]["roam_threshold"],
            "scan_interval": s["cfg"]["scan_interval"],
            "loss_pct": s["loss_pct"],
            "gaps60": s["gaps60"],
            "gap_time_s": s["gap_time_s"],
            "n_roams": s["n_roams"],
            "roams_per_min": s["roams_per_min"],
            "pingpong": s["pingpong"],
        })
    return {"runs": out, "thresholds": thresholds, "scan_intervals": scans}


def q4_one(seed):
    groups = (
        (0.4, {"auth_mode": "full", "server_rtt_ms": 150.0}),
        (0.3, {"auth_mode": "full", "server_rtt_ms": 150.0,
               "quality_trigger": False, "roam_threshold": -80.0,
               "hysteresis": 8.0, "scan_interval": 10.0}),
        (0.3, {"auth_mode": "ft"}),
    )
    cfg = whsim.Cfg(n_terminals=100, duration=180.0, seed=seed,
                    controller_log=True, trace=True, groups=groups)
    sim = whsim.Sim(cfg)
    out = sim.run()
    summary, gaps_by_term = whsim.analyze(out)
    tick = cfg.tick
    trace = out["trace"]
    roams = out["roams"]

    # ---- 真值标注 ----
    truth = {}  # (term, gap_start) -> cause
    roams_by_term = {}
    for r in roams:
        roams_by_term.setdefault(r["term"], []).append(r)
    for tid, gaps in enumerate(gaps_by_term):
        for g0, gd in gaps:
            if gd < 0.1:   # 只看可感知断续(>=100ms), 随机衰落毛刺不计
                continue
            cause = None
            for r in roams_by_term.get(tid, []):
                t1 = r["t"] + (r["auth_ms"] + 8.0) / 1000.0
                if r["t"] - 0.05 <= g0 + gd and g0 <= t1 + 0.1:
                    if g0 < r["t"] - 1.0 or r["cause"] == "forced":
                        cause = "sticky"      # 断续开始于决定切换的 1s 前: 根因是不肯走
                    elif r["auth_ms"] >= 100:
                        cause = "auth_slow"
                    else:
                        cause = "normal_roam"
                    break
            if cause is None:
                i0 = int(g0 / tick)
                i1 = min(int((g0 + gd) / tick) + 1, trace["snr"].shape[0])
                seg_margin = trace["margin"][i0:i1, tid].astype(np.float32)
                seg_cong = trace["cong"][i0:i1, tid].astype(np.float32)
                seg_snr = trace["snr"][i0:i1, tid].astype(np.float32)
                seg_best = trace["best"][i0:i1, tid].astype(np.float32)
                better_exists = np.median(seg_best) > -70 and np.median(seg_margin) > 6
                if better_exists and np.median(seg_snr) < 10:
                    cause = "sticky"          # 有明显更好的 AP 却不动
                elif np.median(seg_cong) > 0.05 or np.median(seg_snr) < 6:
                    cause = "interference"    # 无处可去的同频干扰/拥塞
                else:
                    cause = "unknown"
            truth[(tid, round(g0, 2))] = cause

    # ---- 分类器: 只看控制器日志 + 语音网关报告的断续窗口 ----
    logs = out["logs"]
    ev_by_mac = {}
    rssi_by_mac = {}
    nbr_by_mac = {}
    util_by_ap = {}
    assoc_log = {}   # mac -> [(t, ap)]
    for e in logs:
        ev = e["ev"]
        if ev == "util":
            util_by_ap.setdefault(e["ap"], []).append(e)
        elif ev == "rssi":
            rssi_by_mac.setdefault(e["mac"], []).append(e)
        elif ev == "neighbor":
            nbr_by_mac.setdefault(e["mac"], []).append(e)
        else:
            ev_by_mac.setdefault(e["mac"], []).append(e)
            if ev == "assoc":
                assoc_log.setdefault(e["mac"], []).append((e["t"], e["ap"]))

    def ap_at(mac, t):
        """t 时刻 mac 关联的 AP(由 assoc 日志推)."""
        ap = None
        for et, ea in assoc_log.get(mac, []):
            if et <= t + 0.01:
                ap = ea
            else:
                break
        return ap

    # 每个 AP 上各终端的断续窗口(语音网关数据), 用于并发相关性判断
    gaps_by_mac = {}
    for tid, gaps in enumerate(gaps_by_term):
        gs = [(g0, g0 + gd) for g0, gd in gaps if gd >= 0.1]
        if gs:
            gaps_by_mac["term-%03d" % tid] = gs
    gaps_on_ap = {}
    for mac, gs in gaps_by_mac.items():
        for g0, g1 in gs:
            gaps_on_ap.setdefault(ap_at(mac, g0), []).append((g0, g1, mac))

    def concurrent_terms(mac, g0, g1):
        """同一 AP 上与本断续时间重叠的其他终端数."""
        ap = ap_at(mac, g0)
        others = set()
        for h0, h1, m2 in gaps_on_ap.get(ap, []):
            if m2 != mac and h0 <= g1 + 0.3 and h1 >= g0 - 0.3:
                others.add(m2)
        return len(others)

    def weak_dur(mac, g0):
        """断续开始前, RSSI 连续低于 -76dBm 的时长(从日志采样回溯)."""
        rs = [r for r in rssi_by_mac.get(mac, []) if r["t"] <= g0]
        rs.sort(key=lambda r: r["t"], reverse=True)
        dur = 0.0
        for r in rs:
            if r["dbm"] < -76:
                dur = g0 - r["t"] + 1.0
            else:
                break
        return dur

    # 终端画像: 全程漫游次数 + 信号中位数. 粘着机型 = 漫游稀少且长期弱信号
    roam_cnt = {m: sum(1 for e in evs if e["ev"] == "assoc") for m, evs in ev_by_mac.items()}
    med_rssi = {m: float(np.median([r["dbm"] for r in rs]))
                for m, rs in rssi_by_mac.items() if rs}

    def profile_sticky(mac):
        return roam_cnt.get(mac, 0) <= 8 and med_rssi.get(mac, -50) < -70

    def classify(mac, g0, g1):
        evs = [e for e in ev_by_mac.get(mac, []) if g0 - 1.0 <= e["t"] <= g1 + 1.0]
        deauths = [e for e in evs if e["ev"] == "deauth"]
        auths = [e for e in evs if e["ev"] == "auth_ok"]
        wd = weak_dur(mac, g0)
        # 断续开始远早于漫游动作 -> 终端不肯走
        if deauths and g0 < min(d["t"] for d in deauths) - 1.0:
            return "sticky"
        if any(d.get("reason") == 4 for d in deauths):
            return "sticky"
        if auths:
            if max(e["dur_ms"] for e in auths) >= 100:
                return "auth_slow"
            return "sticky" if wd > 6 else "normal_roam"
        if not evs:
            # 关联没动过却断续. 证据优先级:
            # 1) 新鲜的 802.11k 邻居报告: 有更好的 AP 却不去=粘着, 没有更好=干扰
            # 2) 终端画像(漫游稀少+长期弱信号的老终端) 3) 同 AP 并发断续=干扰
            nb = [e for e in nbr_by_mac.get(mac, []) if g0 - 12 <= e["t"] <= g1]
            rs = [r["dbm"] for r in rssi_by_mac.get(mac, []) if g0 - 10 <= r["t"] <= g0]
            serv = float(np.median(rs)) if rs else -90.0
            best_nbr = max((e["dbm"] for e in nb), default=None)
            if best_nbr is not None:
                if best_nbr > -70 and best_nbr > serv + 6:
                    return "sticky"
                return "interference"
            if profile_sticky(mac):
                return "sticky"
            if concurrent_terms(mac, g0, g1) >= 2:
                return "interference"
            if wd > 3:
                return "sticky"
            ap = ap_at(mac, g0)
            us = [u["util"] for u in util_by_ap.get(ap, []) if g0 - 1 <= u["t"] <= g1 + 1]
            if us and float(np.mean(us)) > 0.35:
                return "interference"
            return "unknown"
        return "sticky" if wd > 6 else "unknown"

    classes = ["auth_slow", "sticky", "interference", "normal_roam", "unknown"]
    conf = {a: {b: 0 for b in classes} for a in classes}
    n_ok = n_all = 0
    for (tid, g0), tc in truth.items():
        g1 = g0 + [g for t, g in gaps_by_term[tid] if abs(t - g0) < 0.011][0]
        pc = classify("term-%03d" % tid, g0, g1)
        conf[tc][pc] += 1
        n_all += 1
        if pc == tc:
            n_ok += 1
    return {
        "summary": summary,
        "confusion": conf,
        "classes": classes,
        "accuracy": round(n_ok / max(n_all, 1), 3),
        "n_gaps": n_all,
        "truth_counts": {c: sum(1 for v in truth.values() if v == c) for c in classes},
    }


def q4():
    """Q4: 混合终端群, 只用控制器日志给断续分类; seed5 出混淆矩阵, seed7 复核."""
    main = q4_one(5)
    check = q4_one(7)
    main["accuracy_seed7"] = check["accuracy"]
    return main


def main():
    print("Q1: 基线推演 + 死角 ...")
    r1 = q1()
    json.dump(r1, open(os.path.join(RESULTS, "q1_baseline.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    print("  死角占比 %(dead_pct)s%%, 每路径切换 mean=%(mean)s" % {
        "dead_pct": r1["dead_zone"]["dead_pct"], "mean": r1["roams_per_path"]["mean"]})
    print("Q2: 认证方式 x 时延 ...")
    r2 = q2()
    json.dump(r2, open(os.path.join(RESULTS, "q2_auth.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    print("Q3: 门限 x 扫描间隔 ...")
    r3 = q3()
    json.dump(r3, open(os.path.join(RESULTS, "q3_tuning.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    print("Q4: 日志分类 ...")
    r4 = q4()
    json.dump(r4, open(os.path.join(RESULTS, "q4_classify.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    print("  分类准确率 %(acc)s, 断续数 %(n)d" % {"acc": r4["accuracy"], "n": r4["n_gaps"]})
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
