"""实验运行器：在同一份布局/路径上批量推演不同配置。

每个实验都是真实跑完整仿真，所有断续时长均来自逐包统计，并带对账断言。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

from .config import SimConfig
from .layout import WarehouseLayout
from .rfmodel import RFModel
from .engine import Simulator


def build_world(cfg: SimConfig, band: str = "5g", tx_power_dbm: float = 17.0,
                seed: int = 42):
    layout = WarehouseLayout(seed=seed, band=band, tx_power_dbm=tx_power_dbm)
    rf = RFModel(layout, cfg.rf, seed=seed)
    paths = layout.generate_clients(cfg.n_clients, cfg.walk_speed_mps)
    return layout, rf, paths


def run_once(cfg: SimConfig, layout: WarehouseLayout, rf: RFModel, paths,
             record_trace: bool = False, record_logs: bool = False):
    sim = Simulator(cfg, layout, rf, paths,
                    record_trace=record_trace, record_logs=record_logs)
    art = sim.run()
    assert art.reconcile["match"], f"对账失败: {art.reconcile}"
    assert art.reconcile["loss_breakdown"]["auth"] + \
        art.reconcile["loss_breakdown"]["scan"] + \
        art.reconcile["loss_breakdown"]["sinr"] + \
        art.reconcile["loss_breakdown"]["congestion"] == art.reconcile["packets_lost_total"]
    return art


# --------------------------------------------------------------- 任务 2：认证模式 × RADIUS 延迟
def auth_sweep(cfg: SimConfig, layout, rf, paths,
               radius_latencies_ms=(5, 20, 40, 80, 150, 300),
               modes=("full", "preauth", "fast")) -> List[dict]:
    """18 次真实仿真：3 种认证方式 × 6 档总部 RADIUS 单向延迟。"""
    rows = []
    for mode in modes:
        for lat in radius_latencies_ms:
            c = replace(cfg, auth=replace(cfg.auth, mode=mode, radius_oneway_ms=lat))
            art = run_once(c, layout, rf, paths)
            row = dict(art.summary)
            row["reconcile"] = art.reconcile
            rows.append(row)
    return rows


# --------------------------------------------------------------- 任务 3：门限 × 扫描间隔（防乒乓）
def roam_sweep(cfg: SimConfig, layout, rf, paths,
               thresholds=(-68.0, -72.0, -76.0, -80.0, -84.0),
               scan_intervals=(1.0, 2.5, 5.0, 10.0),
               sticky_variants=(False, True)) -> List[dict]:
    """40 次真实仿真：5 漫游门限 × 4 扫描间隔 × 普通/粘终端。"""
    rows = []
    for sticky in sticky_variants:
        for thr in thresholds:
            for scan_iv in scan_intervals:
                c = replace(cfg, roam=replace(
                    cfg.roam, rssi_roam_threshold=thr, scan_interval_s=scan_iv,
                    sticky=sticky,
                    sticky_threshold=thr - 8.0,
                    sticky_hysteresis_db=10.0))
                art = run_once(c, layout, rf, paths)
                row = dict(art.summary)
                row["reconcile"] = art.reconcile
                rows.append(row)
    return rows


# --------------------------------------------------------------- 任务 1：基线全量
def baseline(cfg: SimConfig, layout, rf, paths, mode: str = "fast",
             radius_ms: float = 40.0) -> dict:
    c = replace(cfg, auth=replace(cfg.auth, mode=mode, radius_oneway_ms=radius_ms))
    art = run_once(c, layout, rf, paths, record_trace=True, record_logs=True)
    return {
        "summary": art.summary,
        "reconcile": art.reconcile,
        "handoffs": art.handoffs,
        "gaps": art.gaps,
        "controller_log": art.controller_log,
        "trace": art.trace,
    }
