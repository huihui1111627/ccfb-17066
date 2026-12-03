"""仿真引擎：移动、瞬时信号、漫游状态机、切换认证时序、语音逐包统计。

状态机（每客户端）：
  ASSOC  ──扫描窗口(30ms 失聪)──▶ ASSOC
  ASSOC  ──满足门限+滞后+驻留──▶ HANDOFF(扫描+认证断流) ──▶ ASSOC(新 AP)

断流口径（与逐包统计严格对齐）：
  scan_until / handoff_until 之前的所有语音 tick 统一判丢，
  事件表里记录的断流时长 = 语音视角最后一个成功包到下一个成功包的间隔。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Dict, Optional

import numpy as np

from .config import SimConfig
from .layout import WarehouseLayout
from .rfmodel import RFModel

ASSOC, SCAN, HANDOFF = 0, 1, 2


@dataclass
class RunArtifacts:
    summary: dict
    handoffs: List[dict]
    gaps: List[dict]
    controller_log: List[dict]
    trace: dict                 # 供网页回放的精简轨迹
    reconcile: dict


class Simulator:
    def __init__(self, cfg: SimConfig, layout: WarehouseLayout, rf: RFModel,
                 paths, record_trace: bool = True, record_logs: bool = True,
                 spotlight: Optional[List[int]] = None):
        self.cfg = cfg
        self.rc = cfg.roam
        self.ac = cfg.auth
        self.vc = cfg.voice
        self.layout = layout
        self.rf = rf
        self.paths = paths
        self.n = len(paths)
        self.rng = np.random.default_rng(cfg.seed * 7919 + 13)
        self.record_trace = record_trace
        self.record_logs = record_logs
        # 只记录焦点终端的轨迹（其余终端仍完整参与仿真/统计/负载）
        self.spotlight = np.array(
            spotlight if spotlight is not None
            else list(range(0, self.n, max(1, self.n // 18)))[:18], dtype=np.int32)

        self.dt = cfg.dt
        self.T = int(round(cfg.duration_s / cfg.dt))
        self.pkt_every = max(1, int(round(cfg.voice.packet_interval_s / cfg.dt)))

        n_ap = rf.n_ap
        self.active_ap = np.ones(n_ap, dtype=bool)
        # 每客户端状态
        self.state = np.zeros(self.n, dtype=np.int8)
        self.serving = np.full(self.n, -1, dtype=np.int32)
        # 终端从各自拣货回路的起点（打包台）错峰出发
        self.dist = np.zeros(self.n)
        # 错峰 0~20s，避免所有人同一时刻挤在同一通道
        self._start_offset = self.rng.uniform(0, 20.0, self.n)
        self.last_scan = self.rng.uniform(0, self.rc.scan_interval_s, self.n)
        self.scan_until = np.zeros(self.n)
        self.ho_until = np.zeros(self.n)
        self.ho_old = np.full(self.n, -1, dtype=np.int32)
        self.ho_new = np.full(self.n, -1, dtype=np.int32)
        self.cand = np.full(self.n, -1, dtype=np.int32)
        self.cand_since = np.zeros(self.n)
        self.last_ap = np.full(self.n, -1, dtype=np.int32)
        self.last_ho_time = np.full(self.n, -1e9)
        self.ou = self.rng.normal(0, cfg.rf.fast_sigma_db, size=(n_ap, self.n))

        # 逐包统计（全场聚合 + 按客户端两套）
        self.pkt_sent = np.zeros(self.n, dtype=np.int64)
        self.pkt_lost = np.zeros(self.n, dtype=np.int64)
        self.loss_scan = np.zeros(self.n, dtype=np.int64)
        self.loss_auth = np.zeros(self.n, dtype=np.int64)
        self.loss_sinr = np.zeros(self.n, dtype=np.int64)
        self.loss_cong = np.zeros(self.n, dtype=np.int64)
        self.last_good_tick = np.full(self.n, -1, dtype=np.int64)
        self.gap_run = np.zeros(self.n, dtype=np.int64)
        self.handoffs: List[dict] = []
        self.gaps: List[dict] = []
        self.controller_log: List[dict] = []
        # 每客户端的切换事件队列，供 gap 真值归因
        self.ho_queues: Dict[int, List[dict]] = {c: [] for c in range(self.n)}
        self.ho_scan_loss = np.zeros(self.n, dtype=np.int64)
        self.ho_auth_loss = np.zeros(self.n, dtype=np.int64)
        # gap 级别的原因计数（仅在 gap 结束时累计）
        self.gap_cause_pkts = dict(scan=0, sinr=0, congestion=0)
        # 当前丢包串内各原因的包数（按客户端）
        self.run_scan = np.zeros(self.n, dtype=np.int64)
        self.run_sinr = np.zeros(self.n, dtype=np.int64)
        self.run_cong = np.zeros(self.n, dtype=np.int64)

        self._assoc_initial()

    # ------------------------------------------------------------- 初始化关联
    def _assoc_initial(self) -> None:
        x, y = self._positions(0.0)
        for c in range(self.n):
            rssi = rf_mean_at(self.rf, x[c], y[c]) + self.rf.sample_shadow(
                np.arange(self.rf.n_ap), np.full(self.rf.n_ap, x[c]), np.full(self.rf.n_ap, y[c]))
            best = int(np.argmax(rssi))
            self.serving[c] = best
            self.last_ap[c] = best
            if self.record_logs:
                self.controller_log.append(dict(
                    ts=0.0, client=c, ap=best, event="assoc",
                    channel=int(self.rf.channels[best]), rssi=round(float(rssi[best]), 1),
                    reason="boot", auth_ms=0.0))

    def _positions(self, t: float) -> tuple:
        xs = np.empty(self.n)
        ys = np.empty(self.n)
        for c, p in enumerate(self.paths):
            xs[c], ys[c] = p.position(self.dist[c])
        return xs, ys

    def _instant_rssi(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """返回 (n_ap, n) 瞬时 RSSI（均值+阴影+快衰落）。"""
        ix = np.clip(np.floor(x / self.rf.res).astype(int), 0, self.rf.nx - 1)
        iy = np.clip(np.floor(y / self.rf.res).astype(int), 0, self.rf.ny - 1)
        mean = self.rf.mean_rssi[:, iy, ix]                       # (n_ap,n)
        ap_ids = np.broadcast_to(np.arange(self.rf.n_ap)[:, None], mean.shape)
        xx = np.broadcast_to(x[None, :], mean.shape)
        yy = np.broadcast_to(y[None, :], mean.shape)
        sh = self.rf.sample_shadow(ap_ids.ravel(), xx.ravel(), yy.ravel()).reshape(mean.shape)
        return mean + sh + self.ou

    # ------------------------------------------------------------- 主循环
    def run(self) -> RunArtifacts:
        cfg, rc = self.cfg, self.rc
        # 轨迹快照（100ms 一帧，仅焦点终端）
        frame_every = int(round(0.1 / self.dt))
        trace_x, trace_y, trace_ap, trace_rssi, trace_state = [], [], [], [], []
        trace_sinr, trace_loss = [], []
        self._trace_prev_sent = np.zeros(self.n, dtype=np.int64)
        self._trace_prev_lost = np.zeros(self.n, dtype=np.int64)

        for tick in range(1, self.T + 1):
            t = tick * self.dt

            # 1) 移动 + OU 快衰落（未到出发时刻的终端停在打包台）
            moving = t >= self._start_offset
            for c, p in enumerate(self.paths):
                if moving[c]:
                    self.dist[c] += p.speed * self.dt
                    if self.dist[c] >= p.length():
                        self.dist[c] = 0.0          # 走完一条拣货回路后重新开始
            x, y = self._positions(t)
            alpha = self.dt / cfg.rf.fast_tau_s
            self.ou += -alpha * self.ou + cfg.rf.fast_sigma_db * np.sqrt(2 * alpha) * \
                self.rng.normal(size=self.ou.shape)

            inst = self._instant_rssi(x, y)
            inst_q = self.rf.quantize(inst)
            serv_inst = inst[self.serving, np.arange(self.n)]
            serv_q = inst_q[self.serving, np.arange(self.n)]

            # 2) AP 口占用与实时 SINR（决策与语音判定都要用）
            load = np.bincount(self.serving, minlength=self.rf.n_ap).astype(float)
            airtime = np.minimum(1.0, 0.045 * load)
            sinr = self.rf.instant_sinr(inst, self.serving, self.active_ap)

            # 3) 扫描触发 / 切换完成 / 驻留候选（RSSI + SINR 联合判据）
            self._update_scan(tick, t, serv_q, sinr)
            self._update_handoff(tick, t, x, y, inst_q)
            self._update_candidate(t, x, y, serv_q, inst_q, sinr)

            # 4) 语音逐包
            if tick % self.pkt_every == 0:
                self._voice_tick(tick, t, serv_inst, sinr, airtime)

            # 5) 轨迹帧（仅焦点终端，附帧间语音丢包率与瞬时 SINR）
            if self.record_trace and tick % frame_every == 0:
                sp = self.spotlight
                trace_x.append(x[sp].copy())
                trace_y.append(y[sp].copy())
                trace_ap.append(self.serving[sp].copy())
                trace_rssi.append(np.round(serv_inst[sp], 1))
                trace_state.append(self.state[sp].copy())
                trace_sinr.append(np.round(sinr[sp], 1))
                # 距上一帧的增量丢包率（帧间 100ms，含 5 个语音包）；
                # 终端未到出发时刻/计数器未起步时输出 0，避免 0/0 伪影
                ds = self.pkt_sent[sp] - self._trace_prev_sent[sp]
                dl = self.pkt_lost[sp] - self._trace_prev_lost[sp]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rate = np.where(ds > 0, dl / np.maximum(1, ds), 0.0)
                trace_loss.append(np.round(rate, 3))
                self._trace_prev_sent[sp] = self.pkt_sent[sp]
                self._trace_prev_lost[sp] = self.pkt_lost[sp]

        trace = dict(
            dt_frame=0.1,
            spotlight=self.spotlight.tolist(),
            x=np.stack(trace_x).tolist() if trace_x else [],
            y=np.stack(trace_y).tolist() if trace_y else [],
            ap=np.stack(trace_ap).tolist() if trace_ap else [],
            rssi=np.stack(trace_rssi).tolist() if trace_rssi else [],
            state=np.stack(trace_state).tolist() if trace_state else [],
            sinr=np.stack(trace_sinr).tolist() if trace_sinr else [],
            loss1s=np.stack(trace_loss).tolist() if trace_loss else [],
        )
        return self._finalize(trace)

    # ------------------------------------------------------------- 扫描
    def _update_scan(self, tick: int, t: float, serv_q: np.ndarray,
                     serv_sinr: np.ndarray) -> None:
        rc = self.rc
        in_scan = self.state == SCAN
        # 扫描窗口结束
        done = in_scan & (t >= self.scan_until)
        self.state[done] = ASSOC
        # 新扫描：仅稳态关联态触发（HANDOFF 期间不重复扫描）
        # RSSI 转弱或 SINR 不达标时进入快速扫描节奏
        stressed = (serv_q < rc.rssi_scan_trigger) | \
                   (serv_sinr < self.cfg.rf.sinr_min_db + 3.0)
        interval = np.where(stressed, rc.fast_scan_interval_s, rc.scan_interval_s)
        due = (self.state == ASSOC) & ((t - self.last_scan) >= interval)
        if due.any():
            idx = np.where(due)[0]
            self.state[idx] = SCAN
            self.scan_until[idx] = t + rc.scan_duration_s
            self.last_scan[idx] = t

    # ------------------------------------------------------------- 候选驻留 + 切换决策
    def _update_candidate(self, t: float, x: np.ndarray, y: np.ndarray,
                          serv_q: np.ndarray, inst_q: np.ndarray,
                          serv_sinr: np.ndarray) -> None:
        """RSSI + SINR 联合漫游决策。

        触发条件（满足任一）：
          常规：服务 RSSI 低于门限，且候选在 RSSI 与 SINR 上同时更优；
          紧急：服务 RSSI 极差，或服务 SINR 低于语音解调门限（干扰型触发）。
        候选必须本身可用（RSSI 高于底限、均值 SINR 达标），避免切到更烂的 AP。
        """
        rc, rfcfg = self.rc, self.cfg.rf
        thr = rc.sticky_threshold if rc.sticky else rc.rssi_roam_threshold
        hyst = rc.sticky_hysteresis_db if rc.sticky else rc.hysteresis_db
        emerg_rssi = rc.sticky_emergency if rc.sticky else rc.rssi_emergency
        # 最强 RSSI 邻居（屏蔽当前 AP）
        masked = inst_q.copy()
        masked[self.serving, np.arange(self.n)] = -120.0
        best = masked.argmax(axis=0)
        best_rssi = masked[best, np.arange(self.n)]
        best_sinr = self.rf.mean_sinr_at(best, x, y)
        usable = (best_rssi > rfcfg.rssi_floor + 8.0) & \
                 (best_sinr > rfcfg.sinr_min_db - 2.0)
        regular = (serv_q < thr) & (best_rssi >= serv_q + hyst) & \
                  (best_sinr > serv_sinr + 3.0)
        emergency = (serv_q < emerg_rssi) | (serv_sinr < rfcfg.sinr_min_db - 3.0)
        eligible = (self.state == ASSOC) & usable & (regular | emergency)
        # 驻留计时（紧急通道也要求 0.4s 确认，避免快衰落误触发）
        new_cand = eligible & (best != self.cand)
        self.cand[new_cand] = best[new_cand]
        self.cand_since[new_cand] = t
        keep = eligible & (best == self.cand)
        self.cand[~eligible] = -1
        fire = keep & ((t - self.cand_since) >= rc.neighbor_dwell_s)
        if fire.any():
            self._start_handoff(np.where(fire)[0], t, serv_q, best_rssi, best)

    def _start_handoff(self, clients: np.ndarray, t: float,
                       serv_q: np.ndarray, best_rssi: np.ndarray, best: np.ndarray) -> None:
        outage = self.ac.handoff_outage_s()
        scan_ms = self.rc.scan_duration_s * 1000.0
        for c in clients:
            old, new = int(self.serving[c]), int(best[c])
            self.state[c] = HANDOFF
            # 切换总断流 = off-channel 扫描 + 认证/重关联
            self.ho_until[c] = t + self.rc.scan_duration_s + outage
            self.ho_old[c], self.ho_new[c] = old, new
            self.cand[c] = -1
            ev = dict(
                client=int(c), ts=round(t, 4), ap_old=old, ap_new=new,
                rssi_old=round(float(serv_q[c]), 1),
                rssi_new=round(float(best_rssi[c]), 1),
                auth_mode=self.ac.mode,
                auth_ms=round(outage * 1000.0, 1),
                radius_oneway_ms=self.ac.radius_oneway_ms,
                scan_ms=round(scan_ms, 1),
                scan_end_ts=round(t + self.rc.scan_duration_s, 4),
                end_ts=round(t + self.rc.scan_duration_s + outage, 4),
                pingpong=(new == self.last_ap[c] and
                          (t - self.last_ho_time[c]) < self.rc.pingpong_window_s),
                sticky_decision=bool(self.rc.sticky),
            )
            self.handoffs.append(ev)
            self.ho_queues[int(c)].append(ev)
            if self.record_logs:
                self.controller_log.append(dict(
                    ts=round(t, 4), client=int(c), ap=old, event="reassoc-start",
                    channel=int(self.rf.channels[old]),
                    rssi=round(float(serv_q[c]), 1), reason="roam",
                    auth_mode=self.ac.mode, target_ap=new, auth_ms=0.0))
                auth_ms = 0.0
                if self.ac.mode == "full":
                    auth_ms = (self.ac.eap_round_trips * self.ac.eap_rtt_factor *
                               self.ac.radius_oneway_ms)
                self.controller_log.append(dict(
                    ts=round(t + outage, 4), client=int(c), ap=new, event="reassoc-complete",
                    channel=int(self.rf.channels[new]),
                    rssi=round(float(best_rssi[c]), 1), reason="roam",
                    auth_mode=self.ac.mode, auth_ms=round(auth_ms, 1)))

    def _update_handoff(self, tick: int, t: float, x: np.ndarray,
                        y: np.ndarray, inst_q: np.ndarray) -> None:
        done = (self.state == HANDOFF) & (t >= self.ho_until)
        if not done.any():
            return
        idx = np.where(done)[0]
        for c in idx:
            new = int(self.ho_new[c])
            old = int(self.ho_old[c])
            self.serving[c] = new
            self.last_ap[c] = old
            self.last_ho_time[c] = t
            self.state[c] = ASSOC
            self.last_scan[c] = t
        self.ho_old[idx] = -1
        self.ho_new[idx] = -1

    # ------------------------------------------------------------- 语音逐包
    def _voice_tick(self, tick: int, t: float, serv_inst: np.ndarray,
                    sinr: np.ndarray, airtime: np.ndarray) -> None:
        cfg, rc = self.cfg, self.rc
        self.pkt_sent += 1
        in_scan = self.state == SCAN
        in_ho = self.state == HANDOFF
        ap_load = airtime[self.serving]   # 每个客户端所属 AP 的口占用
        cong_p = np.where(
            ap_load > rc.airtime_loss_threshold,
            np.clip(rc.airtime_loss_slope * (ap_load - rc.airtime_loss_threshold), 0.0, 0.9),
            0.0)
        cong_draw = self.rng.random(self.n) < cong_p
        sinr_bad = sinr < cfg.rf.sinr_min_db
        rssi_bad = serv_inst < cfg.rf.rssi_floor + 3.0

        lost = in_scan | in_ho | sinr_bad | rssi_bad | cong_draw
        # 归因（优先级：切换认证 > 扫描 > 干扰/SINR > 拥塞），只统计实际丢包
        # HANDOFF 的前 30ms 是 off-channel 扫描段，之后才是认证段
        scan_boundary = self.ho_until - self.ac.handoff_outage_s()
        ho_scan = lost & in_ho & (t < scan_boundary)
        ho_auth = lost & in_ho & ~ho_scan
        scan_only = lost & in_scan & ~in_ho
        phys = lost & ~in_ho & ~in_scan
        phys_rf = phys & (sinr_bad | rssi_bad)
        phys_cong = phys & ~(sinr_bad | rssi_bad) & cong_draw
        self.loss_auth += ho_auth
        self.loss_scan += (ho_scan | scan_only)
        self.loss_sinr += phys_rf
        self.loss_cong += phys_cong
        self.pkt_lost += lost
        self.ho_scan_loss += ho_scan
        self.ho_auth_loss += ho_auth
        self.run_scan += (scan_only | ho_scan)
        self.run_sinr += phys_rf
        self.run_cong += phys_cong

        # gap 统计：连续丢包串
        good = ~lost
        self.gap_run[lost] += 1
        ended = good & (self.gap_run > 0)
        for c in np.where(ended)[0]:
            n_lost = int(self.gap_run[c])
            first_bad = int(self.last_good_tick[c]) + 1
            gap_start = first_bad * self.dt
            gap_end = tick * self.dt
            duration = (tick - int(self.last_good_tick[c])) * self.dt
            # 找覆盖该区间的切换事件做真值归因
            label = self._classify_gap_truth(int(c), gap_start, gap_end)
            if label == "interference":
                n_scan, n_rf, n_cong = (int(self.run_scan[c]),
                                        int(self.run_sinr[c]), int(self.run_cong[c]))
                if n_scan >= max(n_rf, n_cong):
                    label = "scan-deaf"
                elif n_cong > n_rf:
                    label = "congestion"
                self.gap_cause_pkts["scan"] += n_scan
                self.gap_cause_pkts["sinr"] += n_rf
                self.gap_cause_pkts["congestion"] += n_cong
            self.gaps.append(dict(
                client=int(c), ts_start=round(float(gap_start), 4),
                ts_end=round(float(gap_end), 4),
                duration_ms=round(float(duration) * 1000.0, 1),
                packets_lost=n_lost, truth=label))
            self.gap_run[c] = 0
            self.run_scan[c] = self.run_sinr[c] = self.run_cong[c] = 0
        self.last_good_tick[good] = tick

    def _classify_gap_truth(self, c: int, gs: float, ge: float) -> str:
        """仿真内部真值：只用于评估诊断器，控制器日志里不含该字段。"""
        for ho in self.ho_queues[c]:
            if ho["client"] != c:
                continue
            s, e = ho["ts"], ho["end_ts"]
            if e >= gs and s <= ge:
                if ho["auth_mode"] == "full" and ho["auth_ms"] >= 150.0:
                    return "auth-slow"
                if ho["sticky_decision"] and ho["rssi_old"] <= RFModel.WEAK_RSSI_DB:
                    return "sticky"
                return "handoff-normal"
        # 无切换：扫描失聪算终端行为类，其余按物理层
        return "interference"

    # ------------------------------------------------------------- 汇总
    def _finalize(self, trace: dict) -> RunArtifacts:
        cfg = self.cfg
        total_pkts = int(self.pkt_sent.sum())
        total_lost = int(self.pkt_lost.sum())
        loss_rate = total_lost / max(1, total_pkts)
        ho_count = len(self.handoffs)
        pingpong = sum(1 for h in self.handoffs if h["pingpong"])
        gap_arr = np.array([g["duration_ms"] for g in self.gaps]) if self.gaps else np.zeros(0)

        # ---- 双向对账：事件级断流时长 vs 逐包统计 ----
        pkt_iv = cfg.voice.packet_interval_s
        # 事件级（状态机声明的断流）
        event_scan_s = sum(h["scan_ms"] for h in self.handoffs) / 1000.0
        event_auth_s = sum(h["auth_ms"] for h in self.handoffs) / 1000.0
        event_total_s = event_scan_s + event_auth_s
        # 逐包视角：HANDOFF 期间丢包数 × 包间隔
        packet_ho_scan_s = float(self.ho_scan_loss.sum()) * pkt_iv
        packet_ho_auth_s = float(self.ho_auth_loss.sum()) * pkt_iv
        packet_ho_total_s = packet_ho_scan_s + packet_ho_auth_s
        # gap 视角：只累计每个 gap 与切换窗口的重叠时长（gap 可能并入了紧邻的干扰丢包）
        packet_gap_ho_s = 0.0
        for g in self.gaps:
            if g["truth"] not in ("auth-slow", "sticky", "handoff-normal"):
                continue
            for ho in self.ho_queues[g["client"]]:
                ov = min(g["ts_end"], ho["end_ts"]) - max(g["ts_start"], ho["ts"])
                if ov > 0:
                    packet_gap_ho_s += ov
        # 周期性扫描（未引发切换）的失聪丢包
        scan_only_pkts = int(self.loss_scan.sum() - self.ho_scan_loss.sum())
        # 事件按 10ms tick 声明、语音包按 20ms 网格采样：
        # 每次切换最多差一个包，再叠加总量 2% 的边界合并容差
        n_ho = max(1, len(self.handoffs))
        tol_ev = n_ho * cfg.voice.packet_interval_s + 0.02 * max(event_total_s, 1e-9)
        tol_gap = n_ho * cfg.voice.packet_interval_s + 0.02 * max(packet_gap_ho_s, 1e-9)
        reconcile = {
            "event_scan_s": round(event_scan_s, 3),
            "event_auth_s": round(event_auth_s, 3),
            "event_handoff_outage_s": round(event_total_s, 3),
            "packet_handoff_scan_s": round(packet_ho_scan_s, 3),
            "packet_handoff_auth_s": round(packet_ho_auth_s, 3),
            "packet_handoff_total_s": round(packet_ho_total_s, 3),
            "packet_gap_handoff_s": round(packet_gap_ho_s, 3),
            "periodic_scan_loss_s": round(scan_only_pkts * pkt_iv, 3),
            "event_vs_packet_diff_s": round(abs(event_total_s - packet_ho_total_s), 3),
            "gap_vs_packet_diff_s": round(abs(packet_gap_ho_s - packet_ho_total_s), 3),
            "packets_lost_total": total_lost,
            "loss_breakdown": dict(
                auth=int(self.loss_auth.sum()), scan=int(self.loss_scan.sum()),
                sinr=int(self.loss_sinr.sum()), congestion=int(self.loss_cong.sum())),
            "loss_accounted": int(self.loss_auth.sum() + self.loss_scan.sum() +
                                  self.loss_sinr.sum() + self.loss_cong.sum()),
            "match": (
                abs(event_total_s - packet_ho_total_s) <= tol_ev
                and abs(packet_gap_ho_s - packet_ho_total_s) <= tol_gap
                and int(self.loss_auth.sum() + self.loss_scan.sum() +
                        self.loss_sinr.sum() + self.loss_cong.sum()) == total_lost),
        }

        from .config import r_factor, mos_from_r
        r = r_factor(loss_rate, cfg.voice)
        per_client_loss = (self.pkt_lost / np.maximum(1, self.pkt_sent))
        summary = dict(
            duration_s=cfg.duration_s, n_clients=self.n, n_ap=self.rf.n_ap,
            auth_mode=self.ac.mode, radius_oneway_ms=self.ac.radius_oneway_ms,
            sticky=self.rc.sticky,
            scan_interval_s=self.rc.scan_interval_s,
            rssi_roam_threshold=self.rc.rssi_roam_threshold,
            hysteresis_db=self.rc.hysteresis_db,
            handoffs=ho_count,
            handoffs_per_client=round(ho_count / self.n, 2),
            pingpong_handoffs=pingpong,
            packets_sent=total_pkts, packets_lost=total_lost,
            loss_rate=round(loss_rate, 5),
            mos=round(mos_from_r(r), 2), r_factor=round(r, 1),
            gap_count=len(self.gaps),
            mean_gap_ms=round(float(gap_arr.mean()), 1) if gap_arr.size else 0.0,
            p95_gap_ms=round(float(np.percentile(gap_arr, 95)), 1) if gap_arr.size else 0.0,
            max_gap_ms=round(float(gap_arr.max()), 1) if gap_arr.size else 0.0,
            total_outage_s=round(float(gap_arr.sum()) / 1000.0, 2),
            median_client_loss_rate=round(float(np.median(per_client_loss)), 5),
            worst_client_loss_rate=round(float(per_client_loss.max()), 5),
        )
        return RunArtifacts(summary=summary, handoffs=self.handoffs, gaps=self.gaps,
                            controller_log=self.controller_log, trace=trace,
                            reconcile=reconcile)


def rf_mean_at(rf: RFModel, x: float, y: float) -> np.ndarray:
    ix = int(np.clip(np.floor(x / rf.res), 0, rf.nx - 1))
    iy = int(np.clip(np.floor(y / rf.res), 0, rf.ny - 1))
    return rf.mean_rssi[:, iy, ix].copy()
