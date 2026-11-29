"""仓库无线网漫游模拟核心库.

包含: 仓库布局/货架, AP 布放与信道分配, RF 传播模型(路径损耗+货架衰减+同频干扰),
终端漫游状态机(扫描/门限/迟滞/粘着/乒乓保护), 三种认证方式(完整 802.1X / 预认证 /
802.11r 快速切换), 语音流逐包统计.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

CHANNELS = [1, 6, 11]
CH_IDX = {c: i for i, c in enumerate(CHANNELS)}
NOISE_DBM = -97.0          # 热噪声底
AP_HEIGHT = 6.0            # AP 挂高
TERM_HEIGHT = 1.2          # 终端高度
ST_CON, ST_SCAN, ST_ROAM = 0, 1, 2

# SNR(dB) -> 误包率 折线
BP_X = [0.0, 3.0, 6.0, 10.0, 15.0, 20.0, 25.0]
BP_Y = [0.95, 0.60, 0.25, 0.08, 0.02, 0.005, 0.001]


# ================= 布局 =================

@dataclass
class Rack:
    x: float
    y: float
    w: float
    h: float


@dataclass
class AP:
    id: int
    x: float
    y: float
    ch: int = 1
    tx: float = 17.0


class Warehouse:
    """120m x 80m 仓库: 14 排货架(两列, 中间 x=55..65 主通道),
    底部 y<6 打包/发货区, 顶部 y>73 暂存区, 左侧 x<10 收货区."""

    def __init__(self):
        self.width = 120.0
        self.height = 80.0
        self.racks = []
        self.aisle_ys = []
        y = 6.0
        while y + 1.2 <= 73.0:
            self.racks.append(Rack(10.0, y, 45.0, 1.2))
            self.racks.append(Rack(65.0, y, 45.0, 1.2))
            self.aisle_ys.append(y + 1.2 + 1.8)   # 通道中心线
            y += 4.8
        self.aps = []
        aid = 0
        for k, ay in enumerate(self.aisle_ys):
            xs = (22.0, 60.0, 98.0) if k % 2 == 0 else (34.0, 72.0, 104.0)
            for x in xs:
                self.aps.append(AP(aid, x, ay))
                aid += 1
        for x, y2 in ((60.0, 77.0), (25.0, 3.0), (95.0, 3.0), (4.0, 40.0)):
            self.aps.append(AP(aid, x, y2))
            aid += 1
        # 信道分配: 局部搜索(模拟控制器 RRM), 代价 = 同信道耦合功率
        # 耦合按 AP 间路径损耗估算, 跨货架排每排 +6dB
        def coupling(a, b):
            d = max(math.hypot(a.x - b.x, a.y - b.y), 1.0)
            pl = 40.0 + 30.0 * math.log10(d) + 6.0 * abs(a.y - b.y) / 4.8
            return 10.0 ** ((a.tx - pl) / 10.0)

        def ch_cost(aps, idx, ch):
            return sum(coupling(aps[idx], o) for j, o in enumerate(aps)
                       if j != idx and o.ch == ch)

        for i, ap in enumerate(self.aps):
            ap.ch = min(CHANNELS, key=lambda ch: sum(
                coupling(ap, o) for o in self.aps[:i] if o.ch == ch))
        for _ in range(30):
            changed = False
            for i, ap in enumerate(self.aps):
                best = min(CHANNELS, key=lambda ch: ch_cost(self.aps, i, ch))
                if ch_cost(self.aps, i, best) < ch_cost(self.aps, i, ap.ch) * 0.9:
                    ap.ch = best
                    changed = True
            if not changed:
                break


# ================= RF 模型 =================

class RFModel:
    """预计算每个 AP 到 1m 网格的 RSSI, 以及每个信道的干扰底."""

    def __init__(self, wh, res=1.0, rack_db=6.0):
        self.res = res
        self.nx = int(wh.width / res) + 1
        self.ny = int(wh.height / res) + 1
        xs = np.arange(self.nx) * res
        ys = np.arange(self.ny) * res
        rack_mask = np.zeros((self.ny, self.nx), dtype=bool)
        for r in wh.racks:
            x0 = int(r.x / res)
            x1 = int((r.x + r.w) / res)
            y0 = int(r.y / res)
            y1 = max(int((r.y + r.h) / res), int(r.y / res) + 1)
            rack_mask[y0:y1 + 1, x0:x1 + 1] = True
        n_ap = len(wh.aps)
        self.rssi = np.zeros((n_ap, self.ny, self.nx), dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        dz = AP_HEIGHT - TERM_HEIGHT
        K = 48  # 每个 AP->栅格线段采样点数, 估算穿货架长度
        for ai, ap in enumerate(wh.aps):
            dx = gx - ap.x
            dy = gy - ap.y
            d2d = np.sqrt(dx * dx + dy * dy)
            d3 = np.sqrt(d2d * d2d + dz * dz)
            pl = 40.0 + 30.0 * np.log10(np.maximum(d3, 1.0))
            inside = np.zeros((self.ny, self.nx))
            for tt in np.linspace(0, 1, K)[1:]:
                px = ap.x + dx * tt
                py = ap.y + dy * tt
                ix = np.clip((px / res).astype(int), 0, self.nx - 1)
                iy = np.clip((py / res).astype(int), 0, self.ny - 1)
                inside += rack_mask[iy, ix]
            length_inside = inside / (K - 1) * d2d
            att = np.minimum(rack_db * length_inside / 1.2, 30.0)
            self.rssi[ai] = ap.tx - pl - att
        self.best_rssi = self.rssi.max(axis=0)
        # 每个信道的干扰底(同信道所有 AP 功率叠加 + 热噪声)
        self.intf = np.zeros((len(CHANNELS), self.ny, self.nx), dtype=np.float32)
        noise_mw = 10 ** (NOISE_DBM / 10.0)
        for ci, ch in enumerate(CHANNELS):
            p = np.full((self.ny, self.nx), noise_mw)
            for ai, ap in enumerate(wh.aps):
                if ap.ch == ch:
                    p += 10.0 ** (self.rssi[ai] / 10.0)
            self.intf[ci] = 10.0 * np.log10(p)
        # 每个位置按"关联最强 RSSI 的 AP"计算实际可得 SNR(排除自身功率)
        best_ap_idx = self.rssi.argmax(axis=0)
        self.serving_snr = np.full((self.ny, self.nx), -1e9, dtype=np.float32)
        noise_mw_arr = np.full((self.ny, self.nx), noise_mw)
        for ai, ap in enumerate(wh.aps):
            ci = CH_IDX[ap.ch]
            m = best_ap_idx == ai
            if not m.any():
                continue
            intf_excl = np.maximum(10.0 ** (self.intf[ci] / 10.0)
                                   - 10.0 ** (self.rssi[ai] / 10.0), noise_mw_arr)
            snr = self.rssi[ai] - 10.0 * np.log10(intf_excl)
            self.serving_snr = np.where(m, snr, self.serving_snr)

    def cell(self, x, y):
        ix = np.clip(np.asarray(x) / self.res, 0, self.nx - 1).astype(int)
        iy = np.clip(np.asarray(y) / self.res, 0, self.ny - 1).astype(int)
        return ix, iy


# ================= 配置 =================

@dataclass
class Cfg:
    n_terminals: int = 100
    duration: float = 180.0
    tick: float = 0.02           # 20ms, 对齐语音包间隔
    seed: int = 1
    auth_mode: str = "full"      # full | preauth | ft
    server_rtt_ms: float = 120.0 # 认证服务器(总部)往返时延
    roam_threshold: float = -72.0
    hysteresis: float = 4.0
    scan_interval: float = 5.0
    min_dwell: float = 2.0
    pingpong_guard: float = 4.0
    quality_trigger: bool = True   # 误包率恶化时主动漫游(新型终端); 老式粘着终端关闭
    record: bool = False         # 记录回放帧
    controller_log: bool = False # 输出控制器日志
    trace: bool = False          # 记录逐 tick snr/拥塞/余量(供 Q4 真值)
    groups: tuple = ()           # ((比例, 参数覆盖dict), ...) 混合终端群


# ================= 终端 =================

class Terminal:
    __slots__ = (
        "id", "p", "x", "y", "speed", "wps", "wp_i", "pause_until", "path_id",
        "ap", "state", "state_until", "last_scan", "cand_ap", "cand_rssi",
        "dwell_until", "last_roam_t", "weak_since", "preauthed", "preauth_pend",
        "roam_count", "pingpong", "roam_hist", "rng", "target_ap",
        "roam_start", "roam_auth_ms", "roam_cause", "roam_from",
    )

    def __init__(self, tid, params, wh, rng):
        self.id = tid
        self.p = params
        self.rng = rng
        # 初始位置: 随机通道内某点(模拟班次进行中, 而不是全员从收货区出发)
        self.x = rng.uniform(12.0, 108.0)
        self.y = rng.choice(wh.aisle_ys)
        self.speed = rng.uniform(1.0, 1.4)
        self.path_id = 0
        self.wps = []
        self.wp_i = 0
        self.pause_until = 0.0
        self._new_path(wh)
        self.ap = -1
        self.state = ST_CON
        self.state_until = 0.0
        self.last_scan = -rng.uniform(0, params.scan_interval)
        self.cand_ap = -1
        self.cand_rssi = -1e9
        self.dwell_until = 1.0
        self.last_roam_t = -100.0
        self.weak_since = None
        self.preauthed = {}      # ap -> 过期时刻
        self.preauth_pend = None # (ap, ready_t)
        self.roam_count = 0
        self.pingpong = 0
        self.roam_hist = []
        self.target_ap = -1
        self.roam_start = 0.0
        self.roam_auth_ms = 0.0
        self.roam_cause = ""
        self.roam_from = -1

    # ---- 拣货路径 ----
    def _route(self, x0, y0, x1, y1):
        if abs(y0 - y1) < 2.0:
            return [(x1, y1)]
        # 三条纵向通道: 收货区 x=5, 主通道 x=60, 右侧 x=112, 选最短
        best, best_d = None, None
        for cx in (5.0, 60.0, 112.0):
            d = abs(x0 - cx) + abs(y0 - y1) + abs(cx - x1)
            if best_d is None or d < best_d:
                best, best_d = cx, d
        return [(best, y0), (best, y1), (x1, y1)]

    def _new_path(self, wh):
        rng = self.rng
        picks = []
        for _ in range(rng.randint(5, 9)):
            r = rng.choice(wh.racks)
            fx = r.x + rng.uniform(2.0, r.w - 2.0)
            fy = r.y - 0.7 if rng.random() < 0.5 else r.y + r.h + 0.7
            picks.append((fx, fy))
        end = (rng.uniform(15.0, 105.0), 3.0)
        pts = picks + [end]
        wps = []
        cx, cy = self.x, self.y
        for i, (px, py) in enumerate(pts):
            seg = self._route(cx, cy, px, py)
            for j, (sx, sy) in enumerate(seg):
                is_pick = (j == len(seg) - 1) and (i < len(picks))
                wps.append((sx, sy, is_pick))
            cx, cy = px, py
        self.wps = wps
        self.wp_i = 0
        self.path_id += 1

    def move(self, t, dt, wh):
        if t < self.pause_until:
            return
        tx, ty, is_pick = self.wps[self.wp_i]
        dx, dy = tx - self.x, ty - self.y
        d = math.hypot(dx, dy)
        step = self.speed * dt
        if d <= step:
            self.x, self.y = tx, ty
            self.wp_i += 1
            if is_pick:
                self.pause_until = t + self.rng.uniform(2.0, 6.0)
            if self.wp_i >= len(self.wps):
                self._new_path(wh)
        else:
            self.x += dx / d * step
            self.y += dy / d * step

    # ---- 漫游状态机 ----
    def _auth_cost_ms(self):
        mode = self.p.auth_mode
        if mode == "ft":
            return 12.0                      # 802.11r: 缓存密钥, 空口两帧
        if mode == "preauth" and self.target_ap in self.preauthed:
            return 20.0                      # 预认证完成: 只剩重关联+四次握手
        return 25.0 + 6.0 * self.p.server_rtt_ms  # 完整 802.1X: ~6 次往返

    def _start_roam(self, t, sim, cause):
        if self.cand_ap >= 0 and self.cand_ap != self.ap:
            self.target_ap = self.cand_ap
        else:
            alt = int(sim.best_ap[self.id])
            if alt == self.ap:
                return  # 没有更好的选择, 不切
            self.target_ap = alt
        self.roam_from = self.ap
        self.roam_auth_ms = self._auth_cost_ms()
        self.roam_start = t
        self.roam_cause = cause
        self.state = ST_ROAM
        self.state_until = t + (self.roam_auth_ms + 8.0) / 1000.0
        self.roam_count += 1
        if self.roam_hist and self.roam_hist[-1][1] == self.target_ap \
                and t - self.roam_hist[-1][0] < 10.0:
            self.pingpong += 1
        self.roam_hist.append((t, self.roam_from, self.target_ap))
        self.last_roam_t = t
        sim.roams.append({
            "t": round(t, 2), "term": self.id, "frm": self.roam_from,
            "to": self.target_ap, "cause": cause,
            "auth_ms": round(self.roam_auth_ms, 1), "path": self.path_id,
            "x": round(self.x, 1), "y": round(self.y, 1),
        })
        if sim.cfg.controller_log:
            mac = "term-%03d" % self.id
            reason = 4 if cause == "forced" else 8
            sim.logs.append({"t": round(t, 3), "mac": mac, "ap": self.roam_from,
                             "ev": "deauth", "reason": reason})
            sim.logs.append({"t": round(t, 3), "mac": mac, "ap": self.target_ap,
                             "ev": "auth_start"})

    def step(self, t, sim):
        if self.state == ST_ROAM:
            if t >= self.state_until:
                self.ap = self.target_ap
                self.state = ST_CON
                self.dwell_until = t + self.p.min_dwell
                self.cand_ap = -1
                self.cand_rssi = -1e9
                if sim.cfg.controller_log:
                    mac = "term-%03d" % self.id
                    sim.logs.append({"t": round(t, 3), "mac": mac, "ap": self.ap,
                                     "ev": "auth_ok", "dur_ms": round(self.roam_auth_ms, 1)})
                    sim.logs.append({"t": round(t, 3), "mac": mac, "ap": self.ap,
                                     "ev": "assoc"})
            return
        if self.state == ST_SCAN and t >= self.state_until:
            self.state = ST_CON
            self.cand_ap = int(sim.best_ap[self.id])
            self.cand_rssi = float(sim.best_rssi_t[self.id])
            if sim.cfg.controller_log and self.cand_ap >= 0:
                sim.logs.append({"t": round(t, 2), "mac": "term-%03d" % self.id,
                                 "ev": "neighbor", "cand": self.cand_ap,
                                 "dbm": round(self.cand_rssi, 1)})
            # 预认证: 通过当前 AP 向候选 AP 提前做 802.1X
            if self.p.auth_mode == "preauth" and self.cand_ap >= 0 \
                    and self.cand_ap not in self.preauthed and self.preauth_pend is None:
                self.preauth_pend = (self.cand_ap,
                                     t + (2.0 * self.p.server_rtt_ms + 10.0) / 1000.0)
        if self.preauth_pend is not None and t >= self.preauth_pend[1]:
            ap, _ = self.preauth_pend
            self.preauthed[ap] = t + 60.0
            self.preauth_pend = None
        if self.preauthed:
            for ap in [a for a, exp in self.preauthed.items() if exp < t]:
                del self.preauthed[ap]

        serving = float(sim.serving[self.id])
        if serving < -86.0:
            if self.weak_since is None:
                self.weak_since = t
        else:
            self.weak_since = None
        if self.state != ST_CON:
            return
        if t - self.last_scan >= self.p.scan_interval:
            self.state = ST_SCAN
            self.state_until = t + 0.06
            self.last_scan = t
        if t < self.dwell_until:
            return
        forced = self.weak_since is not None and (t - self.weak_since) > 0.6
        better = self.cand_ap >= 0 and self.cand_rssi > serving + self.p.hysteresis
        quality_bad = self.p.quality_trigger and sim.per_est[self.id] > 0.3
        better_loose = self.cand_ap >= 0 and self.cand_rssi > serving + 3.0
        if forced and self.cand_ap >= 0:
            self._start_roam(t, sim, "forced")
        elif quality_bad and better_loose and t - self.last_roam_t > self.p.pingpong_guard:
            self._start_roam(t, sim, "quality")
        elif serving < self.p.roam_threshold and better \
                and t - self.last_roam_t > self.p.pingpong_guard:
            self._start_roam(t, sim, "threshold")


# ================= 仿真器 =================

_WH = None
_RF = None


def get_env():
    global _WH, _RF
    if _WH is None:
        _WH = Warehouse()
        _RF = RFModel(_WH)
    return _WH, _RF


class Sim:
    def __init__(self, cfg):
        self.cfg = cfg
        self.wh, self.rf = get_env()
        rng = random.Random(cfg.seed)
        self.nprng = np.random.default_rng(cfg.seed)
        n_ap = len(self.wh.aps)
        # 同信道且距离 <35m 的 AP 邻接矩阵(拥塞空气时间共享)
        self.coch = np.zeros((n_ap, n_ap))
        for a in self.wh.aps:
            for b in self.wh.aps:
                if a.ch == b.ch and (a.x - b.x) ** 2 + (a.y - b.y) ** 2 < 35 ** 2:
                    self.coch[a.id, b.id] = 1.0
        self.ap_ch_idx = np.array([CH_IDX[a.ch] for a in self.wh.aps])
        # 终端参数(支持混合群组)
        self.terms = []
        n = cfg.n_terminals
        groups = list(cfg.groups) or [(1.0, {})]
        for i in range(n):
            r = rng.random()
            acc = 0.0
            ov = {}
            for frac, o in groups:
                acc += frac
                if r <= acc:
                    ov = o
                    break
            p = SimpleNamespace(
                auth_mode=ov.get("auth_mode", cfg.auth_mode),
                server_rtt_ms=ov.get("server_rtt_ms", cfg.server_rtt_ms),
                roam_threshold=ov.get("roam_threshold", cfg.roam_threshold),
                hysteresis=ov.get("hysteresis", cfg.hysteresis),
                scan_interval=ov.get("scan_interval", cfg.scan_interval),
                min_dwell=ov.get("min_dwell", cfg.min_dwell),
                pingpong_guard=ov.get("pingpong_guard", cfg.pingpong_guard),
                quality_trigger=ov.get("quality_trigger", cfg.quality_trigger),
            )
            self.terms.append(Terminal(i, p, self.wh, random.Random(cfg.seed * 1000 + i)))
        N = n
        self.N = N
        self.xs = np.array([t.x for t in self.terms])
        self.ys = np.array([t.y for t in self.terms])
        self.ap_of = np.zeros(N, dtype=int)
        self.state = np.zeros(N, dtype=np.int8)
        self.shadow = np.zeros(N)
        self.serving = np.zeros(N)
        self.best_ap = np.zeros(N, dtype=int)
        self.best_rssi_t = np.full(N, -1e9)
        self.snr = np.zeros(N)
        self.cong = np.zeros(N)
        self.per_est = np.zeros(N)
        self.roams = []
        self.logs = []
        # 初始关联
        ix, iy = self.rf.cell(self.xs, self.ys)
        all_r = self.rf.rssi[:, iy, ix]
        self.ap_of = all_r.argmax(axis=0)
        for i, tm in enumerate(self.terms):
            tm.ap = int(self.ap_of[i])
        self._update_rf(0.0)

    def _update_rf(self, t):
        rf = self.rf
        ix, iy = rf.cell(self.xs, self.ys)
        all_r = rf.rssi[:, iy, ix].astype(np.float64)
        self.shadow = np.clip(0.95 * self.shadow + self.nprng.normal(0, 1.0, self.N), -6, 6)
        all_r += self.shadow[None, :]
        ar = np.arange(self.N)
        self.serving = all_r[self.ap_of, ar]
        masked = all_r.copy()
        masked[self.ap_of, ar] = -1e9
        self.best_ap = masked.argmax(axis=0)
        self.best_rssi_t = masked[self.best_ap, ar]
        # 干扰 = 同信道其他 AP 之和(扣除服务 AP 自身) + 噪声底
        own = rf.rssi[self.ap_of, iy, ix].astype(np.float64)
        intf = rf.intf[self.ap_ch_idx[self.ap_of], iy, ix].astype(np.float64)
        intf_mw = np.maximum(10.0 ** (intf / 10.0) - 10.0 ** (own / 10.0),
                             10.0 ** (NOISE_DBM / 10.0))
        self.snr = self.serving - 10.0 * np.log10(intf_mw)
        ap_load = np.bincount(self.ap_of, minlength=len(self.wh.aps)).astype(float)
        n_eff = np.einsum("ij,j->i", self.coch[self.ap_of], ap_load)
        self.cong = np.clip(0.003 * (n_eff - 12.0), 0.0, 0.35)
        self.ap_load = ap_load

    def run(self):
        cfg = self.cfg
        tick = cfg.tick
        ntick = int(cfg.duration / tick)
        N = self.N
        lost = np.zeros((N, ntick), dtype=bool)
        frames = []
        trace = {"snr": [], "cong": [], "margin": [], "best": [], "state": []} if cfg.trace else None
        rec_every = 10  # 5Hz 回放
        for it in range(ntick):
            t = it * tick
            for i, tm in enumerate(self.terms):
                tm.move(t, tick, self.wh)
                self.xs[i] = tm.x
                self.ys[i] = tm.y
            if it % 5 == 0:
                self._update_rf(t)
            for tm in self.terms:
                tm.step(t, self)
                self.ap_of[tm.id] = tm.ap
                self.state[tm.id] = tm.state
            # 语音包逐包判定 (G.711 20ms)
            fade = self.nprng.normal(0, 2.5, N)
            per = np.interp(self.snr + fade, BP_X, BP_Y)
            p = per + self.cong + np.where(self.state == ST_SCAN, 0.15, 0.0)
            lost[:, it] = (self.state == ST_ROAM) | (self.nprng.random(N) < p)
            self.per_est = 0.98 * self.per_est + 0.02 * lost[:, it]
            # 控制器日志: 周期 RSSI / 信道利用率
            if cfg.controller_log:
                if it % 50 == 0:
                    for tm in self.terms:
                        self.logs.append({"t": round(t, 2), "mac": "term-%03d" % tm.id,
                                          "ap": tm.ap, "ev": "rssi",
                                          "dbm": round(float(self.serving[tm.id]), 1)})
                if it % 50 == 0:
                    coch_load = np.einsum("ij,j->i", self.coch, self.ap_load)
                    util = np.clip(0.1 + 0.07 * self.ap_load
                                   + 0.02 * (coch_load - self.ap_load), 0, 0.98)
                    for ap in self.wh.aps:
                        self.logs.append({"t": round(t, 2), "ap": ap.id, "ev": "util",
                                          "ch": ap.ch, "util": round(float(util[ap.id]), 2)})
            if cfg.trace:
                trace["snr"].append(self.snr.astype(np.float16))
                trace["cong"].append(self.cong.astype(np.float16))
                trace["margin"].append((self.best_rssi_t - self.serving).astype(np.float16))
                trace["best"].append(self.best_rssi_t.astype(np.float16))
                trace["state"].append(self.state.copy())
            if cfg.record and it % rec_every == 0:
                frames.append((np.round(self.xs, 1), np.round(self.ys, 1),
                               self.ap_of.copy(), self.state.copy()))
        out = {"cfg": cfg, "lost": lost, "roams": self.roams, "logs": self.logs,
               "frames": frames, "terms": self.terms}
        if cfg.trace:
            out["trace"] = {k: np.stack(v) for k, v in trace.items()}
        return out


# ================= 统计 =================

def find_gaps(lost_row, tick, min_len=2):
    l = lost_row.astype(np.int8)
    d = np.diff(np.concatenate(([0], l, [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return [(s * tick, (e - s) * tick) for s, e in zip(starts, ends) if e - s >= min_len]


def analyze(out):
    """逐包统计: 丢包率/断续, 并把每次漫游的推演时长和实测断续对上."""
    cfg = out["cfg"]
    lost = out["lost"]
    tick = cfg.tick
    N = lost.shape[0]
    terms = out["terms"]
    gaps_by_term = [find_gaps(lost[i], tick) for i in range(N)]
    # 每次漫游: 推演断续 = 认证耗时+重关联开销; 实测 = 与漫游窗口重叠的丢包段
    pairs = []
    clean = []
    roams_by_term = {}
    for r in out["roams"]:
        roams_by_term.setdefault(r["term"], []).append(r)
    for r in out["roams"]:
        tid = r["term"]
        t0 = r["t"]
        t1 = t0 + (r["auth_ms"] + 8.0) / 1000.0
        meas = 0.0
        for g0, gd in gaps_by_term[tid]:
            if g0 <= t1 + 0.1 and g0 + gd >= t0 - 0.05:
                meas = max(meas, gd)
        pred = (r["auth_ms"] + 8.0) / 1000.0
        r["gap_meas_ms"] = round(meas * 1000, 1)
        r["gap_pred_ms"] = round(pred * 1000, 1)
        # 断续段相对切换窗口的前后延伸(触发前损伤/切后恢复)
        pre_ext = post_ext = 0.0
        for g0, gd in gaps_by_term[tid]:
            if g0 <= t1 + 0.1 and g0 + gd >= t0 - 0.05 and gd >= meas - 1e-9:
                pre_ext = max(0.0, t0 - g0)
                post_ext = max(0.0, g0 + gd - t1)
        r["pre_ext_ms"] = round(pre_ext * 1000, 1)
        r["post_ext_ms"] = round(post_ext * 1000, 1)
        pairs.append((pred * 1000.0, meas * 1000.0))
        # 干净漫游: 前后 2s 内无其他漫游, 断续不被多次漫游合并
        others = [o for o in roams_by_term[tid] if o is not r and abs(o["t"] - t0) < 2.0]
        if not others:
            clean.append((pred * 1000.0, meas * 1000.0))
    pairs = np.array(pairs) if pairs else np.zeros((0, 2))
    clean = np.array(clean) if clean else np.zeros((0, 2))
    all_gaps = [g for gs in gaps_by_term for g in gs]
    gaps60 = [g for g in all_gaps if g[1] >= 0.06]
    per_path = {}
    for r in out["roams"]:
        per_path.setdefault(r["path"], 0)
        per_path[r["path"]] += 1
    # 每类触发的平均前延伸(用于推演公式修正项)
    ext_by_cause = {}
    for r in out["roams"]:
        e = ext_by_cause.setdefault(r["cause"], [])
        e.append((r.get("pre_ext_ms", 0.0), r.get("post_ext_ms", 0.0)))
    ext_stats = {c: {"pre_ms": round(float(np.mean([x[0] for x in v])), 1),
                     "post_ms": round(float(np.mean([x[1] for x in v])), 1),
                     "n": len(v)} for c, v in ext_by_cause.items()}
    summary = {
        "loss_pct": round(100.0 * lost.mean(), 3),
        "ext_by_cause": ext_stats,
        "validation_clean": {
            "n": len(clean),
            "mae_ms": round(float(np.abs(clean[:, 0] - clean[:, 1]).mean()), 1) if len(clean) else 0.0,
            "pred_mean_ms": round(float(clean[:, 0].mean()), 1) if len(clean) else 0.0,
            "meas_mean_ms": round(float(clean[:, 1].mean()), 1) if len(clean) else 0.0,
        },
        "n_roams": len(out["roams"]),
        "roams_per_min": round(len(out["roams"]) / (cfg.duration / 60.0) / N, 3),
        "pingpong": sum(t.pingpong for t in terms),
        "gaps60": len(gaps60),
        "gap_time_s": round(sum(g[1] for g in gaps60), 2),
        "max_gap_ms": round(max((g[1] for g in all_gaps), default=0.0) * 1000, 1),
        "per_path_roams": sorted(per_path.values()),
        "validation": {
            "n": len(pairs),
            "mae_ms": round(float(np.abs(pairs[:, 0] - pairs[:, 1]).mean()), 1) if len(pairs) else 0.0,
            "pred_mean_ms": round(float(pairs[:, 0].mean()), 1) if len(pairs) else 0.0,
            "meas_mean_ms": round(float(pairs[:, 1].mean()), 1) if len(pairs) else 0.0,
        },
    }
    return summary, gaps_by_term
