"""仓库布局：货架/墙体几何、AP 布放（48 个）、通道图与拣货路径。

坐标系：米，原点在仓库西南角，x 向东，y 向北。
"""
from __future__ import annotations

import math
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


@dataclass
class AP:
    ap_id: int
    name: str
    x: float
    y: float
    height: float
    channel: int          # 1 / 6 / 11（本仿真只复用三个非重叠信道）
    tx_power_dbm: float


@dataclass
class Path:
    """一条拣货路径：折线节点 + 累计长度，按固定速度插值定位。"""
    points: np.ndarray                  # (N,2)
    cum_dist: np.ndarray                # (N,)
    speed: float

    def length(self) -> float:
        return float(self.cum_dist[-1])

    def position(self, dist: float) -> Tuple[float, float]:
        d = max(0.0, min(dist, self.length()))
        idx = int(np.searchsorted(self.cum_dist, d, side="right") - 1)
        idx = max(0, min(idx, len(self.points) - 2))
        seg = self.cum_dist[idx + 1] - self.cum_dist[idx]
        frac = 0.0 if seg <= 0 else (d - self.cum_dist[idx]) / seg
        x = self.points[idx, 0] + frac * (self.points[idx + 1, 0] - self.points[idx, 0])
        y = self.points[idx, 1] + frac * (self.points[idx + 1, 1] - self.points[idx, 1])
        return x, y


# 信道中心频率仅用于展示，实际模型只用同频/异频关系
CHANNEL_MHZ = {1: 2412, 6: 2437, 11: 2462,
               36: 5180, 40: 5200, 44: 5220, 48: 5240,
               52: 5260, 56: 5280, 60: 5300, 64: 5320}

# 两种规划：5GHz 8 信道（默认，同频复用距离大）；2.4GHz 3 信道（遗留问题部署）
CHANNEL_PLANS = {
    "5g": [36, 40, 44, 48, 52, 56, 60, 64],
    "2.4g": [1, 6, 11],
}


class WarehouseLayout:
    def __init__(self, seed: int = 42, band: str = "5g", tx_power_dbm: float = 17.0):
        self.W = 140.0
        self.H = 90.0
        self.band = band
        self.channels_plan = CHANNEL_PLANS[band]
        self.tx_power_dbm = tx_power_dbm
        self.rng = np.random.default_rng(seed)

        # ---- 货架：8 排，每排被两条横向通道切成 3 个货块，共 24 个 ----
        self.rack_band_h = 6.0
        self.aisle_w = 3.0
        self.band_pitch = 9.0
        self.band_y0 = 8.0
        self.cross_aisles = (45.0, 93.0)      # 两条纵向通道中心线
        self.cross_aisle_w = 3.5
        self.racks: List[Rect] = []
        for r in range(8):
            y0 = self.band_y0 + r * self.band_pitch
            y1 = y0 + self.rack_band_h
            edges = [4.0, self.cross_aisles[0] - self.cross_aisle_w / 2,
                     self.cross_aisles[0] + self.cross_aisle_w / 2,
                     self.cross_aisles[1] - self.cross_aisle_w / 2,
                     self.cross_aisles[1] + self.cross_aisle_w / 2, self.W - 4.0]
            for k in range(3):
                self.racks.append(Rect(edges[2 * k], y0, edges[2 * k + 1], y1))

        # ---- 墙体：右下角办公区 + 北侧装卸口隔墙 ----
        self.walls: List[Rect] = [
            Rect(120.0, 77.0, self.W, self.H),       # 办公区（封闭）
            Rect(0.0, 7.9, 30.0, 8.1),               # 装卸口薄墙，留门在 30m 以东
        ]

        # ---- 可行走通道中心线 ----
        self.h_lines = [4.0] + [self.band_y0 + self.rack_band_h + self.aisle_w / 2
                                + r * self.band_pitch for r in range(7)] + [85.0]
        self.v_lines = [8.0, 45.0, 93.0, 132.0]

        self._build_graph()
        self.aps = self._build_aps()

    # ------------------------------------------------------------ AP
    def _build_aps(self) -> List[AP]:
        aps: List[AP] = []
        xs = [15.0, 37.5, 60.0, 82.5, 105.0, 127.5]
        ys = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
        n_ch = len(self.channels_plan)
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                ap_id = j * 6 + i
                if self.band == "5g":
                    # 8 信道棋盘：同频 AP 至少隔两行或两列
                    ch = self.channels_plan[(i + 3 * j) % n_ch]
                else:
                    ch = self.channels_plan[(i + j) % n_ch]
                aps.append(AP(
                    ap_id=ap_id,
                    name=f"AP-{ap_id + 1:02d}",
                    x=x, y=y, height=8.0,
                    channel=ch,
                    tx_power_dbm=self.tx_power_dbm,
                ))
        return aps

    # ------------------------------------------------------------ 通道图
    def _build_graph(self) -> None:
        # 横向通道上每 10m 一个节点，纵向通道在横线交汇处节点
        nodes: Dict[Tuple[int, int], Tuple[float, float]] = {}
        h_xs = sorted(set([8.0, 45.0, 93.0, 132.0] +
                          [float(x) for x in range(20, 130, 10)]))
        self.node_pos: List[Tuple[float, float]] = []
        self.h_nodes: Dict[int, List[int]] = defaultdict(list)
        self.v_nodes: Dict[int, List[int]] = defaultdict(list)
        pos_to_id: Dict[Tuple[float, float], int] = {}

        def get_node(x: float, y: float) -> int:
            key = (round(x, 2), round(y, 2))
            if key not in pos_to_id:
                pos_to_id[key] = len(self.node_pos)
                self.node_pos.append(key)
            return pos_to_id[key]

        for hi, y in enumerate(self.h_lines):
            for x in h_xs:
                nid = get_node(x, y)
                self.h_nodes[hi].append(nid)
        for vi, x in enumerate(self.v_lines):
            for y in self.h_lines:
                nid = get_node(x, y)
                self.v_nodes[vi].append(nid)

        self.adj: Dict[int, List[int]] = defaultdict(list)
        for ids in self.h_nodes.values():
            for a, b in zip(ids, ids[1:]):
                self.adj[a].append(b)
                self.adj[b].append(a)
        for ids in self.v_nodes.values():
            for a, b in zip(ids, ids[1:]):
                self.adj[a].append(b)
                self.adj[b].append(a)
        # 打包台（南侧）与拣货面节点集合
        self.packing_nodes = [pos_to_id[(x, 85.0)] for x in (45.0, 93.0)]
        self.pick_nodes = [nid for hi, ids in self.h_nodes.items()
                           for nid in ids if 0 < hi < len(self.h_lines) - 1]

    def shortest_path(self, src: int, dst: int) -> List[int]:
        q = deque([src])
        prev = {src: -1}
        while q:
            u = q.popleft()
            if u == dst:
                break
            for v in self.adj[u]:
                if v not in prev:
                    prev[v] = u
                    q.append(v)
        out = []
        u = dst
        while u != -1:
            out.append(u)
            u = prev[u]
        return out[::-1]

    # ------------------------------------------------------------ 拣货路径
    def generate_pick_path(self, speed: float, hot_aisle: int = 3) -> Path:
        """从打包台出发，顺序访问 9~15 个拣货面，再回打包台。"""
        n_picks = int(self.rng.integers(9, 16))
        start = self.rng.choice(self.packing_nodes).item()
        # 热点通道权重更高，制造高峰同通道十几人的拥挤
        weights = []
        for nid in self.pick_nodes:
            x, y = self.node_pos[nid]
            hi = self.h_lines.index(y)
            w = 3.0 if hi == hot_aisle else 1.0
            weights.append(w)
        weights = np.array(weights) / sum(weights)
        targets = list(self.rng.choice(self.pick_nodes, size=n_picks, p=weights))
        end = self.rng.choice(self.packing_nodes).item()

        seq = [start]
        cur = start
        for t in targets:
            t = int(t)
            sub = self.shortest_path(cur, t)
            seq.extend(sub[1:])
            cur = t
        seq.extend(self.shortest_path(cur, end)[1:])

        pts = np.array([self.node_pos[n] for n in seq], dtype=float)
        # 去掉连续重复点
        keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9]
        pts = pts[keep]
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        return Path(points=pts, cum_dist=cum, speed=speed)

    def generate_clients(self, n_clients: int, speed_mps: float) -> List[Path]:
        paths = []
        for _ in range(n_clients):
            sp = speed_mps * float(self.rng.uniform(0.85, 1.15))
            paths.append(self.generate_pick_path(sp))
        return paths

    # ------------------------------------------------------------ 几何：射线穿货架/墙
    def rack_crossings(self, ap_x: float, ap_y: float,
                       gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        """AP -> 网格点 的连线穿透了几排货架（取每排中线处交点判断）。"""
        count = np.zeros_like(gx, dtype=np.int32)
        dx = gx - ap_x
        dy = gy - ap_y
        for r in range(8):
            ymid = self.band_y0 + r * self.band_pitch + self.rack_band_h / 2.0
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(np.abs(dy) > 1e-9, (ymid - ap_y) / dy, 0.5)
            xmid = ap_x + t * dx
            in_band = (t >= 0.0) & (t <= 1.0)
            in_block = np.zeros_like(gx, dtype=bool)
            for rack in self.racks[r * 3:(r + 1) * 3]:
                in_block |= (xmid >= rack.x0) & (xmid <= rack.x1)
            count += (in_band & in_block).astype(np.int32)
        return count

    def wall_crossings(self, ap_x: float, ap_y: float,
                       gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        count = np.zeros_like(gx, dtype=np.int32)
        for w in self.walls:
            if (w.y1 - w.y0) < 1.0:  # 薄横墙：与墙中线求交
                ymid = (w.y0 + w.y1) / 2.0
                dy = gy - ap_y
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = np.where(np.abs(dy) > 1e-9, (ymid - ap_y) / dy, 0.5)
                xmid = ap_x + t * (gx - ap_x)
                count += (((t >= 0.0) & (t <= 1.0) &
                           (xmid >= w.x0) & (xmid <= w.x1))).astype(np.int32)
            else:  # 厚墙（办公区）：取其中线
                xmid = (w.x0 + w.x1) / 2.0
                dx = gx - ap_x
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = np.where(np.abs(dx) > 1e-9, (xmid - ap_x) / dx, 0.5)
                ymid = ap_y + t * (gy - ap_y)
                count += (((t >= 0.0) & (t <= 1.0) &
                           (ymid >= w.y0) & (ymid <= w.y1))).astype(np.int32)
        return count
