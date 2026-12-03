"""射频模型：均值 RSSI 网格、阴影衰落、快衰落、同频干扰与 SINR、死角判定。"""
from __future__ import annotations

from typing import List

import numpy as np

from .config import RFConfig
from .layout import WarehouseLayout, AP


class RFModel:
    def __init__(self, layout: WarehouseLayout, cfg: RFConfig, seed: int = 42):
        self.layout = layout
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.res = 1.0
        self.gx, self.gy = np.meshgrid(
            np.arange(0.5, layout.W, self.res),
            np.arange(0.5, layout.H, self.res),
        )  # shape (ny, nx)
        self.ny, self.nx = self.gx.shape
        self.n_ap = len(layout.aps)
        self.channels = np.array([ap.channel for ap in layout.aps])
        self.ap_xy = np.array([(ap.x, ap.y) for ap in layout.aps])
        self.cell = 4.0  # 阴影场粗网格 4m

        self.mean_rssi = self._build_mean_grid()          # (n_ap, ny, nx)
        self.mean_sinr = self.sinr_map()                  # 均值 SINR 网格，供漫游打分
        self.shadow = self._build_shadow_fields()         # (n_ap, cy, cx)

    # ------------------------------------------------------------- 均值场
    def _build_mean_grid(self) -> np.ndarray:
        cfg = self.cfg
        out = np.empty((self.n_ap, self.ny, self.nx))
        # 标定关系：20dBm 发射+天线增益后 1m 处 -40dBm，即 rssi = tx - 60 - 路径损耗
        power_offset = -60.0
        for ap in self.layout.aps:
            d3 = np.hypot(np.hypot(self.gx - ap.x, self.gy - ap.y),
                          cfg.ap_height - cfg.client_height)
            pl = 10.0 * cfg.path_loss_exp * np.log10(np.maximum(d3, cfg.ref_dist) / cfg.ref_dist)
            racks = self.layout.rack_crossings(ap.x, ap.y, self.gx, self.gy)
            walls = self.layout.wall_crossings(ap.x, ap.y, self.gx, self.gy)
            rssi = (ap.tx_power_dbm + power_offset - pl
                    - cfg.rack_atten * racks - cfg.wall_atten * walls)
            out[ap.ap_id] = rssi
        return out

    def _build_shadow_fields(self) -> np.ndarray:
        """粗网格上的空间相关高斯场（相邻格相关系数随指数衰减）。"""
        cy, cx = int(self.layout.H / self.cell), int(self.layout.W / self.cell)
        cyy, cxx = np.meshgrid(np.arange(cy), np.arange(cx), indexing="ij")
        # 用距离加权的随机叠加近似相关高斯场
        fields = np.empty((self.n_ap, cy, cx))
        n_blobs = 60
        for a in range(self.n_ap):
            f = np.zeros((cy, cx))
            bx = self.rng.uniform(0, cx, n_blobs)
            by = self.rng.uniform(0, cy, n_blobs)
            bw = self.cfg.shadow_corr_m / self.cell
            amp = self.rng.normal(0, self.cfg.shadow_sigma_db, n_blobs)
            for k in range(n_blobs):
                f += amp[k] * np.exp(-((cxx - bx[k]) ** 2 + (cyy - by[k]) ** 2) / (2 * bw * bw))
            fields[a] = f * (self.cfg.shadow_sigma_db / (f.std() + 1e-9))
        return fields

    def sample_shadow(self, ap_ids: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ci = np.clip((y / self.cell).astype(int), 0, self.shadow.shape[1] - 1)
        cj = np.clip((x / self.cell).astype(int), 0, self.shadow.shape[2] - 1)
        return self.shadow[ap_ids, ci, cj]

    def mean_rssi_at(self, ap_id: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ix = np.clip(np.floor(x / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(np.floor(y / self.res).astype(int), 0, self.ny - 1)
        return self.mean_rssi[ap_id, iy, ix]

    def mean_sinr_at(self, ap_ids: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """每个客户端在候选 AP 上的均值 SINR（漫游打分用）。"""
        ix = np.clip(np.floor(x / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(np.floor(y / self.res).astype(int), 0, self.ny - 1)
        return self.mean_sinr[ap_ids, iy, ix]

    def quantize(self, rssi: np.ndarray) -> np.ndarray:
        q = self.cfg.rssi_quantize_db
        return np.clip(np.round(rssi / q) * q, self.cfg.rssi_floor, 0.0)

    # ------------------------------------------------------------- 干扰 / SINR
    def sinr_map(self, active_mask: np.ndarray | None = None) -> np.ndarray:
        """每个网格点对所有 AP 的下行 SINR（同频 AP 全是干扰源）。

        active_mask: (n_ap,) bool，None 表示全部 AP 工作。
        返回 (n_ap, ny, nx)。
        """
        if active_mask is None:
            active_mask = np.ones(self.n_ap, dtype=bool)
        sig_w = 10.0 ** (self.mean_rssi / 10.0)  # mW
        noise_w = 10.0 ** (self.cfg.noise_dbm / 10.0)
        out = np.full_like(self.mean_rssi, self.cfg.rssi_floor)
        for ch in np.unique(self.channels):
            same = (self.channels == ch) & active_mask
            if not same.any():
                continue
            interf = sig_w[same].sum(axis=0)  # (ny,nx) 同频总功率
            for ap_id in np.where(same)[0]:
                s = sig_w[ap_id]
                sinr = s / (interf - s + noise_w)
                out[ap_id] = 10.0 * np.log10(np.maximum(sinr, 1e-12))
        return out

    def instant_sinr(self, inst_dbm: np.ndarray, serving: np.ndarray,
                     active_mask: np.ndarray) -> np.ndarray:
        """inst_dbm: (n_ap, n) 瞬时 RSSI；serving: (n,)。返回 (n,) SINR dB。"""
        mw = 10.0 ** (inst_dbm / 10.0) * active_mask[:, None].astype(float)
        noise_w = 10.0 ** (self.cfg.noise_dbm / 10.0)
        n = inst_dbm.shape[1]
        # 每个信道的同频总功率 (n_ch, n)
        uniq_ch = np.unique(self.channels)
        totals = np.zeros((len(uniq_ch), n))
        ch_index = np.zeros(self.n_ap, dtype=np.int64)
        for k, ch in enumerate(uniq_ch):
            same = self.channels == ch
            ch_index[same] = k
            totals[k] = mw[same].sum(axis=0)
        total_at_serving = totals[ch_index[serving], np.arange(n)]
        sig = mw[serving, np.arange(n)]
        sinr = sig / (total_at_serving - sig + noise_w)
        return 10.0 * np.log10(np.maximum(sinr, 1e-12))

    # ------------------------------------------------------------- 死角
    # 死角判据：最佳 SINR 不达标，或最佳均值 RSSI 低于弱覆盖门限
    WEAK_RSSI_DB = -82.0

    def dead_zones(self, active_mask: np.ndarray | None = None) -> dict:
        sinr = self.sinr_map(active_mask)
        best_sinr = sinr.max(axis=0)
        best_ap = sinr.argmax(axis=0)
        best_mean = self.mean_rssi.max(axis=0)
        dead = (best_sinr < self.cfg.sinr_min_db) | (best_mean < self.WEAK_RSSI_DB)
        ys, xs = np.where(dead)
        pts = np.stack([(xs + 0.5) * self.res, (ys + 0.5) * self.res], axis=1)
        return {
            "dead_mask": dead,
            "points": pts,
            "fraction": float(dead.mean()),
            "worst_sinr": float(best_sinr.min()),
            "worst_rssi": float(best_mean.min()),
        }
