"""全局配置：射频传播模型、漫游状态机、认证时序、语音流参数。

所有时间单位内部统一为秒，功率 dBm，距离 m。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Tuple


# ---------------------------------------------------------------- 射频
@dataclass
class RFConfig:
    tx_power_dbm: float = 20.0          # AP 发射功率 100 mW
    ap_height: float = 8.0              # AP 吊装高度，终端手持 ~1.2m
    client_height: float = 1.2
    ref_dist: float = 1.0               # 1m 参考距离
    ref_rssi: float = -40.0             # 1m 处参考 RSSI（含天线增益）
    path_loss_exp: float = 2.7          # 开阔通道对数距离指数
    rack_atten: float = 6.5             # 每穿透一排货架的附加损耗 dB
    wall_atten: float = 10.0            # 实体墙（办公区/装卸口）损耗 dB
    rssi_floor: float = -95.0           # 噪声基底附近，低于此不参与排序
    noise_dbm: float = -92.0            # 底噪 dBm
    sinr_min_db: float = 12.0           # 语音包正确解调所需最低 SINR
    # 阴影衰落（空间相关，同一次布局生成固定下来）
    shadow_sigma_db: float = 3.5
    shadow_corr_m: float = 12.0
    # 快衰落（时间相关，OU 过程，每客户端独立）
    fast_sigma_db: float = 2.5
    fast_tau_s: float = 0.5             # 相关时间
    rssi_quantize_db: float = 0.5       # 终端上报 RSSI 的量化粒度


# ---------------------------------------------------------------- 漫游 / 扫描
@dataclass
class RoamConfig:
    # 扫描
    scan_interval_s: float = 10.0       # 稳态周期性 off-channel 扫描间隔
    scan_duration_s: float = 0.030      # 每次扫描离开信道时长（30ms 听不到包）
    # 触发
    rssi_scan_trigger: float = -68.0    # 低于此门限改为快速扫描节奏
    fast_scan_interval_s: float = 1.0
    rssi_roam_threshold: float = -72.0  # 服务 AP 低于此才允许切换
    rssi_emergency: float = -85.0       # 低于此不再要求滞后，选最强邻居紧急切
    sticky_emergency: float = -90.0     # 粘终端的紧急门限（更晚才肯走）
    hysteresis_db: float = 6.0          # 候选要比服务 AP 强这么多
    neighbor_dwell_s: float = 0.4       # 候选信号优势需持续的驻留确认时间
    # 粘终端特性（固件保守策略）
    sticky: bool = False
    sticky_threshold: float = -80.0     # 粘终端：服务 AP 跌到更差才肯走
    sticky_hysteresis_db: float = 10.0
    # 乒乓判定（诊断用）：回到上一个 AP 且间隔很短
    pingpong_window_s: float = 8.0
    # 拥塞：airtime = 0.045*关联终端数（每终端语音占 ~4.5% 口时间）
    airtime_loss_threshold: float = 0.45   # 口占用超 45% 开始随机丢包（≈10 终端）
    airtime_loss_slope: float = 1.8        # 每超 0.1 占用率的丢包概率系数


# ---------------------------------------------------------------- 认证 / 切换时序
@dataclass
class AuthConfig:
    mode: str = "full"                  # full | preauth | fast
    # full：断链后与总部 RADIUS 完整 EAP-PEAP
    eap_rtt_factor: float = 2.0         # RTT = factor * 单向延迟
    eap_round_trips: int = 3
    full_fixed_s: float = 0.030         # open-auth/assoc/4-way 固定部分
    # preauth：提前与新 AP 完成 EAP，PMK 已缓存
    preauth_fixed_s: float = 0.035      # reassoc + 4-way（本地）
    # fast：802.11r FT，密钥在控制器本地
    fast_fixed_s: float = 0.020
    radius_oneway_ms: float = 40.0      # 总部认证服务器单向延迟（可扫）

    def handoff_outage_s(self) -> float:
        """切换执行阶段的断流时长（不含扫描，扫描单独计时）。"""
        if self.mode == "full":
            rtt = self.eap_rtt_factor * self.radius_oneway_ms / 1000.0
            return self.full_fixed_s + self.eap_round_trips * rtt
        if self.mode == "preauth":
            return self.preauth_fixed_s
        if self.mode == "fast":
            return self.fast_fixed_s
        raise ValueError(f"unknown auth mode: {self.mode}")


# ---------------------------------------------------------------- 语音
@dataclass
class VoiceConfig:
    packet_interval_s: float = 0.020    # 20ms 一个语音包
    # R 因子（E-model 简化版），用于把丢包率映射成 MOS
    r0: float = 93.2
    equipment_impairment: float = 6.0
    codec_packetization_loss_factor: float = 19.0


# ---------------------------------------------------------------- 仿真运行
@dataclass
class SimConfig:
    duration_s: float = 300.0
    dt: float = 0.01                    # 10ms tick
    seed: int = 42
    n_clients: int = 120
    peak_aisle_clients: int = 12        # 高峰单通道人数（用于路径生成校核）
    walk_speed_mps: float = 1.4
    rf: RFConfig = field(default_factory=RFConfig)
    roam: RoamConfig = field(default_factory=RoamConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def r_factor(loss_fraction: float, cfg: VoiceConfig) -> float:
    """简化 E-model：R = R0 - Ie - Id，Id 里只保留丢包有效率项。"""
    p = max(0.0, min(1.0, loss_fraction))
    ie_eff = cfg.equipment_impairment + cfg.codec_packetization_loss_factor * p / (1.0 - p + 0.001)
    return max(0.0, cfg.r0 - ie_eff)


def mos_from_r(r: float) -> float:
    r = max(0.0, min(100.0, r))
    return 1.0 + 0.035 * r + r * (r - 60.0) * (100.0 - r) * 7e-6
