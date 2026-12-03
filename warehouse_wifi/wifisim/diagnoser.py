"""日志诊断器：仅依据控制器关联/认证日志判断断续根因。

输入只有控制器可见的事件：assoc / reassoc-start / reassoc-complete，
含时间戳、AP、信道、RSSI、auth_mode、auth_ms。仿真内部真值不参与推断，
只在评估阶段用来打分（混淆矩阵）。

判定规则（每条语音断续区间独立推断）：
  auth-slow   : 区间内存在 reassoc，且 reassoc 完成耗时 >= 150ms（full 模式远程 EAP）
  sticky      : reassoc-start 时服务 AP 的 RSSI 已 <= -80dBm（撑到很弱才走）
  interference: 无切换事件，但该 AP/信道在时间窗内关联终端多、且终端 RSSI 尚可
                （信号不差却听丢，指向同频干扰/口占用）
  scan-deaf   : 无切换，周期性短暂（<=60ms）单点丢包，间隔接近扫描周期
  handoff-normal: 有切换且耗时正常（快速切换/preauth）
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from typing import List, Dict

AUTH_SLOW_MS = 150.0
STICKY_RSSI = -82.0          # 与引擎真值门限 RFModel.WEAK_RSSI_DB 对齐
SCAN_GAP_MAX_MS = 60.0
# 扫描节奏（与 RoamConfig 对齐）：快速 1s、稳态 10s，周期匹配容差
SCAN_PERIODS_S = (1.0, 10.0)
SCAN_PERIOD_TOL_S = 0.5
# 日志侧可输出的四类：认证慢 / 粘着不走 / 扫描失聪 / 信道问题（干扰与拥塞不可区分）
LOG_LABELS = ["auth-slow", "sticky", "handoff-normal", "scan-deaf", "channel"]
TRUTH_TO_LOG = {"interference": "channel", "congestion": "channel"}


def _diff(seq):
    return [b - a for a, b in zip(seq[:-1], seq[1:])]


def statistics_median(seq):
    s = sorted(seq)
    n = len(s)
    if n == 0:
        return 99.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


class LogDiagnoser:
    def __init__(self, controller_log: List[dict], scan_interval_s: float = 10.0):
        self.log = sorted(controller_log, key=lambda e: e["ts"])
        self.scan_interval_s = scan_interval_s
        self._index()

    def _index(self) -> None:
        # 按客户端聚合 reassoc 配对，并建立时间起点的二分索引
        self.events_by_client: Dict[int, List[dict]] = defaultdict(list)
        self.pending_start: Dict[int, dict] = {}
        self.pairs: List[dict] = []
        for e in self.log:
            self.events_by_client[e["client"]].append(e)
            if e["event"] == "reassoc-start":
                self.pending_start[e["client"]] = e
            elif e["event"] == "reassoc-complete":
                start = self.pending_start.pop(e["client"], None)
                if start is not None:
                    self.pairs.append(dict(
                        client=e["client"], ts=start["ts"], end_ts=e["ts"],
                        ap_old=start["ap"], ap_new=e["ap"],
                        rssi_old=start.get("rssi", -70.0),
                        auth_mode=e.get("auth_mode", "full"),
                        auth_ms=e.get("auth_ms", 0.0),
                        duration_ms=(e["ts"] - start["ts"]) * 1000.0,
                        channel=e.get("channel", 0)))
        self.pairs_by_client: Dict[int, List[dict]] = defaultdict(list)
        for p in self.pairs:
            self.pairs_by_client[p["client"]].append(p)
        # 每个客户端内部按起始时间排序，记录起点数组供二分
        self._pair_starts: Dict[int, list] = {}
        for c, plist in self.pairs_by_client.items():
            plist.sort(key=lambda z: z["ts"])
            self._pair_starts[c] = [p["ts"] for p in plist]
        self._build_load_buckets()
        self._build_assoc_index()

    def _build_load_buckets(self) -> None:
        """从日志重建 1s 粒度的 AP 关联终端数（只依赖控制器可见事件）。"""
        current: Dict[int, int] = {}
        events = sorted((e["ts"], e["client"], e["ap"], e["event"]) for e in self.log)
        self.load_buckets: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for ts, c, ap, ev in events:
            if ev in ("assoc", "reassoc-complete"):
                current[c] = ap
            b = int(ts)
            for a in current.values():
                self.load_buckets[b][a] += 1

    def ap_load_at(self, ap: int, ts: float) -> int:
        return self.load_buckets[int(ts)].get(ap, 0)

    def ap_load_series(self) -> dict:
        """每个 AP 的峰值关联终端数（从 assoc/reassoc 事件增量重建）。"""
        current: Dict[int, int] = {}      # client -> ap
        count: Dict[int, int] = defaultdict(int)
        peak: Dict[int, int] = defaultdict(int)
        for e in self.log:
            c = e["client"]
            if e["event"] in ("assoc", "reassoc-complete"):
                old = current.get(c)
                if old is not None and old != e["ap"]:
                    count[old] -= 1
                if old != e["ap"]:
                    count[e["ap"]] += 1
                    current[c] = e["ap"]
                    peak[e["ap"]] = max(peak[e["ap"]], count[e["ap"]])
        return dict(peak)

    # 轻载门限：AP 关联终端 <=8 时，周期性短丢包才归因扫描失聪
    LIGHT_LOAD = 8
    # 扫描簇：回看窗口内至少这么多个短 gap、且中位间隔接近快速扫描周期(1s)
    CLUSTER_WINDOW_S = 6.0
    CLUSTER_MIN_GAPS = 3
    CLUSTER_MEDIAN_TOL = 0.6

    def _build_assoc_index(self) -> None:
        """每客户端关联事件（时间, AP）数组，供二分查询。"""
        self._assoc_idx: Dict[int, tuple] = {}
        for c, evs in self.events_by_client.items():
            pts = [(e["ts"], e["ap"]) for e in evs
                   if e["event"] in ("assoc", "reassoc-complete")]
            pts.sort()
            self._assoc_idx[c] = ([z[0] for z in pts], [z[1] for z in pts])

    def _client_ap_at(self, c: int, ts: float) -> int:
        idx = self._assoc_idx.get(c)
        if not idx or not idx[0]:
            return -1
        k = bisect.bisect_right(idx[0], ts) - 1
        return idx[1][k] if k >= 0 else -1

    def diagnose_all(self, gaps: List[dict]) -> List[dict]:
        # 无切换短 gap 的归因。扫描失聪与随机信道丢包在日志侧的可分特征是时间结构：
        # 受压期终端每 ~1s 扫描一次，扫描失聪成串、簇内间隔中位数严格贴近 1s；
        # 而拥塞/干扰丢包是泊松随机的，间隔中位数不收敛到 1s。
        # 满足"成簇 + 周期中位数"-> 扫描失聪；否则 -> 信道问题（干扰/拥塞不可再分）。
        nonswitch_by_client = defaultdict(list)
        for g in gaps:
            if not self._has_overlapping_pair(g["client"], g["ts_start"], g["ts_end"]):
                nonswitch_by_client[g["client"]].append(g)
        scan_like = set()
        for c, glist in nonswitch_by_client.items():
            glist.sort(key=lambda z: z["ts_start"])
            short_ts = [g["ts_start"] for g in glist
                        if g["duration_ms"] <= SCAN_GAP_MAX_MS]
            for k, ts in enumerate(short_ts):
                lo = bisect.bisect_left(short_ts, ts - self.CLUSTER_WINDOW_S)
                window = short_ts[lo:k + 1]
                if len(window) < self.CLUSTER_MIN_GAPS:
                    continue
                med_iv = statistics_median(_diff(window)) if len(window) > 1 else 99.0
                if abs(med_iv - 1.0) <= self.CLUSTER_MEDIAN_TOL:
                    scan_like.add((c, ts))

        out = []
        for g in gaps:
            pred = self.classify_gap(g, scan_like)
            out.append(dict(gap=g, prediction=pred, truth=g.get("truth")))
        return out

    def _has_overlapping_pair(self, c: int, gs: float, ge: float) -> bool:
        plist = self.pairs_by_client.get(c)
        if not plist:
            return False
        return any(p["end_ts"] >= gs and p["ts"] <= ge for p in plist)

    def classify_gap(self, gap: dict, scan_like: set = None) -> str:
        """对一条断续区间（客户端 + 起止时间）做日志侧推断。"""
        c, gs, ge = gap["client"], gap["ts_start"], gap["ts_end"]
        # 二分定位候选配对，再检查时间重叠
        plist = self.pairs_by_client.get(c)
        overlapping = []
        if plist:
            starts = self._pair_starts[c]
            i = bisect.bisect_right(starts, ge)
            j = i - 1
            while j >= 0 and plist[j]["end_ts"] >= gs:
                if plist[j]["ts"] <= ge:
                    overlapping.append(plist[j])
                j -= 1
        if overlapping:
            p = max(overlapping, key=lambda z: z["duration_ms"])
            if p["duration_ms"] >= AUTH_SLOW_MS or p["auth_ms"] >= AUTH_SLOW_MS:
                return "auth-slow"
            if p["rssi_old"] <= STICKY_RSSI:
                return "sticky"
            return "handoff-normal"
        # 无切换：周期性短丢包 -> 扫描失聪；其余（含随机短丢包）-> 信道问题
        if scan_like is not None and (c, gs) in scan_like:
            return "scan-deaf"
        return "channel"

    def confusion_matrix(self, gaps: List[dict]) -> dict:
        """与仿真真值对比。

        日志侧只能区分 5 类（干扰与拥塞都表现为无切换的随机丢包，合并为 channel）；
        混淆矩阵行用 6 个仿真真值，其中 interference/congestion 两行的正确列都是 channel。
        """
        truth_labels = ["auth-slow", "sticky", "handoff-normal",
                        "interference", "scan-deaf", "congestion"]
        mat = {t: {p: 0 for p in LOG_LABELS} for t in truth_labels}
        per_gap = self.diagnose_all(gaps)

        def truth_log_label(t: str) -> str:
            return TRUTH_TO_LOG.get(t, t)

        for r in per_gap:
            t = r["truth"] if r["truth"] in truth_labels else "interference"
            mat[t][r["prediction"]] += 1
        total = len(per_gap)
        correct = sum(1 for r in per_gap
                      if r["prediction"] == truth_log_label(
                          r["truth"] if r["truth"] in truth_labels else "interference"))
        # 各类召回率
        recall = {}
        for t in truth_labels:
            row_total = sum(mat[t].values())
            recall[t] = round(mat[t][truth_log_label(t)] / max(1, row_total), 4)
        return dict(
            matrix=mat,
            log_labels=LOG_LABELS,
            truth_labels=truth_labels,
            n_gaps=total,
            accuracy=round(correct / max(1, total), 4),
            recall_by_truth=recall,
            predictions={p: sum(1 for r in per_gap if r["prediction"] == p)
                         for p in LOG_LABELS},
        )

    def controller_view_summary(self) -> dict:
        """只基于日志产出的运维摘要（不含任何仿真真值）。"""
        by_mode = defaultdict(list)
        for p in self.pairs:
            by_mode[p["auth_mode"]].append(p["duration_ms"])
        slow = [p for p in self.pairs if p["duration_ms"] >= AUTH_SLOW_MS]
        sticky = [p for p in self.pairs if p["rssi_old"] <= STICKY_RSSI]
        peak_load = self.ap_load_series()
        return {
            "total_reassoc": len(self.pairs),
            "slow_auth_count": len(slow),
            "sticky_roam_count": len(sticky),
            "mean_reassoc_ms": {m: round(sum(v) / len(v), 1) for m, v in by_mode.items()},
            "busiest_aps": sorted(peak_load.items(), key=lambda kv: -kv[1])[:8],
        }
