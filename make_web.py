"""生成自包含的 web/index.html: 嵌入两场回放数据 + 实验结果."""
from __future__ import annotations

import json
import os

import numpy as np

import whsim

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
WEB = os.path.join(HERE, "web")

REC_EVERY = 10  # 与 whsim.Sim.run 中 rec_every 一致


def run_replay(name, **kw):
    kw.update(record=True, n_terminals=100, duration=120.0)
    cfg = whsim.Cfg(**kw)
    out = whsim.Sim(cfg).run()
    summary, gaps_by_term = whsim.analyze(out)
    frames = out["frames"]
    nf = len(frames)
    N = cfg.n_terminals
    xs = np.zeros(nf * N, dtype=int)
    ys = np.zeros(nf * N, dtype=int)
    aps = np.zeros(nf * N, dtype=int)
    sts = np.zeros(nf * N, dtype=int)
    for f, (fx, fy, ap, st) in enumerate(frames):
        xs[f * N:(f + 1) * N] = (fx * 10).astype(int)
        ys[f * N:(f + 1) * N] = (fy * 10).astype(int)
        aps[f * N:(f + 1) * N] = ap
        sts[f * N:(f + 1) * N] = st
    # 每帧每终端 1s 滚动丢包率
    lost = out["lost"]
    cs = np.cumsum(lost.astype(np.int32), axis=1)
    win = 50
    roll = np.zeros((N, nf), dtype=int)
    for f in range(nf):
        i = f * REC_EVERY
        i0 = max(0, i - win)
        cnt = cs[:, i] - (cs[:, i0] if i0 > 0 else 0)
        roll[:, f] = (100 * cnt / (i - i0 + 1)).astype(int)
    fleet = roll.mean(axis=0).astype(int)
    gaps = []
    for tid, gs in enumerate(gaps_by_term):
        for g0, gd in gs:
            if gd >= 0.06:
                gaps.append([tid, round(g0, 2), round(gd * 1000)])
    return {
        "name": name,
        "seed": kw.get("seed", 1),
        "frames": {"dt": REC_EVERY * cfg.tick, "n": N, "nf": nf,
                   "x": xs.tolist(), "y": ys.tolist(), "ap": aps.tolist(),
                   "st": sts.tolist()},
        "quality": roll.tolist(),
        "fleet": fleet.tolist(),
        "events": out["roams"],
        "gaps": gaps,
        "summary": summary,
    }


def main():
    wh, rf = whsim.get_env()
    # 死角栅格(2m 分辨率)
    dead = []
    rack_mask = np.zeros((rf.ny, rf.nx), dtype=bool)
    for r in wh.racks:
        rack_mask[int(r.y):int(r.y + r.h) + 1, int(r.x):int(r.x + r.w) + 1] = True
    walkable = ~rack_mask
    dead_mask = walkable & ((rf.best_rssi < -75.0) | (rf.serving_snr < 6.0))
    for j in range(0, rf.ny, 2):
        row = []
        for i in range(0, rf.nx, 2):
            blk = dead_mask[j:j + 2, i:i + 2]
            row.append(1 if blk.mean() > 0.5 else 0)
        dead.append(row)

    print("replay A: 现状(完整认证, RTT=120ms)")
    ra = run_replay("现状: 完整 802.1X 认证 (总部 RTT 120ms)",
                    seed=3, auth_mode="full", server_rtt_ms=120.0)
    print("replay B: 优化后(802.11r + 门限调优)")
    rb = run_replay("优化后: 802.11r 快速切换 + 门限 -68dBm",
                    seed=3, auth_mode="ft", server_rtt_ms=120.0,
                    roam_threshold=-68.0, scan_interval=2.0)

    experiments = {}
    for name in ("q1_baseline", "q2_auth", "q3_tuning", "q4_classify"):
        with open(os.path.join(RESULTS, name + ".json")) as f:
            experiments[name] = json.load(f)

    data = {
        "meta": {"W": wh.width, "H": wh.height,
                 "racks": [[r.x, r.y, r.w, r.h] for r in wh.racks],
                 "aps": [[a.id, a.x, a.y, a.ch] for a in wh.aps],
                 "dead": dead},
        "replays": [ra, rb],
        "experiments": experiments,
    }
    with open(os.path.join(WEB, "template.html")) as f:
        tpl = f.read()
    payload = json.dumps(data, separators=(",", ":"))
    html = tpl.replace("/*__DATA__*/", "const DATA = %s;" % payload, 1)
    out_path = os.path.join(WEB, "index.html")
    with open(out_path, "w") as f:
        f.write(html)
    print("wrote %s (%.1f MB)" % (out_path, len(html) / 1e6))


if __name__ == "__main__":
    main()
