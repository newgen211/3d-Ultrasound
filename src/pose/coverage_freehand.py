#!/usr/bin/env python
"""
coverage_freehand.py -- plot id0 (probe) xy paths for a range of sections
on one map, camera frame mm, plus id3 (phantom marker) as reference.

    python src/pose/coverage_freehand.py 146 160 data/pose_logs/probe_pose_log.jsonl
"""
import sys, json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

a, b, log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
p0, p3 = [], []
for l in open(log):
    r = json.loads(l)
    if r.get("coords") is None: continue
    if r["id"] == 0: p0.append([r["t_ns"], *r["coords"][:3]])
    if r["id"] == 3 and r["aruco_z"] > 1 and r.get("depth_z"):
        s = r["depth_z"] / r["aruco_z"]                      # MARKER_MM bug fix
        p3.append([r["coords"][0]*s, r["coords"][1]*s])
p0 = np.array(p0, float); p3 = np.array(p3, float)

fig, ax = plt.subplots(figsize=(9, 9))
for n in range(a, b + 1):
    d = f"data/clarius_sessions/section_{n}"
    ts = []
    for sc in glob.glob(os.path.join(d, "*.json")):
        h = json.load(open(sc)).get("host_timestamp_ns")
        if h: ts.append(int(h))
    if not ts: print(f"section_{n}: no sidecars"); continue
    m = (p0[:, 0] >= min(ts)) & (p0[:, 0] <= max(ts))
    q = p0[m]
    if len(q) < 5: print(f"section_{n}: {len(ts)} frames, only {len(q)} poses"); continue
    path = np.sum(np.linalg.norm(np.diff(q[:, 1:3], axis=0), axis=1))
    print(f"section_{n}: {len(ts)} frames, {len(q)} poses, {(max(ts)-min(ts))/1e9:.0f}s, "
          f"path {path:.0f} mm, span x {np.ptp(q[:,1]):.0f} y {np.ptp(q[:,2]):.0f}")
    ax.plot(q[:, 1], q[:, 2], lw=1.2, label=f"{n}")
    ax.text(q[0, 1], q[0, 2], str(n), fontsize=7)
if len(p3):
    ax.plot(np.median(p3[:, 0]), np.median(p3[:, 1]), "ks", ms=8, label="id3")
ax.set_aspect("equal"); ax.invert_yaxis(); ax.grid(alpha=.3)
ax.set_xlabel("cam x (mm)"); ax.set_ylabel("cam y (mm)")
ax.legend(fontsize=6, ncol=3)
out = f"data/freehand/coverage_{a}_{b}.png"
os.makedirs("data/freehand", exist_ok=True); plt.savefig(out, dpi=130, bbox_inches="tight")
print("->", out)
