#!/usr/bin/env python
"""
manifest_auto.py -- build data/freehand/manifest.csv from the pose log + sidecars.
Types are inferred from path shape; check the notes column and fix by hand.

    python src/pose/manifest_auto.py 146 190 data/pose_logs/freehand_0923_cam.jsonl 7 50
"""
import sys, json, glob, os, csv, numpy as np
a, b, log = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
depth, gain = sys.argv[4], sys.argv[5]

p0 = []
for l in open(log):
    r = json.loads(l)
    if r.get("id") == 0 and r.get("coords") is not None:
        p0.append([r["t_ns"], *r["coords"]])
p0 = np.array(p0, float)

rows = []
for n in range(a, b + 1):
    d = f"data/clarius_sessions/section_{n}"
    ts = [json.load(open(s)).get("host_timestamp_ns") for s in glob.glob(os.path.join(d, "*.json"))]
    ts = [int(t) for t in ts if t]
    if len(ts) < 10:
        rows.append([f"section_{n}", "dud", "trans", "", depth, gain, f"{len(ts)} frames"]); continue
    sec = (max(ts) - min(ts)) / 1e9
    q = p0[(p0[:, 0] >= min(ts)) & (p0[:, 0] <= max(ts))]
    fps = len(ts) / sec
    if len(q) < 10:
        rows.append([f"section_{n}", "unknown", "trans", "", depth, gain, f"no poses, {fps:.0f}fps"]); continue
    xy = q[:, 1:3]; sx, sy = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
    path = np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))
    net = np.linalg.norm(xy[-1] - xy[0])
    rpy = q[:, 4:7].mean(axis=0)
    if net < 25 and path < 120:            t = "rot_or_lock"
    elif sx > 100 and sy > 60 and net > 150: t = "diag"
    elif sx > 100:                          t = "trans"
    elif sy > 45 and sx < 45:               t = "long"
    elif path < 90:                         t = "fan"
    else:                                   t = "check"
    note = f"{fps:.0f}fps {len(q)/sec:.0f}pps x{sx:.0f} y{sy:.0f} net{net:.0f} rpy {rpy[0]:.0f}/{rpy[1]:.0f}/{rpy[2]:.0f}"
    flag = []
    if fps < 10: flag.append("LOWFPS")
    if len(q) / sec < 20: flag.append("POSELOSS")
    rows.append([f"section_{n}", t, "trans", "", depth, gain, " ".join(flag + [note])])

os.makedirs("data/freehand", exist_ok=True)
with open("data/freehand/manifest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["section", "type", "orient", "tilt_deg", "depth_cm", "gain", "notes"])
    w.writerows(rows)
for r in rows: print(",".join(map(str, r)))
