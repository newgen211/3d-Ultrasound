#!/usr/bin/env python
"""
export_freehand.py -- package freehand sweeps for the RL dataset.

Per section: frames.npy (N,H,W uint8, H=samples/depth, W=lines/lateral),
             video.mp4, poses.csv, section.json
Global:      manifest.csv, handeye.json, phantom_frame.json, phantom cloud,
             summary.csv, README.md

    python src/pose/export_freehand.py 146 190 \
        data/pose_logs/freehand_0923_cam.jsonl data/freehand/export_0923
"""
import sys, json, glob, os, csv, shutil, numpy as np, cv2
from pathlib import Path
from scipy.spatial.transform import Rotation as R, Slerp

TOL_NS, MOVE_MM, JUMP_DEG = 100_000_000, 5.0, 45.0
HE, MAN, CLOUD = "calib/handeye.json", "data/freehand/manifest.csv", "data/freehand/phantom_cloud_cam.ply"

def load_log(path):
    m, p3 = [], []
    for l in open(path):
        r = json.loads(l); c = r.get("coords")
        if c is None: continue
        if r["id"] == 0: m.append([r["t_ns"], *c])
        elif r["id"] == 3 and r.get("depth_z") and r["aruco_z"] > 1:
            s = r["depth_z"] / r["aruco_z"]                    # MARKER_MM=25 applied to a 50 mm marker
            p3.append([c[0]*s, c[1]*s, c[2], *c[3:]])
    return np.array(m, float), np.array(p3, float)

def T_from(t, rot):
    M = np.eye(4); M[:3, :3] = rot.as_matrix(); M[:3, 3] = t; return M

def mean_rot(rots):
    q = rots.as_quat(); q[q @ q[0] < 0] *= -1
    qm = q.mean(0); qm /= np.linalg.norm(qm)
    rm = R.from_quat(qm)
    dev = np.degrees((rm.inv() * rots).magnitude())
    return rm, float(np.mean(dev < 10))

def interp_pose(m, t, conv):
    i = np.searchsorted(m[:, 0], t)
    if 0 < i < len(m) and (m[i, 0] - m[i-1, 0]) <= 2 * TOL_NS:
        a, b = m[i-1], m[i]; w = (t - a[0]) / (b[0] - a[0])
        pos = a[1:4] * (1 - w) + b[1:4] * w
        rot = Slerp([0, 1], R.from_euler(conv, [a[4:7], b[4:7]], degrees=True))([w])[0]
        return pos, rot
    j = min(max(i - (i > 0 and (i == len(m) or abs(m[i-1, 0]-t) < abs(m[i, 0]-t))), 0), len(m)-1)
    if abs(m[j, 0] - t) <= TOL_NS:
        return m[j, 1:4], R.from_euler(conv, m[j, 4:7], degrees=True)
    return None

def load_bin(bp, meta):
    f = meta["frame"]
    return np.frombuffer(open(bp, "rb").read(), np.uint8).reshape(f["lines"], f["samples"]).T

def block(T):
    t = T[:3, 3]; rot = R.from_matrix(T[:3, :3]); q = rot.as_quat(); e = rot.as_euler("xyz", degrees=True)
    return [*t, *q, *e]

def main():
    a, b, log, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    he = json.load(open(HE)); conv = he["convention"]
    T_X = np.eye(4); T_X[:3, :3] = np.array(he["R_flange_to_image"], float); T_X[:3, 3] = np.array(he["t_flange_to_image_mm"], float)
    m, p3 = load_log(log)
    print(f"{len(m)} id0 poses, {len(p3)} id3 poses, handeye rms {he.get('rms_mm','?')} mm, conv {conv}")

    r3, agree = mean_rot(R.from_euler(conv, p3[:, 3:6], degrees=True))
    T_cam_ph = T_from(np.median(p3[:, :3], 0), r3); T_ph_cam = np.linalg.inv(T_cam_ph)
    json.dump({"T_cam_phantom": T_cam_ph.tolist(), "note": "id3 marker frame, median position, mean PnP rotation",
               "rotation_agreement_frac_within_10deg": agree, "n_samples": len(p3)}, open(out/"phantom_frame.json", "w"), indent=2)
    print(f"phantom frame: id3 at {np.round(T_cam_ph[:3,3],1)} mm, rotation agreement {agree:.2f}")

    man = {r["section"]: r for r in csv.DictReader(open(MAN))} if os.path.exists(MAN) else {}
    for f in (HE, MAN, CLOUD):
        if os.path.exists(f): shutil.copy(f, out / Path(f).name)

    hdr = ["idx", "file", "host_t_ns", "t_s", "pose_ok", "in_sweep"]
    for fr in ("cam_marker", "cam_image", "phantom_image"):
        hdr += [f"{fr}_{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw", "rx", "ry", "rz")]
    summ = []
    for n in range(a, b + 1):
        sec = Path(f"data/clarius_sessions/section_{n}")
        js = sorted(sec.glob("raw_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        js = [j for j in js if j.with_suffix(".bin").exists()]
        if len(js) < 10:
            print(f"section_{n}: {len(js)} frames, skipped"); continue
        od = out / f"section_{n}"; od.mkdir(exist_ok=True)
        metas = [json.load(open(j)) for j in js]
        ts = np.array([int(x["host_timestamp_ns"]) for x in metas])
        imgs = np.stack([load_bin(j.with_suffix(".bin"), x) for j, x in zip(js, metas)])
        np.save(od / "frames.npy", imgs)
        H, W = imgs.shape[1:]; dur = (ts[-1] - ts[0]) / 1e9; fps = len(js) / max(dur, 1e-6)
        vw = cv2.VideoWriter(str(od / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1), (W, H), False)
        for im in imgs: vw.write(im)
        vw.release()

        rows, Tci, ok = [], [], []
        for k, (j, x) in enumerate(zip(js, metas)):
            p = interp_pose(m, ts[k], conv)
            if p is None:
                rows.append([k, j.stem, int(ts[k]), (ts[k]-ts[0])/1e9, 0, 0] + [np.nan]*30); Tci.append(None); ok.append(False); continue
            T_cm = T_from(*p); T_ci = T_cm @ T_X; T_pi = T_ph_cam @ T_ci
            rows.append([k, j.stem, int(ts[k]), (ts[k]-ts[0])/1e9, 1, 0] + block(T_cm) + block(T_ci) + block(T_pi))
            Tci.append(T_ci); ok.append(True)
        ok = np.array(ok); idx = np.where(ok)[0]
        jumps, roll = 0, np.nan
        if len(idx) >= 2:
            P = np.array([Tci[i][:3, 3] for i in idx])
            d0 = np.linalg.norm(P - P[0], axis=1); d1 = np.linalg.norm(P - P[-1], axis=1)
            ins = (d0 > MOVE_MM) & (d1 > MOVE_MM)
            for i, f in zip(idx, ins): rows[i][5] = int(f)
            rots = R.from_matrix(np.array([Tci[i][:3, :3] for i in idx]))
            jumps = int(np.sum(np.degrees((rots[:-1].inv() * rots[1:]).magnitude()) > JUMP_DEG))
            roll = float(np.median(R.from_matrix(np.array([Tci[i][:3, :3] for i in idx])).as_euler("xyz", degrees=True)[:, 0]))
        with open(od / "poses.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
        mrow = man.get(f"section_{n}", {})
        info = {"section": f"section_{n}", "n_frames": len(js), "n_posed": int(ok.sum()), "n_in_sweep": int(sum(r[5] for r in rows)),
                "duration_s": round(dur, 2), "fps": round(fps, 1), "H_samples": H, "W_lines": W,
                "axial_mm_per_px": metas[0]["frame"]["axial_um_per_sample"]/1000, "lateral_mm_per_px": metas[0]["frame"]["lateral_um_per_line"]/1000,
                "rot_jumps_gt45deg": jumps, "median_roll_deg": roll, **{k: mrow.get(k, "") for k in ("type", "orient", "tilt_deg", "depth_cm", "gain", "status", "notes")}}
        json.dump(info, open(od / "section.json", "w"), indent=2); summ.append(info)
        print(f"section_{n}: {len(js)} frames {fps:.0f}fps, posed {ok.sum()}, in_sweep {info['n_in_sweep']}, jumps {jumps}, roll {roll:.0f}  [{mrow.get('type','?')}/{mrow.get('status','?')}]")

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    (out / "README.md").write_text(f"""# Freehand ultrasound sweeps, phantom, {len(summ)} sections

Probe: Clarius PAL HD3, B-mode. See manifest.csv / section.json for depth, gain, sweep type, status.
Camera: Intel RealSense D435i, 640x480, ArUco id0 (25 mm) on the probe, id3 (50 mm) on the phantom cradle.

## Per section
- frames.npy: (N, H, W) uint8 raw B-mode, no scan conversion. H = depth (axial), W = lateral.
  Pixel size in section.json (axial_mm_per_px, lateral_mm_per_px). Image x=0 is the center column.
- video.mp4: same frames, lossy, for viewing.
- poses.csv: one row per frame. pose_ok=0 means no camera pose within 100 ms (row is NaN).
  in_sweep=1 marks frames between the first and last 5 mm of probe motion (drops the still holds at each end).
  Three frames, all in mm and degrees, quaternion (x,y,z,w) and Euler xyz extrinsic:
  - cam_marker: id0 marker pose in the camera frame (RealSense color: x right, y down, z forward).
  - cam_image: ultrasound image-plane pose in the camera frame = cam_marker * handeye.
    Image point (u,v) maps to 3D as p = [ (u - W/2)*lateral_mm, 0, v*axial_mm ] in the image frame,
    then p_cam = R*p + t from the cam_image row.
  - phantom_image: same, expressed in the id3 phantom marker frame (phantom_frame.json).
- section.json: counts, fps, rot_jumps_gt45deg (frame-to-frame rotation jumps, PnP flips), median_roll_deg.

## Global
- handeye.json: marker-to-image transform (R_flange_to_image, t_flange_to_image_mm), RMS {he.get('rms_mm','?')} mm.
- phantom_frame.json: T_cam_phantom (id3). Rotation is a PnP mean; check rotation_agreement_frac_within_10deg.
- phantom_cloud_cam.ply: RealSense point cloud of the phantom and desk, camera frame, mm.
- manifest.csv: per-sweep intent and quality flags. status: ok / flag / redo / dud / aborted.
- summary.csv: section.json rows in one table.

Pose interpolation: linear position + slerp rotation between the two nearest camera samples (30 Hz).
Poses are unsmoothed. Probe pressure deforms the gel; light constant pressure was used.
""")
    print("->", out)

if __name__ == "__main__":
    main()
