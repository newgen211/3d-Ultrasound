#!/usr/bin/env python
"""
capture_cloud_cam.py -- RealSense point cloud in the COLOR camera frame (mm),
the same frame track_probe.py poses are in. Median of N depth frames,
depth-range crop, voxel downsample, ASCII PLY with color.

    python src/segment/capture_cloud_cam.py --out data/freehand/phantom_cloud_cam.ply
"""
import argparse, numpy as np, pyrealsense2 as rs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cloud_cam.ply")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--voxel", type=float, default=2.0, help="mm")
    ap.add_argument("--zmin", type=float, default=150, help="mm")
    ap.add_argument("--zmax", type=float, default=1200, help="mm")
    a = ap.parse_args()

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    for _ in range(15): pipe.wait_for_frames()           # settle exposure

    depths, color = [], None
    for _ in range(a.frames):
        fs = align.process(pipe.wait_for_frames())
        d, c = fs.get_depth_frame(), fs.get_color_frame()
        if not d or not c: continue
        depths.append(np.asanyarray(d.get_data()).astype(np.float32))
        color = np.asanyarray(c.get_data()); intr = c.profile.as_video_stream_profile().intrinsics
    pipe.stop()

    D = np.stack(depths); D[D == 0] = np.nan
    z = np.nanmedian(D, axis=0) * scale * 1000.0        # mm
    v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    ok = np.isfinite(z) & (z > a.zmin) & (z < a.zmax)
    x = (u[ok] - intr.ppx) / intr.fx * z[ok]
    y = (v[ok] - intr.ppy) / intr.fy * z[ok]
    P = np.stack([x, y, z[ok]], 1); C = color[ok][:, ::-1]   # bgr -> rgb

    key = np.floor(P / a.voxel).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    P, C = P[idx], C[idx]

    with open(a.out, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(P))
        f.write("property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(P, C):
            f.write("%.1f %.1f %.1f %d %d %d\n" % (p[0], p[1], p[2], c[0], c[1], c[2]))
    print(f"{len(P)} points -> {a.out}  (color-camera frame, mm, {a.frames} frames median)")

if __name__ == "__main__":
    main()
