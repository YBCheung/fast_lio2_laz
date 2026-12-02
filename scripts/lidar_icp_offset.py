#!/usr/bin/env python3
"""LiDAR clock offset vs an IMU, without any IMU in the LiDAR estimate:
  1. every raw scan: crop 1.5-40 m, 0.25 m voxels
  2. point-to-point ICP between consecutive scans -> rotation angle -> |omega| = angle / dt, placed at the time
     between the two scan centres
  3. cross-correlate with the IMU's |gyro| (|omega| is frame-independent: no LiDAR-IMU extrinsic needed)
+ = the LiDAR stamps the same motion later than the IMU. Resolution about +-10 ms (10 Hz scans, ICP noise);
run the Livox LiDAR against its own IMU as a control (should be ~0).

usage: lidar_icp_offset.py BAG_DIR --lidar TOPIC [--header start|end] [--imu /livox/imu] [--t0 S] [--t1 S] [--win 60]
  --lidar   /livox/lidar (livox_ros_driver2/CustomMsg) or any sensor_msgs/PointCloud2 topic (e.g. /lidar_points)
  --header  what the message header stamp marks: 'start' of the scan (Livox, Hesai: check the per-point times)
            or 'end'. Getting this wrong shifts the result by one scan period (100 ms)."""
import argparse, os, struct, multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from xcorr import bag_files, bag_start, messages, load_gyro, report

VOX = 0.25

def crop(p):
    r = np.linalg.norm(p, axis=1)
    p = p[np.isfinite(r) & (r > 1.5) & (r < 40)]
    _, i = np.unique(np.floor(p / VOX).astype(np.int64), axis=0, return_index=True)
    return p[i]

def pc2(d):
    """sensor_msgs/PointCloud2 CDR -> header stamp, xyz (fields x, y, z float32)."""
    s, ns = struct.unpack_from('<iI', d, 4)
    o = 12; n, = struct.unpack_from('<I', d, o); o += 4 + n
    o += (-(o - 4)) % 4
    h, w, nf = struct.unpack_from('<III', d, o); o += 12
    off = {}
    for _ in range(nf):
        o += (-(o - 4)) % 4
        n, = struct.unpack_from('<I', d, o); name = d[o + 4:o + 3 + n].decode(); o += 4 + n
        o += (-(o - 4)) % 4
        fo, = struct.unpack_from('<I', d, o); o += 4 + 1
        o += (-(o - 4)) % 4
        o += 4
        off[name] = fo
    o += 1; o += (-(o - 4)) % 4
    ps, rs = struct.unpack_from('<II', d, o); o += 8
    n, = struct.unpack_from('<I', d, o); o += 4
    raw = np.frombuffer(d, np.uint8, n, o).reshape(-1, ps)
    xyz = np.stack([raw[:, off[k]:off[k] + 4].copy().view('<f4').ravel() for k in 'xyz'], 1).astype(np.float64)
    return s + ns * 1e-9, xyz

def livox(d):
    """livox_ros_driver2/CustomMsg CDR -> header stamp, xyz."""
    s, ns = struct.unpack_from('<iI', d, 4)
    o = 12; n, = struct.unpack_from('<I', d, o); o += 4 + n
    o += (-(o - 4)) % 8
    o += 8 + 4 + 1 + 3          # timebase u64, point_num u32, lidar_id u8, rsvd[3]
    o += (-(o - 4)) % 4
    n, = struct.unpack_from('<I', d, o); o += 4
    dt = np.dtype([('t', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('tag', 'u1'), ('line', 'u1'), ('pad', 'u1')])
    a = np.frombuffer(d, dt, n, o)
    return s + ns * 1e-9, np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)

def scan_job(args):
    f, topic = args
    dec = livox if topic == '/livox/lidar' else pc2
    out = []
    for d in messages(f, topic):
        t, p = dec(d)
        out.append((t, crop(p).astype(np.float32)))
    return out

def icp_angle(args):
    a, b = (x.astype(np.float64) for x in args)
    tree = cKDTree(a); R, T = np.eye(3), np.zeros(3)
    for it in range(25):
        s = b @ R.T + T
        dd, ii = tree.query(s, distance_upper_bound=1.0 if it < 8 else 0.5)
        ok = np.isfinite(dd)
        if ok.sum() < 200:
            return np.nan, 0.0
        ps, pd = s[ok], a[ii[ok]]
        cs, cd = ps.mean(0), pd.mean(0)
        U, _, Vt = np.linalg.svd((ps - cs).T @ (pd - cd))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        Ri = Vt.T @ D @ U.T
        R, T = Ri @ R, Ri @ T + cd - Ri @ cs
    return Rot.from_matrix(R).magnitude(), ok.mean()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('bag'); ap.add_argument('--lidar', required=True)
    ap.add_argument('--header', choices=['start', 'end'], default='start')
    ap.add_argument('--period', type=float, default=0.1, help='scan period, s')
    ap.add_argument('--imu', default='/livox/imu')
    ap.add_argument('--t0', type=float, default=5.0); ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--win', type=float, default=60.0)
    ap.add_argument('--save', help='write t, |omega|, inlier ratio to this .npy')
    a = ap.parse_args()
    T0 = bag_start(a.bag)
    with mp.Pool(os.cpu_count()) as pool:
        tg, wg = load_gyro(a.bag, a.imu, pool)
        scans = [s for part in pool.map(scan_job, [(f, a.lidar) for f in bag_files(a.bag)]) for s in part]
        scans.sort(key=lambda s: s[0])
        res = pool.map(icp_angle, [(scans[i - 1][1], scans[i][1]) for i in range(1, len(scans))], chunksize=20)
    h = np.array([s[0] for s in scans])
    centre = h + (0.5 if a.header == 'start' else -0.5) * a.period          # scan centre time
    tm = 0.5 * (centre[:-1] + centre[1:])                                   # between the two scan centres
    dt = np.diff(centre)
    ang = np.array([r[0] for r in res]); inl = np.array([r[1] for r in res])
    w = ang / dt
    ok = np.isfinite(w) & (inl > 0.5) & (dt > 0.5 * a.period) & (dt < 1.5 * a.period)
    print(f'{a.lidar}: {len(scans)} scans, {ok.sum()} usable scan pairs (ICP inliers > 50 %)')
    if a.save:
        np.save(a.save, np.column_stack([tm, w, inl])[ok])
    report(f'{a.lidar} (ICP, header = scan {a.header}) vs {a.imu}', tg, wg, tm[ok], w[ok],
           T0 + a.t0, min(T0 + a.t1, tm[-1]), a.win)
