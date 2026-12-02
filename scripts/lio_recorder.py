#!/usr/bin/env python3
"""Record FAST-LIO output during an offline bag replay, in the layout of evo1015_hesai.

During playback (per scan, cheap):
  <out>/Livox/{id}_cloud_{stamp}.pcd   world-frame points of one scan (deskewed to the scan end),
                                       FIELDS x y z intensity timestamp ring (same as the Hesai PCDs;
                                       timestamp = per-point unix time, ring = 0: not available)
                                       id = index of the /livox/lidar message in the bag (0-based),
                                       stamp = scan end time = /Odometry stamp (Hesai convention)
On SIGINT/SIGTERM:
  <out>/Livox_MLS.txt                  id time tx ty tz qx qy qz qw vx vy vz (MLS.txt columns + velocity)
  <out>/Livox_merged/segment_k.laz     time windows of 250 scans (25 s), cut by per-point time: either the windows of a
                                       Hesai MLS.txt (ids first+250k) or, without one, of this run's own poses
  <out>/Livox_map_full.laz             everything in one file
  <out>/segments.txt                   window bounds and counts
LAS layout as Hesai_merged: LAS 1.2, point format 1, scale 0.001, offset (1, 1, 1); gps_time = per-point
unix time, intensity = Livox reflectivity, point_source_id = Livox scan id.

usage: lio_recorder.py OUT_DIR WINDOWS LIDAR_STAMPS
  WINDOWS      Hesai MLS.txt (id time ...) whose 250-scan windows to copy, or '-' for this run's own windows
  LIDAR_STAMPS header stamps of /livox/lidar in bag order (topic_stamps.py output; column 2 is used), so that the
               PCD / LAS scan id = index of the /livox/lidar message in the bag
"""
import os
import signal
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2

PCD_DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('timestamp', '<f8'), ('ring', '<u2')])


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def write_pcd(path, a):
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity timestamp ring\n'
           'SIZE 4 4 4 4 8 2\nTYPE F F F F F U\nCOUNT 1 1 1 1 1 1\n'
           f'WIDTH {len(a)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(a)}\nDATA binary\n')
    with open(path, 'wb') as f:
        f.write(hdr.encode())
        f.write(a.tobytes())


class Recorder(Node):
    def __init__(self, out):
        super().__init__('lio_recorder')
        self.out = out
        os.makedirs(os.path.join(out, 'Livox'), exist_ok=True)
        qos = QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.scans = []          # (stamp, xyz float32 (n,3), intensity f32, t f64)
        self.odom = []
        self.lid_stamps = None   # set from the bag index file
        self.create_subscription(PointCloud2, '/cloud_registered', self.on_world, qos)
        self.create_subscription(Odometry, '/Odometry', self.on_odom, qos)
        self.last_report = time.time()

    def on_world(self, msg):
        n = msg.width * msg.height
        st = stamp(msg)
        if n == 0:
            return
        off = {f.name: f.offset for f in msg.fields}
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)
        col = lambda k: raw[:, off[k]:off[k] + 4].copy().view(np.float32).ravel()
        xyz = np.stack([col('x'), col('y'), col('z')], 1)
        inten, curv = col('intensity'), col('curvature').astype(np.float64)
        # curvature = ms since scan start; the scan end (= stamp) is the last point's time
        t = st - (curv.max() - curv) * 1e-3
        self.scans.append((st, xyz, inten, t))
        if time.time() - self.last_report > 10.0:
            self.last_report = time.time()
            self.get_logger().info(f'scans {len(self.scans)}, points {sum(len(s[1]) for s in self.scans) / 1e6:.1f} M, '
                                   f'odom {len(self.odom)}')

    def on_odom(self, msg):
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
        self.odom.append((stamp(msg), p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z))


def las_write(path, xyz, inten, t, sid, parallel=False):
    import laspy
    hdr = laspy.LasHeader(point_format=1, version='1.2')
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.array([1.0, 1.0, 1.0])
    hdr.generating_software = 'FAST-LIO2 offline (Livox)'
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = (xyz[:, i].astype(np.float64) for i in range(3))
    las.intensity = np.clip(np.rint(inten), 0, 65535).astype(np.uint16)
    las.gps_time = t
    las.point_source_id = sid
    las.write(path, laz_backend=laspy.LazBackend.LazrsParallel if parallel else laspy.LazBackend.Lazrs)


G = {}


def _pcd_job(i):
    st, xyz, inten, t = G['scans'][i]
    a = np.zeros(len(xyz), PCD_DT)
    a['x'], a['y'], a['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    a['intensity'], a['timestamp'] = inten, t
    write_pcd(os.path.join(G['pdir'], f"{G['sids'][i]}_cloud_{st:.6f}.pcd"), a)
    return len(a)


def _seg_job(k):
    m = G['seg'] == k
    if not m.any():
        return k, 0, 0, float('nan'), float('nan')
    las_write(os.path.join(G['mdir'], f'segment_{k}.laz'), G['xyz'][m], G['inten'][m], G['t'][m], G['sid'][m])
    return k, int(m.sum()), len(np.unique(G['sid'][m])), float(G['t'][m].min()), float(G['t'][m].max())


def save(rec, out, mls_path, lid_stamps_path):
    import multiprocessing as mp
    nproc = max(1, min(12, os.cpu_count() or 1))
    class _L:
        @staticmethod
        def info(m):
            print(m, flush=True)
    log = _L()
    # scan id = index of the /livox/lidar message whose scan ends at the odometry stamp
    lid = np.loadtxt(lid_stamps_path, ndmin=2)
    lid = lid[:, 1] if lid.shape[1] > 1 else lid[:, 0]
    od = np.array(rec.odom, dtype=np.float64).reshape(-1, 11)
    od = od[np.argsort(od[:, 0], kind='stable')]

    def scan_id(st):
        # a scan ends (= its stamp) within microseconds of the next scan's header stamp, either side
        return int(np.searchsorted(lid, st - 0.05, side='right') - 1)

    ids = np.array([scan_id(r[0]) for r in od], dtype=np.int64)
    np.savetxt(os.path.join(out, 'Livox_MLS.txt'), np.column_stack([ids, od]),
               fmt=['%d', '%.6f'] + ['%.20f'] * 7 + ['%.6f'] * 3)   # id time x y z qx qy qz qw vx vy vz
    log.info(f'trajectory: {len(od)} poses')

    # per-scan PCDs (process pool)
    pdir = os.path.join(out, 'Livox')
    sids = [scan_id(sc[0]) for sc in rec.scans]
    G.update(scans=rec.scans, sids=sids, pdir=pdir)
    with mp.get_context('fork').Pool(nproc) as pool:
        pool.map(_pcd_job, range(len(rec.scans)), chunksize=32)
    log.info(f'{len(sids)} scan PCDs written')

    counts = np.array([len(s[1]) for s in rec.scans])
    xyz = np.concatenate([s[1] for s in rec.scans])
    inten = np.concatenate([s[2] for s in rec.scans])
    t = np.concatenate([s[3] for s in rec.scans])
    sid = np.repeat(np.array(sids) % 65536, counts).astype(np.uint16)

    # Hesai windows: segment k = Hesai scans 5+250k .. 254+250k, i.e. point time in (end(4+250k), end(254+250k)]
    if mls_path in ('-', '', 'none'):
        hid, ht = ids, od[:, 0]                  # own windows: scans first+250k (scan-end times)
    else:
        mls = np.loadtxt(mls_path)
        hid, ht = mls[:, 0].astype(int), mls[:, 1]
    first = hid.min()
    bounds = [ht[hid == first][0]]
    k = 1
    while True:
        nxt = first + 250 * k
        if nxt >= hid.max():
            bounds.append(ht[hid == hid.max()][0])
            break
        bounds.append(ht[hid == nxt][0])
        k += 1
    bounds = np.array(bounds)
    seg = np.searchsorted(bounds, t, side='left') - 1          # (b_k, b_k+1] -> k
    before, after = (seg < 0).sum(), (seg >= len(bounds) - 1).sum()
    seg = np.clip(seg, 0, len(bounds) - 2)
    mdir = os.path.join(out, 'Livox_merged')
    os.makedirs(mdir, exist_ok=True)
    lines = ['# segment  t_start(excl)  t_end(incl)  [window = 250 scans]  '
             'livox_points  livox_scans  first_point_t  last_point_t',
             f'# {before} points before the first window went into segment_0, {after} after the last into the last segment']
    G.update(seg=seg, xyz=xyz, inten=inten, t=t, sid=sid, mdir=mdir)
    with mp.get_context('fork').Pool(nproc) as pool:
        res = pool.map(_seg_job, range(len(bounds) - 1))
    for k, n, ns, t0, t1 in sorted(res):
        lines.append(f'segment_{k} {bounds[k]:.6f} {bounds[k + 1]:.6f} {n} {ns} {t0:.6f} {t1:.6f}')
        log.info(lines[-1])
    open(os.path.join(out, 'segments.txt'), 'w').write('\n'.join(lines) + '\n')
    las_write(os.path.join(out, 'Livox_map_full.laz'), xyz, inten, t, sid, parallel=True)
    log.info(f'full map: {len(xyz)} points')


def main():
    out, mls_path, lid_stamps = sys.argv[1], sys.argv[2], sys.argv[3]
    rclpy.init()
    rec = Recorder(out)
    stop = {'flag': False}
    signal.signal(signal.SIGINT, lambda s, f: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda s, f: stop.update(flag=True))
    while rclpy.ok() and not stop['flag']:
        rclpy.spin_once(rec, timeout_sec=0.2)
    rec.get_logger().info('saving ...')
    rec.destroy_node()
    rclpy.shutdown()          # no DDS threads left when the worker pools fork
    save(rec, out, mls_path, lid_stamps)
    print('saved', flush=True)

if __name__ == '__main__':
    main()
