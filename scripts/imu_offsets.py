#!/usr/bin/env python3
"""Clock offsets between IMUs from the motion itself: cross-correlate the gyro magnitude |omega| (frame-independent,
so no extrinsics needed). + = the other IMU stamps the same motion later than the reference.

usage: imu_offsets.py BAG_DIR [--ref /livox/imu] [--topics /cv7/imu /mavros/imu/data] [--t0 S] [--t1 S] [--win 60]
  --t0/--t1  analysis window in seconds after the bag start (use the flight; exclude the pad and the crash/kill)"""
import argparse, os, multiprocessing as mp
from xcorr import bag_start, load_gyro, report

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('bag'); ap.add_argument('--ref', default='/livox/imu')
    ap.add_argument('--topics', nargs='+', default=['/cv7/imu', '/mavros/imu/data'])
    ap.add_argument('--t0', type=float, default=5.0); ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--win', type=float, default=60.0)
    a = ap.parse_args()
    T0 = bag_start(a.bag)
    with mp.Pool(os.cpu_count()) as pool:
        G = {t: load_gyro(a.bag, t, pool) for t in [a.ref] + a.topics}
    for t in a.topics:
        report(f'{t} vs {a.ref}', *G[a.ref], *G[t], T0 + a.t0, min(T0 + a.t1, G[t][0][-1]), a.win)
