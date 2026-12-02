#!/usr/bin/env python3
"""Header stamp + rosbag2 receive (record) time of every message of the given topics.
Reads only the first 12 bytes of each CDR message (std_msgs/Header stamp), sqlite opened immutable (works on
read-only / WAL bags, writes nothing next to them). One process per bag split.

usage: topic_stamps.py BAG_DIR OUT_DIR TOPIC[=name] [TOPIC[=name] ...]
  e.g. topic_stamps.py bag/ stamps/ /livox/lidar=livox_lidar /livox/imu=livox_imu /lidar_points=hesai_lidar_points
output: OUT_DIR/<name>.txt, columns: index header_stamp receive_time (unix s; index = message order in the bag)"""
import glob, os, sqlite3, struct, sys, multiprocessing as mp
import numpy as np

def bag_files(bag):
    fs = glob.glob(os.path.join(bag, '*.db3'))
    return sorted(fs, key=lambda p: int(p.rsplit('_', 1)[1].split('.')[0]) if p.rsplit('_', 1)[-1][:-4].isdigit() else 0)

def job(args):
    f, topics = args
    con = sqlite3.connect(f'file:{f}?immutable=1', uri=True)
    ids = {i: n for i, n in con.execute('SELECT id, name FROM topics') if n in topics}
    out = {n: [] for n in topics}
    if ids:
        q = f'SELECT topic_id, timestamp, substr(data, 1, 12) FROM messages WHERE topic_id IN ({",".join(map(str, ids))})'
        for tid, ts, h in con.execute(q):
            s, ns = struct.unpack_from('<iI', h, 4)          # after the 4-byte CDR encapsulation header
            out[ids[tid]].append((s + ns * 1e-9, ts * 1e-9))
    return out

if __name__ == '__main__':
    bag, od = sys.argv[1], sys.argv[2]
    topics = dict((a.split('=', 1) + [a.strip('/').replace('/', '_')])[:2] for a in sys.argv[3:])
    os.makedirs(od, exist_ok=True)
    fs = bag_files(bag)
    with mp.Pool(max(1, min(len(fs), os.cpu_count() or 1))) as p:
        parts = p.map(job, [(f, list(topics)) for f in fs])
    for n, name in topics.items():
        a = np.array([r for part in parts for r in part[n]], dtype=np.float64).reshape(-1, 2)
        a = a[np.argsort(a[:, 1], kind='stable')]                 # bag (record) order
        np.savetxt(f'{od}/{name}.txt', np.column_stack([np.arange(len(a)), a]), fmt=['%d', '%.9f', '%.9f'],
                   header=f'{n}: index header_stamp receive_time  (unix s; index = message order in the bag, '
                          f'receive_time = rosbag2 recording time)')
        d = a[:, 1] - a[:, 0]
        print(f'{name}: {len(a)} msgs' + (f', receive - header p50 {np.median(d)*1e3:.1f} ms, '
              f'p99 {np.percentile(d, 99)*1e3:.1f} ms' if len(a) else ''))
