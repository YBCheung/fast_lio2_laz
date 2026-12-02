#!/usr/bin/env python3
"""Copy selected topics (raw CDR, no deserialisation) from a split sqlite rosbag2 into a new bag.
The source files are opened with sqlite's immutable=1, so nothing is written next to them.
usage: extract_topics.py SRC_DIR DST_DIR topic [topic ...]"""
import glob
import os
import sqlite3
import sys

import rosbag2_py

src, dst, topics = sys.argv[1], sys.argv[2], sys.argv[3:]
files = sorted(glob.glob(os.path.join(src, "*.db3")), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]) if p.rsplit("_", 1)[-1][:-4].isdigit() else 0)

writer = rosbag2_py.SequentialWriter()
writer.open(rosbag2_py.StorageOptions(uri=dst, storage_id='sqlite3'),
            rosbag2_py.ConverterOptions('cdr', 'cdr'))
created, counts = set(), {t: 0 for t in topics}
for f in files:
    con = sqlite3.connect(f'file:{f}?immutable=1', uri=True)
    rows = con.execute('SELECT id, name, type, serialization_format, offered_qos_profiles FROM topics').fetchall()
    ids = {}
    for tid, name, typ, fmt, qos in rows:
        if name in topics:
            ids[tid] = name
            if name not in created:
                writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=typ, serialization_format=fmt,
                                                             offered_qos_profiles=qos))
                created.add(name)
    if ids:
        q = f'SELECT topic_id, timestamp, data FROM messages WHERE topic_id IN ({",".join(map(str, ids))}) ORDER BY timestamp'
        for tid, ts, data in con.execute(q):
            writer.write(ids[tid], data, ts)
            counts[ids[tid]] += 1
    con.close()
    print(os.path.basename(f), counts, flush=True)
del writer
print('done', counts)
