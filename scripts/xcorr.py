"""Shared helpers: bag split listing, IMU gyro from raw CDR, |omega| cross-correlation with sub-sample peak."""
import glob, os, sqlite3, struct
import numpy as np

def bag_files(bag):
    fs = glob.glob(os.path.join(bag, '*.db3'))
    return sorted(fs, key=lambda p: int(p.rsplit('_', 1)[1].split('.')[0]) if p.rsplit('_', 1)[-1][:-4].isdigit() else 0)

def bag_start(bag):
    return min(sqlite3.connect(f'file:{f}?immutable=1', uri=True).execute('SELECT min(timestamp) FROM messages')
               .fetchone()[0] or 1 << 62 for f in bag_files(bag)) * 1e-9

def messages(f, topic):
    con = sqlite3.connect(f'file:{f}?immutable=1', uri=True)
    r = con.execute('SELECT id FROM topics WHERE name=?', (topic,)).fetchone()
    if r is None:
        return []
    return [d for (d,) in con.execute('SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp', (r[0],))]

def imu_gyro(d):
    """sensor_msgs/Imu CDR -> (header stamp, wx, wy, wz).
    4 B encapsulation | stamp sec,nsec | frame_id (u32 len + bytes) | pad to 8 | orientation 4d | cov 9d | angvel 3d"""
    s, ns = struct.unpack_from('<iI', d, 4)
    n, = struct.unpack_from('<I', d, 12)
    o = 16 + n
    o += (-(o - 4)) % 8
    o += 32 + 72
    return (s + ns * 1e-9, *struct.unpack_from('<3d', d, o))

def _gyro_job(args):
    return [imu_gyro(d) for d in messages(*args)]

def load_gyro(bag, topic, pool):
    a = np.array([r for part in pool.map(_gyro_job, [(f, topic) for f in bag_files(bag)]) for r in part])
    a = a[np.argsort(a[:, 0])]
    return a[:, 0], np.linalg.norm(a[:, 1:4], axis=1)

def xcorr_lag(ta, a, tb, b, fs=1000.0, maxlag=0.5, t0=None, t1=None):
    """Lag L (s) with b(t) ~ a(t - L): sensor b stamps the same motion L later than sensor a.
    Both signals are resampled at fs on [t0, t1], normalised, cross-correlated by FFT; parabolic peak refinement."""
    t0 = max(ta[0], tb[0]) if t0 is None else max(t0, ta[0], tb[0])
    t1 = min(ta[-1], tb[-1]) if t1 is None else min(t1, ta[-1], tb[-1])
    t = np.arange(t0, t1, 1 / fs)
    x = np.interp(t, ta, a); y = np.interp(t, tb, b)
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std()
    n = int(maxlag * fs)
    X, Y = np.fft.rfft(x, 2 * len(t)), np.fft.rfft(y, 2 * len(t))
    c = np.fft.irfft(np.conj(X) * Y)
    c = np.concatenate([c[-n:], c[:n + 1]]) / len(t)
    k = int(np.argmax(c)); kf = float(k)
    if 0 < k < len(c) - 1:
        kf = k + 0.5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1])
    return (kf - n) / fs, c[k]

def report(name, ta, a, tb, b, t0, t1, win, fs=1000.0):
    L, c = xcorr_lag(ta, a, tb, b, fs=fs, t0=t0, t1=t1)
    ws = []
    for s in np.arange(t0, t1 - win / 2, win):
        Lw, cw = xcorr_lag(ta, a, tb, b, fs=fs, t0=s, t1=min(s + win, t1))
        ws.append(f'{Lw*1e3:+.0f}({cw:.2f})')
    print(f'{name}: {L*1e3:+7.1f} ms (peak corr {c:.2f});  per {win:.0f} s window: {" ".join(ws)}', flush=True)
    return L
