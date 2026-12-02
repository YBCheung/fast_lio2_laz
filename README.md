# FAST-LIO2 offline: Livox MID-360 bag -> LAZ map + trajectory, and sensor clock offsets

Two tools for a recorded ROS 2 (sqlite) flight bag:

1. **LAZ map.** Runs FAST-LIO2 on `/livox/lidar` + `/livox/imu` and writes:
   - per-scan PCDs;
   - LAZ files cut into 25 s segments, plus one LAZ with the whole map;
   - the trajectory as a text file.
2. **Clock offsets.** Measures the offsets between the sensor clocks from the motion itself:
   - IMU against IMU, from the gyro;
   - LiDAR against IMU, by ICP between consecutive raw scans. No IMU is involved and no extrinsic is needed.

It also lists header and record time for every message, so you can see recording delays.

Tested on `evo_data/evo1015` (= `ev01009_1`, Jetson "123", 2026-12-02).

```
README.md
fastlio_curvature.patch     the only change to FAST_LIO_ROS2 (already applied in src/)
src/FAST_LIO_ROS2           FAST-LIO2 (repo submodule, + patch), config/mid360.yaml unchanged
src/livox_ros_driver2       for the CustomMsg type
scripts/
  setup.sh                  one-time: build src/ -> ws/, pip laspy + lazrs -> pylib/   (docker)
  run_fastlio.sh            bag -> PCD / LAZ / trajectory                               (docker)
    extract_topics.py         copies /livox/lidar + /livox/imu into a small bag (raw CDR)
    run_inside.sh             in the container: FAST-LIO + recorder (+ rviz2), plays the bag
    lio_recorder.py           records /cloud_registered + /Odometry, writes the outputs
    fastlio_world.rviz
  topic_stamps.py           header stamp + record time of every message of given topics  (host)
  imu_offsets.py            IMU vs IMU clock offset (|gyro| cross-correlation)            (host)
  lidar_icp_offset.py       LiDAR vs IMU clock offset (ICP rotation rate vs |gyro|)      (host)
  xcorr.py                  shared: bag reading, gyro CDR parser, cross-correlation
```

## Requirements

- **Docker image** `livox-ego-ros2:latest` (ROS 2 Humble). Override it with `IMG=...`.
- **Host Python 3** with numpy and scipy. On this PC that is `~/anaconda3/bin/python`; set
  `MKL_THREADING_LAYER=SEQUENTIAL` with it. Plain `python3` with numpy is enough for `topic_stamps.py`, which
  `run_fastlio.sh` calls.
- **The bag is only read.** Every reader opens it with sqlite `immutable=1`, so a read-only or WAL-mode bag works
  and nothing is written next to it.

## 1. LAZ map from /livox/lidar + /livox/imu

```bash
cd ~/yibo/fastlio_livox_laz
bash scripts/setup.sh                                   # once (already done on this PC: ws/ and pylib/ exist)
bash scripts/run_fastlio.sh BAG_DIR OUT_DIR --flip true # whole bag at 1x (takes the bag length + ~1 min)
```

`BAG_DIR` is the folder with the `*.db3` files. Example, evo1015 with the same segment windows as the Hesai files:

```bash
bash scripts/run_fastlio.sh ~/Documents/evo_data/evo1015 ~/Documents/evo_data/evo1015_fastlio_v2 \
     --flip true --windows ~/Documents/evo_data/evo1015_hesai/MLS.txt
bash scripts/run_fastlio.sh ~/Documents/evo_data/evo1015 ~/fl_test --flip true --duration 40   # quick test, ~1 min
```

If something looks wrong, check `OUT_DIR/logs/recorder.log` (and `fastlio.log`, `play.log`).

Options:

| Option | Meaning |
|---|---|
| `--flip true` | FAST-LIO `publish.flip_xy`: the outputs are rotated 180 deg about z. Use it on the Jetson "123", where the MID-360 faces backwards; use `false` on the Pi "146". The estimate itself is unchanged. |
| `--rate R` | Playback rate. Default 1.0; this PC keeps up at 1x. |
| `--windows MLS.txt` | Cut the LAZ segments at the windows of a Hesai `MLS.txt`, scans first + 250k. Example: `--windows ~/Documents/evo_data/evo1015_hesai/MLS.txt` gives the same 16 windows as its `Hesai_merged/`. Without it, every 250 scans of this run (25 s). |
| `--rviz` | Show FAST-LIO in rviz2. The display lags because it uses software rendering; the data is not affected. |
| `--duration S` | Only the first S seconds of the bag (smoke test). |

How it works:

1. `extract_topics.py` copies the two Livox topics into `OUT_DIR/bag_livox/`, because `ros2 bag play` cannot open
   a read-only WAL bag. Delete that folder to re-extract.
2. FAST-LIO runs with the repo's `config/mid360.yaml`: its LiDAR-IMU extrinsic, no other extrinsics.
3. Network: ROS domain 81, localhost only.
4. The recorder subscribes to `/cloud_registered` (dense, world frame, deskewed to the scan end) and `/Odometry`.
   When the bag ends it writes the files below, with a worker pool over all cores.

**The patch.** FAST-LIO keeps each point's time (ms since the scan start) in `curvature`, but its publishers drop
it. `fastlio_curvature.patch` copies it in two lines, so every point in the outputs keeps its own time.

Outputs in `OUT_DIR`:

| File | Content |
|---|---|
| `Livox/{id}_cloud_{stamp}.pcd` | One scan, world frame. Binary, `FIELDS x y z intensity timestamp ring` (same layout as the Hesai PCDs). `timestamp` = per-point unix time; `ring` = 0 (not available). `id` = index of the `/livox/lidar` message in the bag. `stamp` = scan end. |
| `Livox_merged/segment_k.laz` | Points whose own time falls in window k. |
| `Livox_map_full.laz` | All points. |
| `Livox_MLS.txt` | Columns `id time x y z qx qy qz qw vx vy vz`: the pose at the scan end (world <- body, MID-360 IMU frame) and the world-frame velocity. |
| `segments.txt` | Window bounds, point and scan counts. |
| `livox_lidar_stamps.txt` | Header and record time of each `/livox/lidar` message. |
| `logs/` | FAST-LIO, recorder and play logs. |

LAZ layout: LAS 1.2, point format 1, scale 0.001 m, offset (1, 1, 1).
- `gps_time` = per-point unix time;
- `intensity` = Livox reflectivity;
- `point_source_id` = scan id mod 65536.

Read a LAZ with `laspy` (`pylib/` holds it for the container) or open it in CloudCompare.

FAST-LIO has no loop closure. On evo1015 (377 m, 5.5 min), revisited areas line up within 9 cm (p50) and 24 cm
(max). The first 3 scans have no pose: that is the IMU initialisation.

## 2. Sensor clock offsets (record time vs sensor time, ICP)

There are two different "time gaps":

- **Recording delay** (`topic_stamps.py`): record time minus header stamp, for every message. It shows when data
  reached rosbag2, not when it was measured:

  ```bash
  python3 scripts/topic_stamps.py BAG_DIR OUT_DIR /lidar_points=hesai_lidar_points /livox/lidar=livox_lidar \
      /livox/imu=livox_imu /cv7/imu=cv7_imu /mavros/imu/data=mavros_imu
  ```

- **Clock offset**: how much later one sensor's header stamps the *same motion* than another's. This is what
  matters for fusion. The scripts find it by cross-correlating the angular-rate magnitude |omega|. |omega| is the
  same in every frame, so no extrinsic is needed:

  ```bash
  export MKL_THREADING_LAYER=SEQUENTIAL; PY=~/anaconda3/bin/python; cd scripts
  $PY imu_offsets.py BAG_DIR --ref /livox/imu --topics /cv7/imu /mavros/imu/data --t0 5 --t1 342
  $PY lidar_icp_offset.py BAG_DIR --lidar /livox/lidar  --header start --t1 342   # control: ~0 expected
  $PY lidar_icp_offset.py BAG_DIR --lidar /lidar_points --header start --t1 342   # Hesai
  ```

  - `--t0` / `--t1`: seconds after the bag start. Restrict the window to the flight and cut off the kill / impact:
    the kill in evo1015 is at 342 s.
  - Each result is printed for the whole window and per 60 s window, with the peak correlation in brackets.
  - `+` means the second sensor stamps the motion later than the reference.

### LiDAR-only rotation rate (`lidar_icp_offset.py`)

1. Each raw scan, in the sensor frame: keep 1.5-40 m, then 0.25 m voxels.
2. Point-to-point ICP between consecutive scans: 25 iterations, gating 1.0 m and then 0.5 m. Pairs with fewer than
   50 % inliers are dropped. The rotation angle divided by dt gives |omega|. It is placed midway between the two
   scan centres.
3. Cross-correlate that 10 Hz series with the IMU's |gyro|: 1 kHz resampling, FFT, parabolic peak.

The method resolves about ±10 ms. Run the Livox LiDAR against its own IMU as a control.

**`--header` must say what the header stamp marks.** If it is wrong, the result is off by one scan period (100 ms).
Check it against the per-point times in a raw message:

- Livox (`livox_ros_driver2`, `host_time`): header = scan start. Points run header .. header + 0.1 s.
- Hesai `/lidar_points`: header = scan **start**. Points run header .. header + 0.1 s.

### Results on evo1015 (2026-12-02, these scripts), reference `/livox/imu`

| Sensor | Offset | per 60 s windows |
|---|---|---|
| `/livox/lidar` (ICP) | -8.5 ms | -15 .. +3 |
| `/lidar_points` Hesai (ICP) | -12.4 ms | -23 .. +6 |
| `/cv7/imu` | -8.1 ms | -9 .. -4 |
| `/mavros/imu/data` (PX4) | -8.8 ms | -10 .. -5 |

The sensor clocks agree to about 10 ms. The large gaps come from recording.

Recording delay, from the last point or sample to the record time:

| Sensor | Delay | Note |
|---|---|---|
| Hesai | p50 41 ms, p99 ~690 ms | Bursty: 5 MB clouds |
| Livox | p50 59 ms | Steady |
| Livox IMU | p50 0.3 ms | |
| CV7 | p50 2.7 ms | |
| PX4 | p50 5.8 ms | |

Hesai clock jumps: per 20 s window, the shortest Hesai delay wanders between -30 and +13 ms. A negative delay is
impossible, so the Hesai clock itself jumps by tens of ms (STATUS issue 68: Cyclone DDS multicast on eth0).

Use the **header** stamps, not the record times: both the Hesai and the Livox PCDs do.

**Caution.** In `evo1015_hesai/Hesai/*.pcd` and `MLS.txt`, point times run header - 0.1 s .. header, i.e. 0.1 s
earlier than the raw data. That processing treated the header as the scan end.
# fast_lio2_laz
