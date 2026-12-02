#!/bin/bash
# FAST-LIO2 offline on a bag's /livox/lidar + /livox/imu -> per-scan PCDs, LAZ segments, full-map LAZ, trajectory.
# usage: run_fastlio.sh BAG_DIR OUT_DIR [options]
#   --flip true|false   publish.flip_xy (true on the Jetson "123", MID-360 mounted backwards)   default false
#   --rate R            playback rate (FAST-LIO keeps up at 1.0 on this PC)                       default 1.0
#   --windows MLS.txt   cut the LAZ segments at the 250-scan windows of a Hesai MLS.txt            default own windows
#   --rviz              show FAST-LIO in rviz2 (needs an X display)
#   --duration S        play only the first S seconds (smoke test)
set -e
R=$(cd "$(dirname "$0")/.." && pwd); S=$R/scripts
IMG=${IMG:-livox-ego-ros2:latest}
BAG=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
FLIP=false RATE=1.0 WINDOWS= RVIZ=false DUR=
while [ $# -gt 0 ]; do case $1 in
  --flip) FLIP=$2; shift 2;; --rate) RATE=$2; shift 2;; --windows) WINDOWS=$(realpath "$2"); shift 2;;
  --rviz) RVIZ=true; shift;; --duration) DUR=$2; shift 2;; *) echo "unknown option $1"; exit 1;; esac; done
mkdir -p $OUT/logs
LB=$OUT/bag_livox                 # Livox-only copy of the bag (ros2 bag play cannot open a read-only WAL bag)
if [ ! -f $LB/metadata.yaml ]; then
  rm -rf $LB
  docker run --rm --network=none -u $(id -u):$(id -g) -e HOME=/tmp -v $BAG:/src:ro -v $OUT:/o -v $S:/scripts:ro $IMG \
    bash -c 'source /opt/ros/humble/setup.bash && python3 /scripts/extract_topics.py /src /o/bag_livox /livox/lidar /livox/imu'
fi
python3 $S/topic_stamps.py $LB $OUT /livox/lidar=livox_lidar_stamps >/dev/null
WIN=; [ -n "$WINDOWS" ] && WIN="-v $WINDOWS:/windows.txt:ro"
X=; [ $RVIZ = true ] && X="-e DISPLAY=$DISPLAY -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:rw"
docker run --rm --name fastlio_offline --network=host -u $(id -u):$(id -g) -e HOME=/tmp \
  -e FLIP=$FLIP -e RATE=$RATE -e RVIZ=$RVIZ -e PLAYTIMEOUT=$DUR -e WINDOWS=${WINDOWS:+/windows.txt} \
  -e PYTHONPATH=/pylib -e MKL_THREADING_LAYER=SEQUENTIAL $X \
  -v $R/ws:/ws:ro -v $R/pylib:/pylib:ro -v $S:/scripts:ro -v $OUT:/out -v $LB:/bag:ro $WIN \
  $IMG bash /scripts/run_inside.sh
tail -25 $OUT/logs/recorder.log
