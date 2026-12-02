#!/bin/bash
# One-time setup, all inside the docker image (default livox-ego-ros2:latest, ROS 2 Humble):
#   1. build livox_ros_driver2 + the patched FAST_LIO_ROS2 from ../src into ../ws
#   2. pip-install laspy + lazrs (LAZ writer) into ../pylib (no numpy: the ROS numpy must stay)
set -e
IMG=${IMG:-livox-ego-ros2:latest}
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p $R/ws $R/pylib
docker run --rm --network=host -u $(id -u):$(id -g) -e HOME=/tmp -v $R/src:/src:ro -v $R/ws:/ws $IMG bash -c '
  source /opt/ros/humble/setup.bash && cd /ws &&
  colcon build --base-paths /src/livox_ros_driver2 /src/FAST_LIO_ROS2 --build-base /ws/build --install-base /ws/install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DROS_EDITION=ROS2 -DHUMBLE_ROS=humble --parallel-workers 2 2>&1 | tail -5'
docker run --rm --network=host -u $(id -u):$(id -g) -e HOME=/tmp -v $R/pylib:/pylib $IMG bash -c '
  pip3 install --no-cache-dir --no-deps --target /pylib "laspy==2.7.0" "lazrs==0.8.2" 2>&1 | tail -2'
ls $R/ws/install $R/pylib
