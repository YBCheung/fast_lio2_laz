#!/bin/bash
# Runs inside the container (started by run_fastlio.sh): FAST-LIO (+ rviz) and the recorder, then plays the bag's
# /livox/lidar + /livox/imu; on the end of the bag the recorder writes PCDs / LAZ / trajectory.
set +u
OUT=/out; LOG=/out/logs; mkdir -p $LOG
source /opt/ros/humble/setup.bash
source /ws/install/setup.bash
export ROS_DOMAIN_ID=${DOMAIN:-81} ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /tmp
ros2 launch fast_lio mapping.launch.py config_file:=${CONFIG:-mid360.yaml} flip_xy:=${FLIP:-false} rviz:=${RVIZ:-false} \
  rviz_cfg:=/scripts/fastlio_world.rviz > $LOG/fastlio.log 2>&1 &
LAUNCH=$!
python3 -u /scripts/lio_recorder.py $OUT ${WINDOWS:--} /out/livox_lidar_stamps.txt > $LOG/recorder.log 2>&1 &
REC=$!
sleep 6
echo "play start $(date +%T)"
${PLAYTIMEOUT:+timeout -s INT $PLAYTIMEOUT} ros2 bag play /bag --topics /livox/lidar /livox/imu --rate ${RATE:-1.0} \
  > $LOG/play.log 2>&1
echo "play done $(date +%T), saving ..."
sleep 15                                   # let FAST-LIO finish the last scans
kill -INT $REC; wait $REC
echo "recorder done $(date +%T)"
kill -INT $LAUNCH; sleep 5; kill $LAUNCH 2>/dev/null; wait
echo finished
