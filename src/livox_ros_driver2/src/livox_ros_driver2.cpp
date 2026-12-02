//
// The MIT License (MIT)
//
// Copyright (c) 2022 Livox. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//

#include <iostream>
#include <chrono>
#include <vector>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <thread>

#include "include/livox_ros_driver2.h"
#include "include/ros_headers.h"
#include "driver_node.h"
#include "lddc.h"
#include "lds_lidar.h"
#include "comm/pub_handler.h"
#include "livox_lidar_api.h"

using namespace livox_ros;

#ifdef BUILDING_ROS1
int main(int argc, char **argv) {
  /** Ros related */
  if (ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Debug)) {
    ros::console::notifyLoggerLevelsChanged();
  }

  ros::init(argc, argv, "livox_lidar_publisher");

  // ros::NodeHandle livox_node;
  livox_ros::DriverNode livox_node;

  DRIVER_INFO(livox_node, "Livox Ros Driver2 Version: %s", LIVOX_ROS_DRIVER2_VERSION_STRING);

  /** Init default system parameter */
  int xfer_format = kPointCloud2Msg;
  int multi_topic = 0;
  int data_src = kSourceRawLidar;
  double publish_freq  = 10.0; /* Hz */
  int output_type      = kOutputToRos;
  std::string frame_id = "world";
  bool lidar_bag = true;
  bool imu_bag   = false;

  livox_node.GetNode().getParam("xfer_format", xfer_format);
  livox_node.GetNode().getParam("multi_topic", multi_topic);
  livox_node.GetNode().getParam("data_src", data_src);
  livox_node.GetNode().getParam("publish_freq", publish_freq);
  livox_node.GetNode().getParam("output_data_type", output_type);
  livox_node.GetNode().getParam("frame_id", frame_id);
  livox_node.GetNode().getParam("enable_lidar_bag", lidar_bag);
  livox_node.GetNode().getParam("enable_imu_bag", imu_bag);

  printf("data source:%u.\n", data_src);

  if (publish_freq > 100.0) {
    publish_freq = 100.0;
  } else if (publish_freq < 0.5) {
    publish_freq = 0.5;
  } else {
    publish_freq = publish_freq;
  }

  livox_node.future_ = livox_node.exit_signal_.get_future();

  /** Lidar data distribute control and lidar data source set */
  livox_node.lddc_ptr_ = std::make_unique<Lddc>(xfer_format, multi_topic, data_src, output_type,
                        publish_freq, frame_id, lidar_bag, imu_bag);
  livox_node.lddc_ptr_->SetRosNode(&livox_node);

  if (data_src == kSourceRawLidar) {
    DRIVER_INFO(livox_node, "Data Source is raw lidar.");

    std::string user_config_path;
    livox_node.getParam("user_config_path", user_config_path);
    DRIVER_INFO(livox_node, "Config file : %s", user_config_path.c_str());

    LdsLidar *read_lidar = LdsLidar::GetInstance(publish_freq);
    livox_node.lddc_ptr_->RegisterLds(static_cast<Lds *>(read_lidar));

    if ((read_lidar->InitLdsLidar(user_config_path))) {
      DRIVER_INFO(livox_node, "Init lds lidar successfully!");
    } else {
      DRIVER_ERROR(livox_node, "Init lds lidar failed!");
    }
  } else {
    DRIVER_ERROR(livox_node, "Invalid data src (%d), please check the launch file", data_src);
  }

  livox_node.pointclouddata_poll_thread_ = std::make_shared<std::thread>(&DriverNode::PointCloudDataPollThread, &livox_node);
  livox_node.imudata_poll_thread_ = std::make_shared<std::thread>(&DriverNode::ImuDataPollThread, &livox_node);
  while (ros::ok()) { usleep(10000); }

  return 0;
}

#elif defined BUILDING_ROS2
namespace livox_ros
{
DriverNode::DriverNode(const rclcpp::NodeOptions & node_options)
: Node("livox_driver_node", node_options)
{
  DRIVER_INFO(*this, "Livox Ros Driver2 Version: %s", LIVOX_ROS_DRIVER2_VERSION_STRING);

  /** Init default system parameter */
  int xfer_format = kPointCloud2Msg;
  int multi_topic = 0;
  int data_src = kSourceRawLidar;
  double publish_freq = 10.0; /* Hz */
  int output_type = kOutputToRos;
  std::string frame_id;

  this->declare_parameter("xfer_format", xfer_format);
  this->declare_parameter("multi_topic", 0);
  this->declare_parameter("data_src", data_src);
  this->declare_parameter("publish_freq", 10.0);
  this->declare_parameter("output_data_type", output_type);
  this->declare_parameter("frame_id", "frame_default");
  this->declare_parameter("user_config_path", "path_default");
  this->declare_parameter("cmdline_input_bd_code", "000000000000001");
  this->declare_parameter("lvx_file_path", "/home/livox/livox_test.lvx");
  this->declare_parameter("rmc_sync", false);
  this->declare_parameter("host_time", false);
  this->declare_parameter("rmc_offset_ms", 300);

  this->get_parameter("xfer_format", xfer_format);
  this->get_parameter("multi_topic", multi_topic);
  this->get_parameter("data_src", data_src);
  this->get_parameter("publish_freq", publish_freq);
  this->get_parameter("output_data_type", output_type);
  this->get_parameter("frame_id", frame_id);
  this->get_parameter("rmc_sync", rmc_sync_);
  this->get_parameter("host_time", host_time_);
  this->get_parameter("rmc_offset_ms", rmc_offset_ms_);
  PubHandler::SetHostTime(host_time_);
  if (host_time_) {
    DRIVER_INFO(*this, "host_time on: stamping with host receive time whatever the LiDAR clock says");
  }

  if (rmc_sync_) {
    // The SDK turns the RMC date/time into epoch time with std::mktime, i.e. as local
    // time; the container's /etc/localtime would shift the LiDAR clock by the UTC offset.
    // "UTC0" is a POSIX TZ string, not a zone file: the docker run lines mount the host's
    // /etc/localtime through the image's symlink onto /usr/share/zoneinfo/Etc/UTC, so
    // TZ=UTC would load the host's zone (Europe/Helsinki) again.
    setenv("TZ", "UTC0", 1);
    tzset();
    DRIVER_INFO(*this, "RMC sync on: sending GPRMC from the host clock once per second (needs PPS on the LiDAR and a PPS-locked host clock)");
  }

  if (publish_freq > 100.0) {
    publish_freq = 100.0;
  } else if (publish_freq < 0.5) {
    publish_freq = 0.5;
  } else {
    publish_freq = publish_freq;
  }

  future_ = exit_signal_.get_future();

  /** Lidar data distribute control and lidar data source set */
  lddc_ptr_ = std::make_unique<Lddc>(xfer_format, multi_topic, data_src, output_type, publish_freq, frame_id);
  lddc_ptr_->SetRosNode(this);

  if (data_src == kSourceRawLidar) {
    DRIVER_INFO(*this, "Data Source is raw lidar.");

    std::string user_config_path;
    this->get_parameter("user_config_path", user_config_path);
    DRIVER_INFO(*this, "Config file : %s", user_config_path.c_str());

    std::string cmdline_bd_code;
    this->get_parameter("cmdline_input_bd_code", cmdline_bd_code);

    LdsLidar *read_lidar = LdsLidar::GetInstance(publish_freq);
    lddc_ptr_->RegisterLds(static_cast<Lds *>(read_lidar));

    if ((read_lidar->InitLdsLidar(user_config_path))) {
      DRIVER_INFO(*this, "Init lds lidar success!");
    } else {
      DRIVER_ERROR(*this, "Init lds lidar fail!");
    }
  } else {
    DRIVER_ERROR(*this, "Invalid data src (%d), please check the launch file", data_src);
  }

  pointclouddata_poll_thread_ = std::make_shared<std::thread>(&DriverNode::PointCloudDataPollThread, this);
  imudata_poll_thread_ = std::make_shared<std::thread>(&DriverNode::ImuDataPollThread, this);
  rmc_sync_thread_ = std::make_shared<std::thread>(&DriverNode::RmcSyncThread, this);
}

static const char* TimeTypeName(uint8_t time_type) {
  switch (time_type) {
    case kTimestampTypeNoSync: return "no sync (host receive time)";
    case kTimestampTypeGptpOrPtp: return "PTP/gPTP";
    case kTimestampTypeGps: return "GPS (PPS + RMC)";
    default: return "unknown";
  }
}

static void RmcSyncTimeCallback(livox_status status, uint32_t handle,
                                LivoxLidarRmcSyncTimeResponse* response, void* client_data) {
  // Log only changes of the result: this runs once per second per LiDAR.
  static std::atomic<int> last_result{0};
  int result = (status != kLivoxLidarStatusSuccess) ? 1000 + status
               : (response == nullptr ? 2000 : response->ret);
  if (last_result.exchange(result) != result) {
    RCLCPP_INFO(rclcpp::get_logger("livox_rmc_sync"), "RMC sync to %s: status %d, ret %d",
                IpNumToString(handle).c_str(), static_cast<int>(status),
                response == nullptr ? -1 : static_cast<int>(response->ret));
  }
}

// Livox GPS sync: the LiDAR takes PPS on its cable and learns which second a pulse
// marks from an RMC sentence sent over Ethernet after the pulse. The host clock is
// PPS-disciplined (chrony) in gnss mode, so the sentence is built from it, sent
// rmc_offset_ms after each whole second. Also logs every change of the packet time type.
void DriverNode::RmcSyncThread()
{
  using namespace std::chrono;
  const auto rmc_offset = milliseconds(rmc_offset_ms_);
  uint8_t last_time_type = 0xFF;
  while (true) {
    auto now = system_clock::now();
    auto next = time_point_cast<seconds>(now) + rmc_offset;
    if (next <= now) {
      next += seconds(1);
    }
    if (future_.wait_until(next) != std::future_status::timeout) {
      return;
    }

    uint8_t time_type = PubHandler::LastTimeType();
    if (time_type != last_time_type && time_type != 0xFF) {
      DRIVER_INFO(*this, "Livox packet time type: %u = %s%s", time_type, TimeTypeName(time_type),
                  host_time_ ? " (ignored, host_time on: stamps are host receive time)" : "");
      last_time_type = time_type;
    }
    if (!rmc_sync_ || lddc_ptr_ == nullptr || lddc_ptr_->lds_ == nullptr) {
      continue;
    }

    std::time_t sec = system_clock::to_time_t(time_point_cast<seconds>(system_clock::now()));
    std::tm utc {};
    gmtime_r(&sec, &utc);
    char body[96];
    std::snprintf(body, sizeof(body),
                  "GPRMC,%02d%02d%02d.00,A,0000.0000,N,00000.0000,E,0.0,0.0,%02d%02d%02d,,,A",
                  utc.tm_hour, utc.tm_min, utc.tm_sec, utc.tm_mday, utc.tm_mon + 1, utc.tm_year % 100);
    uint8_t checksum = 0;
    for (const char* c = body; *c; ++c) {
      checksum ^= static_cast<uint8_t>(*c);
    }
    char rmc[112];
    int len = std::snprintf(rmc, sizeof(rmc), "$%s*%02X\r\n", body, checksum);

    Lds* lds = lddc_ptr_->lds_;
    for (uint32_t i = 0; i < kMaxSourceLidar; ++i) {
      const LidarDevice& lidar = lds->lidars_[i];
      if (lidar.lidar_type == kLivoxLidarType && lidar.handle != 0) {
        SetLivoxLidarRmcSyncTime(lidar.handle, rmc, static_cast<uint16_t>(len), RmcSyncTimeCallback, nullptr);
      }
    }
  }
}

}  // namespace livox_ros

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(livox_ros::DriverNode)

#endif  // defined BUILDING_ROS2


void DriverNode::PointCloudDataPollThread()
{
  std::future_status status;
  std::this_thread::sleep_for(std::chrono::seconds(3));
  do {
    lddc_ptr_->DistributePointCloudData();
    status = future_.wait_for(std::chrono::microseconds(0));
  } while (status == std::future_status::timeout);
}

void DriverNode::ImuDataPollThread()
{
  std::future_status status;
  std::this_thread::sleep_for(std::chrono::seconds(3));
  do {
    lddc_ptr_->DistributeImuData();
    status = future_.wait_for(std::chrono::microseconds(0));
  } while (status == std::future_status::timeout);
}





















