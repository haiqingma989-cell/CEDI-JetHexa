

#include "rf2o_laser_odometry/CLaserOdometry2DNode.hpp"
}  // The board header opens rf2o and leaves it open for its implementation.
#include <array>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rf2o::CLaserOdometry2DNode node;
  auto &odom = node.rf2o_ref;
  odom.lin_speed = odom.lin_speed_y = odom.ang_speed = 0.0;
  int beams;
  double angle_min, angle_step;
  std::array<double, 6> mounting{};
  if (!(std::cin >> beams >> angle_min >> angle_step) || beams < 64 || beams > 8000) return 2;
  for (auto &value : mounting) if (!(std::cin >> value)) return 2;
  rf2o::Pose3d mount = rf2o::Pose3d::Identity();
  mount.linear() = rf2o::matrixRollPitchYaw(mounting[3], mounting[4], mounting[5]);
  mount.translation() = Eigen::Vector3d(mounting[0], mounting[1], mounting[2]);
  odom.setLaserPose(mount);
  geometry_msgs::msg::Pose origin;
  origin.orientation.w = 1.0;
  sensor_msgs::msg::LaserScan input;
  input.header.frame_id = "lidar_frame";
  input.angle_min = angle_min;
  input.angle_increment = angle_step;
  input.angle_max = angle_min + (beams - 1) * angle_step;
  input.ranges.resize(beams);
  double t;
  std::cout << std::setprecision(12);
  while (std::cin >> t) {
    for (auto &range : input.ranges) {
      if (!(std::cin >> range)) return 3;
      if (range <= 0) range = std::numeric_limits<float>::infinity();
    }
    input.header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(t * 1e9)));
    auto scan = node.normalizeScanForRf2o(input);
    odom.current_scan_time = scan.header.stamp;
    if (!odom.is_initialized()) {
      odom.init(scan, origin);
      continue;  // Original node publishes from the second scan.
    }

    const bool updated = odom.odometryCalculation(scan);
    const auto &pose = odom.robot_pose_;
    std::cout << t << ' ' << odom.last_odom_time.seconds() << ' ' << updated
              << ' ' << pose.translation().x() << ' ' << pose.translation().y()
              << ' ' << rf2o::getYaw(pose.rotation()) << ' ' << odom.lin_speed
              << ' ' << odom.lin_speed_y << ' ' << odom.ang_speed << '\n';
  }
  rclcpp::shutdown();
}
