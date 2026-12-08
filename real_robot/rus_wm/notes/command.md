# Bridge the robot PC's ROS 2 graph to this machine (same ROS_DOMAIN_ID on both)
zenoh-bridge-ros2dds -e tcp/<robot-host>:7447
export ROS_DOMAIN_ID=<id>
