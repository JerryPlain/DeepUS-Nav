# Bring-up commands (full walkthrough: docs/deployment.md)

## WS1, robot PC (ROS_DOMAIN_ID=10)

```bash
# T1, inside the Franka container
docker start franka_ros2 && docker exec -it franka_ros2 /bin/bash
export ROS_DOMAIN_ID=10
ros2 launch franka_bringup franka.launch.py robot_ip:=<franka-ip> \
  controllers_yaml:=/fr3_ws/src/controllers/config/controllers.yaml

# T2, host: the motion controller
export ROS_DOMAIN_ID=10
ros2 control load_controller --set-state active topic_joint_velocity_controller
ros2 control list_controllers          # three controllers active

# T3, host: the FR3 state interface
export ROS_DOMAIN_ID=10
ros2 launch fr3_control fr3_state.launch.py

# T4, host: Zenoh listener on TCP 7447
ROS_DOMAIN_ID=10 zenoh-bridge-ros2dds
```

## WS2, inference PC (ROS_DOMAIN_ID=15)

```bash
ROS_DOMAIN_ID=15 zenoh-bridge-ros2dds -e tcp/<ws1-ip>:7447
export ROS_DOMAIN_ID=15 DEEPUSNAV_ROOT=/path/to/DeepUS-Nav
ros2 launch rus_wm deepusnav_console.launch.py model:=atlas
```
