cmake_minimum_required(VERSION 3.8)
project(iris_panda)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3)
find_package(tf2_eigen REQUIRED)
find_package(Boost REQUIRED COMPONENTS 
  system 
  thread 
  program_options
)

########## tf2 stuff ##########
find_package(tf2 REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_eigen_kdl REQUIRED)
find_package(tf2_kdl REQUIRED)
find_package(kdl_parser REQUIRED)
set (TF2_DEPENDS
    tf2
    tf2_msgs
    tf2_ros
    tf2_geometry_msgs
    tf2_eigen
    tf2_eigen_kdl
    tf2_kdl
    kdl_parser
)

find_package(Franka REQUIRED)

include_directories(include/${PROJECT_NAME})

add_executable(panda_rate_control src/panda_rate_control.cpp
                include/iris_panda/examples_common.cpp)
ament_target_dependencies(panda_rate_control rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_rate_control
                      Franka::Franka)

add_executable(panda_teleop src/panda_teleop.cpp
                include/iris_panda/examples_common.cpp)
ament_target_dependencies(panda_teleop rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_teleop
                      Franka::Franka)

add_executable(panda_force_control src/panda_force_control.cpp
                      include/iris_panda/examples_common.cpp)
ament_target_dependencies(panda_force_control rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_force_control
                      Franka::Franka)

add_executable(panda_tracking_control src/panda_tracking_control.cpp
                      include/iris_panda/examples_common.cpp)
ament_target_dependencies(panda_tracking_control rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_tracking_control
                      Franka::Franka)                      

add_executable(panda_tracking_joint_control src/panda_tracking_joint_control.cpp
                      include/iris_panda/examples_common.cpp)
ament_target_dependencies(panda_tracking_joint_control rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_tracking_joint_control
                      Franka::Franka)  

add_executable(panda_ruvi_tracking_joint_control src/panda_ruvi_tracking_joint_control.cpp
                      include/iris_panda/examples_common.cpp)
ament_target_dependencies(panda_ruvi_tracking_joint_control rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_ruvi_tracking_joint_control
                      Franka::Franka)    

add_executable(panda_ruvi_setpoint_joint_control src/panda_ruvi_setpoint_joint_control.cpp
include/iris_panda/examples_common.cpp)
ament_target_dependencies(panda_ruvi_setpoint_joint_control rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_ruvi_setpoint_joint_control
                      Franka::Franka)  

add_executable(gravity_estimator src/gravity_estimator.cpp
                      include/iris_panda/examples_common.cpp)
ament_target_dependencies(gravity_estimator rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(gravity_estimator
                      Franka::Franka)            

install(TARGETS
panda_rate_control
panda_teleop
panda_force_control
panda_tracking_control
panda_tracking_joint_control
panda_ruvi_tracking_joint_control
panda_ruvi_setpoint_joint_control
gravity_estimator
  DESTINATION lib/${PROJECT_NAME})

# LAUNCH FILE
install(
  DIRECTORY launch robots config
  DESTINATION share/${PROJECT_NAME}/
 )

ament_package()
