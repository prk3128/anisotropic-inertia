cmake_minimum_required(VERSION 3.8)
project(iris_remoterobot_driver)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(iris_teleop REQUIRED)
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

add_executable(gravity_estimator src/gravity_estimator.cpp
                                include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(gravity_estimator rclcpp iris_teleop Eigen3)
target_link_libraries(gravity_estimator
                      Franka::Franka)     

add_executable(remote_panda_driver src/remote_panda_driver.cpp
                                    include/iris_remoterobot_driver/examples_common.cpp)
ament_target_dependencies(remote_panda_driver rclcpp iris_teleop Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(remote_panda_driver
                      Franka::Franka)

add_executable(remote_panda_uvi_driver src/remote_panda_uvi_driver.cpp
                                    include/iris_remoterobot_driver/examples_common.cpp)
ament_target_dependencies(remote_panda_uvi_driver rclcpp iris_teleop Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(remote_panda_uvi_driver
                      Franka::Franka)

install(TARGETS
gravity_estimator
remote_panda_driver
remote_panda_uvi_driver
  DESTINATION lib/${PROJECT_NAME})

# LAUNCH FILE
install(
  DIRECTORY launch robots config
  DESTINATION share/${PROJECT_NAME}/
 )

ament_package()
