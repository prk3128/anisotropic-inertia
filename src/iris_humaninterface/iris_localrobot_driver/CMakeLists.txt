cmake_minimum_required(VERSION 3.8)
project(iris_localrobot_driver)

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

# ######### Moveit #########
# find_package(moveit REQUIRED)
# find_package(moveit_ros REQUIRED)
# find_package(moveit_core REQUIRED)
# find_package(moveit_common REQUIRED)
# find_package(moveit_msgs REQUIRED)
# find_package(moveit_ros_planning REQUIRED)
# find_package(moveit_ros_planning_interface REQUIRED)
# set(MOVEIT_DEPENDS
#     moveit
#     moveit_ros
#     moveit_core
#     moveit_common
#     moveit_ros_planning
#     moveit_ros_planning_interface
# )

find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3)

find_package(Franka REQUIRED)

include_directories(include/${PROJECT_NAME}
                    ${iris_teleop_INCLUDE_DIRS} ## TO INCLUDE IRIS_MATHLIB 
)

add_executable(local_panda_driver src/local_panda_driver.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(local_panda_driver rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(local_panda_driver
                      Franka::Franka)

add_executable(kaeri_local_panda_driver src/kaeri_local_panda_driver.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(kaeri_local_panda_driver rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(kaeri_local_panda_driver
                      Franka::Franka)

add_executable(local_admittance_driver src/local_admittance_driver.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(local_admittance_driver rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(local_admittance_driver
                      Franka::Franka)

add_executable(local_panda_vw src/local_panda_vw.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(local_panda_vw rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(local_panda_vw
                      Franka::Franka)

add_executable(gravity_estimator src/gravity_estimator.cpp
                                include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(gravity_estimator rclcpp iris_teleop Eigen3)
target_link_libraries(gravity_estimator
                      Franka::Franka)                 
                      
add_executable(friction_estimator_cartesian src/friction_estimator_cartesian.cpp
                                include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(friction_estimator_cartesian rclcpp iris_teleop Eigen3)
target_link_libraries(friction_estimator_cartesian
            Franka::Franka)   
            
add_executable(friction_estimator_joint src/friction_estimator_joint.cpp
                                include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(friction_estimator_joint rclcpp iris_teleop Eigen3)
target_link_libraries(friction_estimator_joint
            Franka::Franka)      

add_executable(simulator_local_panda_driver src/simulator_local_panda_driver.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(simulator_local_panda_driver rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(simulator_local_panda_driver
                      Franka::Franka)
            
add_executable(panda_virtualwall_1dof src/panda_virtualwall_1dof.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(panda_virtualwall_1dof rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(panda_virtualwall_1dof
                      Franka::Franka)

add_executable(friction_compensation_experiment_260225 src/friction_compensation_experiment_260225.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(friction_compensation_experiment_260225 rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(friction_compensation_experiment_260225
                      Franka::Franka)

add_executable(excavator_teleop src/excavator_teleop.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(excavator_teleop rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(excavator_teleop
                      Franka::Franka)

add_executable(local_panda_excavator_driver src/local_panda_excavator_driver.cpp
                            include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(local_panda_excavator_driver rclcpp iris_teleop Eigen3 ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(local_panda_excavator_driver
                      Franka::Franka)


                      

install(TARGETS
local_panda_driver
local_admittance_driver
kaeri_local_panda_driver
local_panda_vw
gravity_estimator
friction_estimator_cartesian
friction_estimator_joint
simulator_local_panda_driver
panda_virtualwall_1dof
excavator_teleop
friction_compensation_experiment_260225
local_panda_excavator_driver
  DESTINATION lib/${PROJECT_NAME})

# LAUNCH FILE
install(
  DIRECTORY config launch robots
  DESTINATION share/${PROJECT_NAME}/
 )

ament_package()
