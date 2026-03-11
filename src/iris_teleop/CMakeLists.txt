cmake_minimum_required(VERSION 3.8)
project(iris_teleop)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3)
find_package(random_numbers)

include_directories(include/${PROJECT_NAME})

########################################## MESSAGE GENERATION PROTOCOL
set(msg_files
  "msg/TeleopState.msg"
  "msg/EnergyState.msg"
  "msg/TDPAState.msg"
)
rosidl_generate_interfaces(${PROJECT_NAME}
  ${msg_files}
  DEPENDENCIES std_msgs geometry_msgs 
  ADD_LINTER_TESTS
)
ament_export_dependencies(rosidl_default_runtime)

######################################################################

########################################## EXTERNAL HEADER FILE GENERATION
add_library(iris_mathlib include/${PROJECT_NAME}/iris_mathlib.h) 
set_target_properties(iris_mathlib PROPERTIES LINKER_LANGUAGE CXX)
ament_target_dependencies(iris_mathlib rclcpp std_msgs geometry_msgs Eigen3)
install(TARGETS iris_mathlib
  DESTINATION lib/iris_teleop
  PUBLIC_HEADER DESTINATION include/iris_teleop/
  )
add_library(popc include/${PROJECT_NAME}/popc.h) 
set_target_properties(popc PROPERTIES LINKER_LANGUAGE CXX)
ament_target_dependencies(popc rclcpp std_msgs geometry_msgs Eigen3)
install(TARGETS popc
  DESTINATION lib/iris_teleop
  PUBLIC_HEADER DESTINATION include/iris_teleop/
  )

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION include/${PROJECT_NAME}
  FILES_MATCHING PATTERN "*.h"
  PATTERN ".git" EXCLUDE)
######################################################################

########################################## EXECUTABLE GENERATION
add_executable(TeleopControllerLocal src/TeleopControllerLocal.cpp)
ament_target_dependencies(TeleopControllerLocal rclcpp std_msgs geometry_msgs Eigen3)
rosidl_target_interfaces(TeleopControllerLocal ${PROJECT_NAME} "rosidl_typesupport_cpp") ## REQUIRED TO INCLUDE MESSAGE FILE IN THE SAME PACKAGE. 
target_link_libraries(TeleopControllerLocal)    

add_executable(TeleopControllerRemote src/TeleopControllerRemote.cpp)
ament_target_dependencies(TeleopControllerRemote rclcpp std_msgs geometry_msgs Eigen3)
rosidl_target_interfaces(TeleopControllerRemote ${PROJECT_NAME} "rosidl_typesupport_cpp") ## REQUIRED TO INCLUDE MESSAGE FILE IN THE SAME PACKAGE. 
target_link_libraries(TeleopControllerRemote)    

add_executable(TimeDelayGenerator src/TimeDelayGenerator.cpp)
ament_target_dependencies(TimeDelayGenerator rclcpp std_msgs geometry_msgs Eigen3)
rosidl_target_interfaces(TimeDelayGenerator ${PROJECT_NAME} "rosidl_typesupport_cpp") ## REQUIRED TO INCLUDE MESSAGE FILE IN THE SAME PACKAGE. 
target_link_libraries(TimeDelayGenerator)    

add_executable(TimeDelayGenerator_v2 src/TimeDelayGenerator_v2.cpp)
ament_target_dependencies(TimeDelayGenerator_v2 rclcpp std_msgs geometry_msgs Eigen3)
rosidl_target_interfaces(TimeDelayGenerator_v2 ${PROJECT_NAME} "rosidl_typesupport_cpp") ## REQUIRED TO INCLUDE MESSAGE FILE IN THE SAME PACKAGE. 
target_link_libraries(TimeDelayGenerator_v2)    

install(TARGETS
  TeleopControllerLocal
  TeleopControllerRemote
  TimeDelayGenerator
  TimeDelayGenerator_v2
  DESTINATION lib/${PROJECT_NAME})
######################################################################

########################################## LAUNCH, CONFIG GENERATION
# LAUNCH FILE
install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}/
 )

# PYTHON SCRIPTS
install(
  PROGRAMS 
    scripts/energy_visualizer.py
    scripts/energy_only_visualizer.py
  DESTINATION lib/${PROJECT_NAME}
)
######################################################################

ament_package()
