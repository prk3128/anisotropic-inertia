cmake_minimum_required(VERSION 3.8)
project(iris_footswitch)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(footswitch_data_acquisition_node src/footswitch_data_acquisition_node.cpp)
ament_target_dependencies(footswitch_data_acquisition_node rclcpp std_msgs)
target_link_libraries(footswitch_data_acquisition_node
                      )

add_executable(footswitch_publisher_node src/footswitch_publisher_node.cpp)
ament_target_dependencies(footswitch_publisher_node rclcpp std_msgs)
target_link_libraries(footswitch_publisher_node
                      )

install(TARGETS
footswitch_data_acquisition_node
footswitch_publisher_node
  DESTINATION lib/${PROJECT_NAME})

# LAUNCH FILE
install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}/
 )

ament_package()
