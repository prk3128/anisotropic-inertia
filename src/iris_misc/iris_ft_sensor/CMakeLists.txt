cmake_minimum_required(VERSION 3.8)
project(iris_ft_sensor)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3)
find_package(Boost REQUIRED COMPONENTS 
  system 
  thread 
  program_options
)

include_directories(include/${PROJECT_NAME})

add_executable(netft_node src/netft_node.cpp
                          include/${PROJECT_NAME}/netft_rdt_driver.cpp
                          )
ament_target_dependencies(netft_node std_msgs geometry_msgs rclcpp Eigen3)
target_link_libraries(netft_node
                      ${Boost_LIBRARIES})
                  
install(TARGETS
netft_node
  DESTINATION lib/${PROJECT_NAME})                      
                
ament_package()
