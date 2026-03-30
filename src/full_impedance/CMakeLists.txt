cmake_minimum_required(VERSION 3.8)
project(full_impedance)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3)
find_package(Franka REQUIRED)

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

include_directories(include/${PROJECT_NAME}
                    ${iris_teleop_INCLUDE_DIRS} ## TO INCLUDE IRIS_MATHLIB 
)

add_executable(full_imp_test src/full_imp_test.cpp
                include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(full_imp_test rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs iris_teleop)
target_link_libraries(full_imp_test
                      Franka::Franka)

add_executable(gravity_estimator src/gravity_estimator.cpp
                      include/${PROJECT_NAME}/examples_common.cpp)
ament_target_dependencies(gravity_estimator rclcpp Eigen3 tf2_eigen ${TF2_DEPENDS} sensor_msgs)
target_link_libraries(gravity_estimator
                      Franka::Franka) 

install(TARGETS
  full_imp_test
  gravity_estimator
  DESTINATION lib/${PROJECT_NAME})

# LAUNCH FILE
install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}/
 )

# if(BUILD_TESTING)
#   find_package(ament_lint_auto REQUIRED)
#   # the following line skips the linter which checks for copyrights
#   # comment the line when a copyright and license is added to all source files
#   set(ament_cmake_copyright_FOUND TRUE)
#   # the following line skips cpplint (only works in a git repo)
#   # comment the line when this package is in a git repo and when
#   # a copyright and license is added to all source files
#   set(ament_cmake_cpplint_FOUND TRUE)
#   ament_lint_auto_find_test_dependencies()
# endif()

ament_package()
