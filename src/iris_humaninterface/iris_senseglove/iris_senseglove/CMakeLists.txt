cmake_minimum_required(VERSION 3.8)
project(iris_senseglove)

set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)
# add_compile_options(-Wall -Wextra -Werror)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

find_library(SGCORE
    NAMES libsgcore.so
    PATHS ${CMAKE_CURRENT_LIST_DIR}/../SenseGlove_API/NewCore/lib/linux/Ubuntu/x86-64/release/
    REQUIRED)

find_library(SGCONNECT
    NAMES libsgconnect.so
    PATHS ${CMAKE_CURRENT_LIST_DIR}/../SenseGlove_API/NewCore/lib/linux/Ubuntu/x86-64/release/
    REQUIRED)

find_library(SGSERIAL
    NAMES libserial.so
    PATHS ${CMAKE_CURRENT_LIST_DIR}/../SenseGlove_API/NewCore/lib/linux/Ubuntu/x86-64/release/
    REQUIRED
    )

set(GCC_NEWDTAGS_LINK_FLAGS "-Wl,--disable-new-dtags")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${GCC_NEWDTAGS_LINK_FLAGS}")
    
include_directories(
    include
    SYSTEM
    ${CMAKE_CURRENT_LIST_DIR}/../SenseGlove_API/NewCore/include/SenseGlove/Connect
    ${CMAKE_CURRENT_LIST_DIR}/../SenseGlove_API/NewCore/include/SenseGlove/Core
)

# add_executable(senseglove_nova_bringup src/senseglove_nova_bringup.cpp)
# ament_target_dependencies(senseglove_nova_bringup rclcpp std_msgs)
# target_link_libraries(senseglove_nova_bringup
#     ${SGCONNECT}
#     ${SGCORE}
#     ${SGSERIAL} 
# )

# install(TARGETS
# senseglove_nova_bringup
# DESTINATION lib/${PROJECT_NAME})

add_executable(senseglove_nova_node src/senseglove_nova_node.cpp)
ament_target_dependencies(senseglove_nova_node rclcpp std_msgs)
target_link_libraries(senseglove_nova_node
    ${SGCONNECT}
    ${SGCORE}
    ${SGSERIAL} 
)

add_executable(senseglove_rohand_connector src/senseglove_rohand_connector.cpp)
ament_target_dependencies(senseglove_rohand_connector rclcpp std_msgs sensor_msgs)
target_link_libraries(senseglove_rohand_connector
    ${SGCONNECT}
    ${SGCORE}
    ${SGSERIAL} 
)

install(TARGETS
senseglove_nova_node
senseglove_rohand_connector
DESTINATION lib/${PROJECT_NAME})

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}/
 )


ament_package()
