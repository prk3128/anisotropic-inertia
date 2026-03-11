/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...

 \file		...
 \author	Joong-Ku Lee
 \date		FEB 1, 2024
 *********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <linux/input.h>
#include <iostream>

#include <rclcpp/rclcpp.hpp>
#include <signal.h>
#include <std_msgs/msg/bool.hpp>

void SigintHandler(int sig)
{
    rclcpp::shutdown();
}

int main(int argc, char* argv[]) 
{   
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("footswitch_acquisition");

  auto footswitch1_pub = node->create_publisher<std_msgs::msg::Bool>("footswitch1_tmp", rclcpp::SensorDataQoS());
  auto footswitch2_pub = node->create_publisher<std_msgs::msg::Bool>("footswitch2_tmp", rclcpp::SensorDataQoS());
  auto footswitch3_pub = node->create_publisher<std_msgs::msg::Bool>("footswitch3_tmp", rclcpp::SensorDataQoS());

  std_msgs::msg::Bool footswitch1;
  std_msgs::msg::Bool footswitch2;
  std_msgs::msg::Bool footswitch3;

  int fd = open("/dev/input/by-id/usb-DIY_Devices_16F1455_Generic_HID__Keyboard_and_Mouse-if01-event-kbd", O_RDONLY);
  std::cout<<fd<<std::endl;

  signal(SIGINT, SigintHandler);

  rclcpp::Rate loop_rate(100);
  while (rclcpp::ok())
  {
    struct input_event ev;

    if(read(fd, &ev, sizeof(struct input_event)) < 0)
    {
      if(errno == EINTR)
        continue;
      break;
    }

    if (ev.type != EV_KEY)
      continue;

    switch(ev.code)
    {
    case 59:
      if(ev.value < 0.5)
      {
        footswitch1.data = false;
      }
      else 
      {
        footswitch1.data = true;
      }
      break;
    case 60:
      if(ev.value < 0.5)
      {
        footswitch2.data = false;
      }
      else 
      {
        footswitch2.data = true;
      }
      break;
    case 61:
      if(ev.value < 0.5)
      {
        footswitch3.data = false;
      }
      else 
      {
        footswitch3.data = true;
      }
      break;
    }
    footswitch1_pub->publish(footswitch1); 
    footswitch2_pub->publish(footswitch2); 
    footswitch3_pub->publish(footswitch3); 

    loop_rate.sleep();
  }
  close(fd);
  return 0;
}




