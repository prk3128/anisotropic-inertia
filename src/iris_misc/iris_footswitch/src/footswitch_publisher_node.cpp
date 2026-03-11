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

std_msgs::msg::Bool footswitch1;
std_msgs::msg::Bool footswitch2;
std_msgs::msg::Bool footswitch3;

void callback_footswitch1_tmp(const std_msgs::msg::Bool::ConstPtr msg)
{
    footswitch1.data = msg->data;
}

void callback_footswitch2_tmp(const std_msgs::msg::Bool::ConstPtr msg)
{
    footswitch2.data = msg->data;
}

void callback_footswitch3_tmp(const std_msgs::msg::Bool::ConstPtr msg)
{
    footswitch3.data = msg->data;
}

int main(int argc, char* argv[]) 
{   
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("footswitch_publisher");

  footswitch1.data = false;
  footswitch2.data = false;
  footswitch3.data = false;

  auto footswitch1_pub = node->create_publisher<std_msgs::msg::Bool>("footswitch1", rclcpp::SensorDataQoS());
  auto footswitch2_pub = node->create_publisher<std_msgs::msg::Bool>("footswitch2", rclcpp::SensorDataQoS());
  auto footswitch3_pub = node->create_publisher<std_msgs::msg::Bool>("footswitch3", rclcpp::SensorDataQoS());

  auto footswitch1_sub = node->create_subscription<std_msgs::msg::Bool>("footswitch1_tmp", rclcpp::SensorDataQoS(), callback_footswitch1_tmp);
  auto footswitch2_sub = node->create_subscription<std_msgs::msg::Bool>("footswitch2_tmp", rclcpp::SensorDataQoS(), callback_footswitch2_tmp);
  auto footswitch3_sub = node->create_subscription<std_msgs::msg::Bool>("footswitch3_tmp", rclcpp::SensorDataQoS(), callback_footswitch3_tmp);

  rclcpp::Rate loop_rate(1000);
  while(rclcpp::ok())
  {
    auto time = rclcpp::Clock{}.now();
    footswitch1_pub->publish(footswitch1);
    footswitch2_pub->publish(footswitch2);
    footswitch3_pub->publish(footswitch3);
    loop_rate.sleep();
    rclcpp::spin_some(node);
  }
  return 0;
}

