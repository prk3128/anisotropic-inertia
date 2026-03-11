/*********************************************************************
 * Software License Agreement (BSD License)
 *
 *  Copyright (c) 2008, Willow Garage, Inc.
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the Willow Garage nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *********************************************************************/

/**
 * Simple stand-alone ROS node that takes data from NetFT sensor and
 * Publishes it ROS topic
 */

#include "rclcpp/rclcpp.hpp"
#include "rclcpp/publisher.hpp"
#include "netft_rdt_driver.h"
#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "std_msgs/msg/bool.hpp"
#include <unistd.h>
#include <iostream>
#include <memory>
#include <boost/program_options.hpp>

namespace po = boost::program_options;
using namespace std;

template <class T>
T get_safe_param(std::shared_ptr<rclcpp::Node> n, const std::string name, T def){
  if (n->has_parameter(name)) {
    T p(def);
    n->get_parameter(name, p);
    return (p);
  }
  return (n->declare_parameter<T>(name, def));
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("netft_node");

  double pub_rate_hz = get_safe_param<double>(node, "pub_rate", 1000.0);
  string address = get_safe_param<std::string>(node, "address", "172.16.0.42");

  // ros::Publisher ready_pub;
  auto ready_pub = node->create_publisher<std_msgs::msg::Bool>("netft_ready", 1);
  std_msgs::msg::Bool is_ready;
  // ready_pub = pnh.advertise<std_msgs::Bool>("netft_ready", 1);
  std::shared_ptr<netft_rdt_driver::NetFTRDTDriver> netft;
  try
  {
    netft = std::shared_ptr<netft_rdt_driver::NetFTRDTDriver>(new netft_rdt_driver::NetFTRDTDriver(address));
    is_ready.data = true;
    ready_pub->publish(is_ready);
  }
  catch(std::runtime_error)
  {
    is_ready.data = false;
    ready_pub->publish(is_ready);
  }

  // ros::Publisher pub;
  auto pub = node->create_publisher<geometry_msgs::msg::WrenchStamped>("netft_data", 3);
  rclcpp::Rate loop_rate(pub_rate_hz);
  geometry_msgs::msg::WrenchStamped data;

  while (rclcpp::ok())
  {
    if (netft->waitForNewData())
    {
      netft->getData(data);
      data.header.stamp = rclcpp::Clock{}.now();
      pub->publish(data);
    }

    rclcpp::spin_some(node);
    loop_rate.sleep();
  }

  return 0;
}