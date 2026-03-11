/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		TimeDelayGenerator.cpp
 \author	Joong-Ku Lee
 \date		Jan 30, 2024
 *********************************************************************/

#include "rclcpp/rclcpp.hpp"

#include "eigen3/Eigen/Core"
#include "eigen3/Eigen/Geometry"
#include "eigen3/Eigen/Dense"
#include <unsupported/Eigen/MatrixFunctions>

#include "iris_teleop/msg/teleop_state.hpp"
#include "iris_teleop/msg/energy_state.hpp"

#include "popc.h"
#include "iris_mathlib.h"
#include <queue>


using namespace Eigen;
using namespace std;

typedef Matrix<double, 7, 1> Vector7d;  
typedef Matrix<double, 6, 1> Vector6d;
typedef Matrix<double, 6, 6> Matrix6d;

using std::placeholders :: _1;

shared_ptr<queue<iris_teleop::msg::TeleopState::ConstPtr>> master_state_queue_ (new queue<iris_teleop::msg::TeleopState::ConstPtr>);
shared_ptr<queue<iris_teleop::msg::TeleopState::ConstPtr>> slave_state_queue_ (new queue<iris_teleop::msg::TeleopState::ConstPtr>);


class TimeDelayGenerator : public rclcpp::Node
{
private:
  // MEMBER VARIABLES
  rclcpp::Publisher<iris_teleop::msg::TeleopState>::SharedPtr pub_remote_to_local_delayed_, pub_local_to_remote_delayed_;
  rclcpp::Subscription<iris_teleop::msg::TeleopState>::SharedPtr sub_remote_, sub_local_;

  string topic_RemoteToLocal_, topic_LocalToRemote_, topic_LocalToRemote_Delayed_, topic_RemoteToLocal_Delayed_;

  double time_delay{0.0};
  
  iris_teleop::msg::TeleopState last_master_msg_;
  iris_teleop::msg::TeleopState last_slave_msg_;
  bool master_initialized_{false};
  bool slave_initialized_{false};
    

public:

  // CONSTRUCTOR  
  TimeDelayGenerator(std::string node_name) : Node(node_name)
  {
    // ROS PARAMS 
    topic_RemoteToLocal_ = get_safe_param<string>(this, "topic_remotetolocal", "/Teleop_RemoteToLocal");
    topic_LocalToRemote_ = get_safe_param<string>(this, "topic_localtoremote", "/Teleop_LocalToRemote");
    topic_RemoteToLocal_Delayed_ = get_safe_param<string>(this, "topic_remotetolocal_delayed", "/Teleop_RemoteToLocal_Delayed");
    topic_LocalToRemote_Delayed_ = get_safe_param<string>(this, "topic_localtoremote_delayed", "/Teleop_LocalToRemote_Delayed");
    
    time_delay = get_safe_param<double>(this, "time_delay", 0.1);
    
    sub_remote_ = this->create_subscription<iris_teleop::msg::TeleopState>(topic_RemoteToLocal_, rclcpp::SensorDataQoS(), std::bind(&TimeDelayGenerator::callback_remote, this, _1));
    sub_local_ = this->create_subscription<iris_teleop::msg::TeleopState>(topic_LocalToRemote_, rclcpp::SensorDataQoS(), std::bind(&TimeDelayGenerator::callback_local, this, _1));
    pub_remote_to_local_delayed_ = this->create_publisher<iris_teleop::msg::TeleopState>(topic_RemoteToLocal_Delayed_, rclcpp::SensorDataQoS());
    pub_local_to_remote_delayed_ = this->create_publisher<iris_teleop::msg::TeleopState>(topic_LocalToRemote_Delayed_, rclcpp::SensorDataQoS());
  }
  












  void callback_local(const iris_teleop::msg::TeleopState::SharedPtr msg)
  {
    if (time_delay == 0.0)
    {
      pub_local_to_remote_delayed_->publish(*msg);
      return;
    }
    else
    {
      
    }



    iris_teleop::msg::TeleopState delayed_master_state;
    iris_teleop::msg::TeleopState::SharedPtr input_data (new iris_teleop::msg::TeleopState);
    *input_data = *msg;

    static iris_teleop::msg::TeleopState old_ms_msg = *msg;

    if(master_state_queue_ -> empty())
    {
      master_state_queue_ -> push(input_data);
      old_ms_msg.header.stamp = rclcpp::Clock{}.now();
      pub_local_to_remote_delayed_->publish(old_ms_msg);
    }
    else
    {
      master_state_queue_->push(input_data);

      auto time_back = rclcpp::Time(master_state_queue_->back()->header.stamp);
      auto time_front = rclcpp::Time(master_state_queue_->front()->header.stamp);
      double buffer_time_length = (time_back - time_front).seconds();

      cout<< "Buffer Time Length: " << buffer_time_length << endl;

      if(buffer_time_length > time_delay){
          delayed_master_state = *master_state_queue_->front();
          // delayed_master_state.header.stamp = rclcpp::Clock{}.now();
          pub_local_to_remote_delayed_->publish(delayed_master_state);
          master_state_queue_->pop();
          old_ms_msg = delayed_master_state;
          time_back = rclcpp::Time(master_state_queue_->back()->header.stamp);
          time_front = rclcpp::Time(master_state_queue_->front()->header.stamp);
          buffer_time_length = (time_back - time_front).seconds();
        
          while(buffer_time_length > time_delay){

              master_state_queue_->pop();

              if(master_state_queue_->empty()){
                  std::cout<< "Master State Buffer is empty!" << std::endl;
                  break;
              }
            time_back = rclcpp::Time(master_state_queue_->back()->header.stamp);
            time_front = rclcpp::Time(master_state_queue_->front()->header.stamp);
            buffer_time_length = (time_back - time_front).seconds();

          }
      }
      else{
          old_ms_msg.header.stamp = rclcpp::Clock{}.now();
          pub_local_to_remote_delayed_->publish(old_ms_msg);
      }
    }
  }

  void callback_remote(const iris_teleop::msg::TeleopState::SharedPtr msg)
  {
    iris_teleop::msg::TeleopState delayed_slave_state;
    iris_teleop::msg::TeleopState::SharedPtr input_data (new iris_teleop::msg::TeleopState);
    *input_data = *msg;

    static iris_teleop::msg::TeleopState old_ss_msg = *msg;

    if(slave_state_queue_ -> empty())
    {
        slave_state_queue_ -> push(input_data);
        old_ss_msg.header.stamp = rclcpp::Clock{}.now();
        pub_remote_to_local_delayed_->publish(old_ss_msg);
      std::cout << "queue is empty " << std::endl;

    }
    else
    {
        slave_state_queue_->push(input_data);


        auto time_back = rclcpp::Time(slave_state_queue_->back()->header.stamp);
        auto time_front = rclcpp::Time(slave_state_queue_->front()->header.stamp);
        double buffer_time_length = (time_back - time_front).seconds();
 
        
        if(buffer_time_length > time_delay){
            delayed_slave_state = *slave_state_queue_->front();
            // delayed_slave_state.header.stamp = rclcpp::Clock{}.now();
            pub_remote_to_local_delayed_->publish(delayed_slave_state);
            old_ss_msg = delayed_slave_state;
            slave_state_queue_->pop();
            
            time_back = rclcpp::Time(slave_state_queue_->back()->header.stamp);
            time_front = rclcpp::Time(slave_state_queue_->front()->header.stamp);
            buffer_time_length = (time_back - time_front).seconds();

            while(buffer_time_length > time_delay){

                slave_state_queue_->pop();

                if(slave_state_queue_->empty()){
                  std::cout<< "Slave State Buffer is empty!" << std::endl;
                    break;
                }
                time_back = rclcpp::Time(slave_state_queue_->back()->header.stamp);
                time_front = rclcpp::Time(slave_state_queue_->front()->header.stamp);
                buffer_time_length = (time_back - time_front).seconds();
            }
        }
        else{
            //old_ss_msg.header.stamp = rclcpp::Clock{}.now();
            pub_remote_to_local_delayed_->publish(old_ss_msg);
        }
    }
  
  }
  
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TimeDelayGenerator>("TimeDelayGenerator"));
  rclcpp::shutdown();
  return 0;
}














































