/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		TeleopControllerRemote.cpp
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

using namespace Eigen;
using namespace std;

typedef Matrix<double, 7, 1> Vector7d;  
typedef Matrix<double, 6, 1> Vector6d;
typedef Matrix<double, 6, 6> Matrix6d;

using std::placeholders :: _1;

class TeleopControllerRemote : public rclcpp::Node
{
private:
  // MEMBER VARIABLES
  rclcpp::Publisher<iris_teleop::msg::TeleopState>::SharedPtr pub_remote_desired_, pub_remote_to_local_;
  rclcpp::Subscription<iris_teleop::msg::TeleopState>::SharedPtr sub_remote_, sub_local_to_remote_;

  bool Remote_FirstPoseUpdated_{false};
  Affine3d Remote_Pose_;
  Affine3d Remote_Pose_Before_;
  Affine3d Remote_PoseDesired_;
  Affine3d Remote_Pose_Increment_;
  Vector6d Remote_Vel_, Remote_Wrench_;

  string topic_Remote_, topic_RemoteDesired_, topic_RemoteToLocal_, topic_LocalToRemote_;
  vector<double> vec_R_LocalBaseToRemoteBase_;
  Matrix3d R_LocalBaseToRemoteBase_;

  double dt{0.001};
  int popc_type_{0};
  bool controller_activate_{false};

  POPC_Slave popc_slave_;
  Vector6d Vs_, Fe_, Fs_;

public:
  double pose_scale_localtoremote_;
  double wrench_scale_localtoremote_;

  // CONSTRUCTOR  
  TeleopControllerRemote(std::string node_name) : Node(node_name)
  {
    // ROS PARAMS 
    topic_Remote_ = get_safe_param<string>(this, "topic_remote", "/Teleop_Remote");
    topic_RemoteDesired_ = get_safe_param<string>(this, "topic_remotedesired", "/Teleop_RemoteDesired");
    topic_RemoteToLocal_ = get_safe_param<string>(this, "topic_remotetolocal", "/Teleop_RemoteToLocal");
    topic_LocalToRemote_ = get_safe_param<string>(this, "topic_localtoremote", "/Teleop_LocalToRemote");
    pose_scale_localtoremote_ = get_safe_param<double>(this, "pose_scale_localtoremote", 1.0);
    wrench_scale_localtoremote_ = get_safe_param<double>(this, "wrench_scale_localtoremote", 1.0);
    vec_R_LocalBaseToRemoteBase_ = get_safe_param<vector<double>>(this, "vec_R_LocalBaseToRemoteBase", vector<double>{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    popc_type_ = get_safe_param<int>(this, "popc_type", 0);
    controller_activate_ = get_safe_param<bool>(this, "controller_activate", false);

    Matrix3d R(vec_R_LocalBaseToRemoteBase_.data());
    R_LocalBaseToRemoteBase_ = R;

    pub_remote_desired_ = this->create_publisher<iris_teleop::msg::TeleopState>(topic_RemoteDesired_, rclcpp::SensorDataQoS());
    pub_remote_to_local_ = this->create_publisher<iris_teleop::msg::TeleopState>(topic_RemoteToLocal_, rclcpp::SensorDataQoS());
    sub_remote_ = this->create_subscription<iris_teleop::msg::TeleopState>(topic_Remote_, rclcpp::SensorDataQoS(), std::bind(&TeleopControllerRemote::callback_remote, this, _1));
    sub_local_to_remote_ = this->create_subscription<iris_teleop::msg::TeleopState>(topic_LocalToRemote_, rclcpp::SensorDataQoS(), std::bind(&TeleopControllerRemote::callback_localtoremote, this, _1));
  }

  void callback_remote(const iris_teleop::msg::TeleopState::SharedPtr msg)
  {
    // GET CURRENT DEVICE POSE, CALCULATE INCREMENT, AND WRENCH (ALL IN WORLD FRAME)
    // AND PUBLISH IT TO THE LOCAL SIDE.

    // IF THIS IS THE FIRST TIME TO GET MESSAGE, BEFORE POSE IS CURRENT POSE.
    // ALSO, DESIRED POSE OF THE REMOTE ROBOT BECOMES CURRENT POSE. 

    Remote_Pose_ = PoseToAffine3d(msg->pose);
    if (!Remote_FirstPoseUpdated_)
    {
        Remote_PoseDesired_ = Remote_Pose_;
        Remote_Pose_Before_ = PoseToAffine3d(msg->pose);
        Remote_FirstPoseUpdated_ = true;
    }
    Remote_Pose_Increment_ = CalculateIncrementAffine3d(Remote_Pose_Before_, Remote_Pose_);

    // CALCULATE VELOCITY - IN PELVIS FRAME!!!
    Remote_Vel_.head(3) = Remote_Pose_Increment_.translation() * (1.0/dt); // THIS IS OBVIOUS
    Remote_Vel_.tail(3) = vex(Remote_Pose_Increment_.linear().log()) * (1.0/dt);

    iris_teleop::msg::TeleopState state;
    state.header.stamp = rclcpp::Clock{}.now();

    state.pose = msg->pose;
    state.increment = Affine3dToPose(Remote_Pose_Increment_);
    state.twist = Vector6dToTwist(Remote_Vel_);
    state.wrench = msg->wrench;

    state.q = msg->q;
    state.dq = msg->dq;

    // == TDPA STATE == 
    state.tdpa.header.stamp = rclcpp::Clock{}.now();
    state.tdpa.vs = Vector6dToTwist(Remote_Vel_);
    state.tdpa.fs = msg->tdpa.fs;
    state.tdpa.fe = msg->wrench;
    state.tdpa.e_s_in = Vector6dToEnergyState(popc_slave_.E_s_in_);

    Vs_ = Remote_Vel_;
    Fe_ = WrenchToVector6d(state.tdpa.fe);
    Fs_ = WrenchToVector6d(state.tdpa.fs);
    // ================
    
    pub_remote_to_local_->publish(state);

    Remote_Pose_Before_ = Remote_Pose_;
  }

  void callback_localtoremote(const iris_teleop::msg::TeleopState::SharedPtr msg)
  {
    if (Remote_FirstPoseUpdated_)
    {
        iris_teleop::msg::TeleopState state;
        state.header.stamp = rclcpp::Clock{}.now();

        // GET INCREMENT FROM LOCAL DEVICE, CALCULATE REMOTE DEVICE DESIRED POSE
        Affine3d Local_Pose_Increment = PoseToAffine3d(msg->increment);

        // if (popc_type_ == 1)
        // {
        //   Vector6d Vm = TwistToVector6d(msg->twist);
        //   Vector6d Fh = WrenchToVector6d(msg->tdpa.fh);
        //   Vector6d E_m_in = EnergyStateToVector6d(msg->tdpa.e_m_in);

        //   if (controller_activate_)
        //   {
        //     // Vector6d Vm_modified = popc_slave_.update(E_m_in, Fe_, Vs_, dt);

        //     Vector6d Vm_modified = popc_slave_.update_v2(E_m_in, Fe_, Vm, Vm, dt, false);

        //     Local_Pose_Increment.translation() = Vm_modified.head(3) * dt;
        //     Local_Pose_Increment.linear() = skew(Vm_modified.tail(3) * dt).exp();
            
        //     state.tdpa.v_original = Vector6dToTwist(Vm);
        //     state.tdpa.v_modified = Vector6dToTwist(Vm_modified);
        //   }
        //   else
        //   {
        //     Vector6d Vm_modified = popc_slave_.update_v2(E_m_in, Fe_, Vm, Vm, dt, true);
        //     // Vector6d Vm_modified = popc_slave_.update(E_m_in, Fe_, Vs_, dt, true);
        //   }

        //   state.tdpa.header.stamp = rclcpp::Clock{}.now();
        //   state.tdpa.vs = Vector6dToTwist(Vs_);
        //   state.tdpa.vm = msg->twist;
        //   state.tdpa.fe = Vector6dToWrench(Fe_);
        //   state.tdpa.fh = msg->tdpa.fh;
        //   state.tdpa.fs = Vector6dToWrench(Fs_);
        //   state.tdpa.e_s_in = Vector6dToEnergyState(popc_slave_.E_s_in_);
        //   state.tdpa.e_s_out = Vector6dToEnergyState(popc_slave_.E_s_out_);
        //   state.tdpa.e_m_in = msg->tdpa.e_m_in;
        // }

        Vector3d position_increment = pose_scale_localtoremote_ * Local_Pose_Increment.translation();
        Vector3d r_increment = pose_scale_localtoremote_ * vex(Local_Pose_Increment.linear().log());
        
        if (msg->clutch1.data){
            Remote_PoseDesired_.translation() += R_LocalBaseToRemoteBase_.transpose() * position_increment;
            Remote_PoseDesired_.linear() = skew(R_LocalBaseToRemoteBase_.transpose() * r_increment).exp() * Remote_PoseDesired_.linear();
        }

        // ALSO, GET WRENCH INFORMATION FROM LOCAL SIDE, TRANSFORM, AND PUBLISH TO REMOTE DRIVER. 
        Vector6d LocalWrench = WrenchToVector6d(msg->wrench);
        Vector6d RemoteWrench;
        RemoteWrench.head(3) = wrench_scale_localtoremote_ * R_LocalBaseToRemoteBase_.transpose() * LocalWrench.head(3);
        RemoteWrench.tail(3) = wrench_scale_localtoremote_ * R_LocalBaseToRemoteBase_.transpose() * LocalWrench.tail(3);


        state.pose = Affine3dToPose(Remote_PoseDesired_);
        state.wrench = Vector6dToWrench(RemoteWrench);

        state.q = msg->q;
        state.dq = msg->dq;

        state.clutch1 = msg->clutch1;
        state.clutch2 = msg->clutch2;
        state.clutch3 = msg->clutch3;

        pub_remote_desired_->publish(state);
    }
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TeleopControllerRemote>("TeleopControllerRemote"));
  rclcpp::shutdown();
  return 0;
}














































