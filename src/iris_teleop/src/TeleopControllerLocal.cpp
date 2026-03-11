/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		TeleopControllerLocal.cpp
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
#include "iris_teleop/msg/tdpa_state.hpp"

#include "popc.h"
#include "iris_mathlib.h"

using namespace Eigen;
using namespace std;

typedef Matrix<double, 7, 1> Vector7d;  
typedef Matrix<double, 6, 1> Vector6d;
typedef Matrix<double, 6, 6> Matrix6d;

using std::placeholders :: _1;

class TeleopControllerLocal : public rclcpp::Node
{
private:
  // MEMBER VARIABLES
  rclcpp::Publisher<iris_teleop::msg::TeleopState>::SharedPtr pub_local_desired_, pub_local_to_remote_;
  rclcpp::Subscription<iris_teleop::msg::TeleopState>::SharedPtr sub_local_, sub_remote_to_local_;

  bool Local_FirstPoseUpdated_{false};  
  Affine3d Local_Pose_;
  Affine3d Local_Pose_Before_;
  Affine3d Local_PoseDesired_;
  Affine3d Local_Pose_Increment_;
  Vector6d Local_Vel_, Local_Wrench_;
  Vector6d RemoteWrench_;

  string topic_Local_, topic_LocalDesired_, topic_RemoteToLocal_, topic_LocalToRemote_;
  vector<double> vec_R_LocalBaseToRemoteBase_;
  Matrix3d R_LocalBaseToRemoteBase_;

  double dt{0.001};
  int popc_type_{0};
  bool controller_activate_{false};

  bool footswitch1{false}, footswitch2{false}, footswitch3{false};

  POPC_Master popc_master_;
  POPC_MasterOnly popc_;
  Oneport_POPC popc_oneport_, popc_oneport_slave_;
  Vector6d Vm_, Vs_, Fh_, Fe_, Fs_, F_ic_;
  Vector6d Vm_modified_, Fe_modified_;

public:
  double pose_scale_remotetolocal_;
  double wrench_scale_remotetolocal_;
  // CONSTRUCTOR
  TeleopControllerLocal(std::string node_name) : Node(node_name)
  {
    // ROS PARAMS
    topic_Local_ = get_safe_param<string>(this, "topic_local", "/Teleop_Local");
    topic_LocalDesired_ = get_safe_param<string>(this, "topic_localdesired", "/Teleop_LocalDesired");
    topic_RemoteToLocal_ = get_safe_param<string>(this, "topic_remotetolocal", "/Teleop_RemoteToLocal");
    topic_LocalToRemote_ = get_safe_param<string>(this, "topic_localtoremote", "/Teleop_LocalToRemote");
    pose_scale_remotetolocal_ = get_safe_param<double>(this, "pose_scale_remotetolocal", 1.0);
    wrench_scale_remotetolocal_ = get_safe_param<double>(this, "wrench_scale_remotetolocal", 1.0);
    vec_R_LocalBaseToRemoteBase_ = get_safe_param<vector<double>>(this, "vec_R_LocalBaseToRemoteBase", vector<double>{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    popc_type_ = get_safe_param<int>(this, "popc_type", 0);
    controller_activate_ = get_safe_param<bool>(this, "controller_activate", false);

    Matrix3d R(vec_R_LocalBaseToRemoteBase_.data());
    R_LocalBaseToRemoteBase_ = R;

    pub_local_desired_ = this->create_publisher<iris_teleop::msg::TeleopState>(topic_LocalDesired_, rclcpp::SensorDataQoS());
    pub_local_to_remote_ = this->create_publisher<iris_teleop::msg::TeleopState>(topic_LocalToRemote_, rclcpp::SensorDataQoS());
    sub_local_ = this->create_subscription<iris_teleop::msg::TeleopState>(topic_Local_, rclcpp::SensorDataQoS(), std::bind(&TeleopControllerLocal::callback_local, this, _1));
    sub_remote_to_local_ = this->create_subscription<iris_teleop::msg::TeleopState>(topic_RemoteToLocal_, rclcpp::SensorDataQoS(), std::bind(&TeleopControllerLocal::callback_remotetolocal, this, _1));
  }

  void callback_local(const iris_teleop::msg::TeleopState::ConstPtr msg)
  {
    // GET CURRENT DEVICE POSE, CALCULATE INCREMENT, AND WRENCH (ALL IN WORLD FRAME)
    // AND PUBLISH IT TO THE REMOTE SIDE.

    // IF THIS IS THE FIRST TIME TO GET MESSAGE, BEFORE POSE IS CURRENT POSE.
    // ALSO, DESIRED POSE OF THE LOCAL DEVICE BECOMES CURRENT POSE. 
    Local_Pose_ = PoseToAffine3d(msg->pose);
    if (!Local_FirstPoseUpdated_)
    {
        Local_PoseDesired_ = Local_Pose_;
        Local_Pose_Before_ = PoseToAffine3d(msg->pose);
        Local_FirstPoseUpdated_ = true;
    }
    Local_Pose_Increment_ = CalculateIncrementAffine3d(Local_Pose_Before_, Local_Pose_);

    footswitch1 = msg->clutch1.data;
    footswitch2 = msg->clutch2.data;
    footswitch3 = msg->clutch3.data;

    // CALCULATE VELOCITY - IN PELVIS FRAME!!!
    Local_Vel_.head(3) = Local_Pose_Increment_.translation() * (1.0/dt); 
    Local_Vel_.tail(3) = vex(Local_Pose_Increment_.linear().log()) * (1.0/dt);

    iris_teleop::msg::TeleopState state;
    state.header.stamp = rclcpp::Clock{}.now();

    if (footswitch1)
    {
      state.increment = Affine3dToPose(Local_Pose_Increment_);
    }
    else
    {
      state.increment = Affine3dToPose(Affine3d::Identity());
    }

    state.pose = Affine3dToPose(Local_Pose_);
    state.twist = Vector6dToTwist(Local_Vel_);
    state.clutch1 = msg->clutch1;
    state.clutch2 = msg->clutch2;
    state.clutch3 = msg->clutch3;
   
    state.wrench = msg->wrench;
 
    state.q = msg->q;
    state.dq = msg->dq;

    Vm_ = Local_Vel_;
    Fh_ = WrenchToVector6d(msg->wrench);
    F_ic_ = WrenchToVector6d(msg->tdpa.fic);

    // == TDPA STATE == 
    state.tdpa.header.stamp = rclcpp::Clock{}.now();
    state.tdpa.vm = Vector6dToTwist(Local_Vel_);
    state.tdpa.vs = Vector6dToTwist(Vs_);
    state.tdpa.fh = msg->wrench;
    state.tdpa.fe = Vector6dToWrench(Fe_);
    state.tdpa.fs = Vector6dToWrench(Fs_);
    state.tdpa.fic = msg->tdpa.fic;

    // {
    //   static Vector6d E_m_in(Vector6d::Zero()), E_s_out(Vector6d::Zero());
    //   Vector6d Master_Power = Vm_.cwiseProduct(Fh_);
    //   Vector6d Slave_Power = Vs_.cwiseProduct(Fe_);

    //   for (int i = 0; i < 6; ++i)
    //   {
    //     if (Master_Power(i) > 0)
    //       E_m_in(i) += Master_Power(i) * 0.001; // Assuming control loop runs at 1kHz
    //     if (Slave_Power(i) < 0)
    //       E_s_out(i) += Slave_Power(i) * 0.001;
    //   }

    //   Vector6d V_modified = Vm_;

    //   for (int i{0}; i < 6; ++i)
    //   {
    //     if (E_s_out(i) + E_m_in(i) < 0.0)
    //     {
    //       if(Fe_(i) * Fe_(i) > 0.0)
    //       {
    //         double beta = (E_s_out(i) + E_m_in(i)) / (Fe_(i)*Fe_(i)*0.001);
    //         E_s_out_(i) -= Fe_(i) * Vs_(i) * 0.001;
    //         V_modified(i) -= beta * Fe_(i);
    //         E_s_out_(i) += Fe_(i) * V_modified(i) * 0.001;
    //       }
    //     }
    //   }

    //   Local_Pose_Increment_.translation() = Vm_modified_.head(3) * dt;
    //   Local_Pose_Increment_.linear() = skew(Vm_modified_.tail(3) * dt).exp();
    //   state.increment = Affine3dToPose(Local_Pose_Increment_);

      
    // }
    

    if (popc_type_ == 0)
    {
      state.tdpa.e_m_in = Vector6dToEnergyState(popc_master_.E_m_in_);
    }

    if (popc_type_ == 1)
    {
      state.tdpa.e_m_in = Vector6dToEnergyState(popc_master_.E_m_in_);
    }

    if (popc_type_ == 2)
    {
      if (controller_activate_)
      {
        Vm_modified_ = popc_.update_master(F_ic_ + Fh_, Vm_, Fe_, dt, false);
        // Local_Pose_Increment_.translation() = Vm_modified_.head(3) * dt;
        // Local_Pose_Increment_.linear() = skew(Vm_modified_.tail(3) * dt).exp();
        // state.increment = Affine3dToPose(Local_Pose_Increment_);
      }
      else
      {
        Vm_modified_ = popc_.update_master(F_ic_ + Fh_, Vm_, Fe_, dt, true);
      }
      state.tdpa.v_original = Vector6dToTwist(Vm_);
      state.tdpa.v_modified = Vector6dToTwist(Vm_modified_);
      state.tdpa.e_m_in = Vector6dToEnergyState(popc_.E_m_in_);
      state.tdpa.e_m_out = Vector6dToEnergyState(popc_.E_m_out_);
      state.tdpa.e_s_in = Vector6dToEnergyState(popc_.E_s_in_);
      state.tdpa.e_s_out = Vector6dToEnergyState(popc_.E_s_out_);
    }

    // ================

    pub_local_to_remote_->publish(state);

    Local_Pose_Before_ = Local_Pose_;
  }

  void callback_remotetolocal(const iris_teleop::msg::TeleopState::ConstPtr msg)
  {
    if (Local_FirstPoseUpdated_)
    {
      // GET INCREMENT FROM REMOTE DEVICE, CALCULATE LOCAL DEVICE DESIRED POSE, AND SEND IT TO THE LOCAL DEVICE DRIVER. 
      Affine3d Remote_Pose_Increment = PoseToAffine3d(msg->increment);
      Vector3d position_increment = pose_scale_remotetolocal_ * Remote_Pose_Increment.translation();
      Vector3d r_increment = pose_scale_remotetolocal_ * vex(Remote_Pose_Increment.linear().log());
      Local_PoseDesired_.translation() += R_LocalBaseToRemoteBase_ * position_increment;
      Local_PoseDesired_.linear() = skew(R_LocalBaseToRemoteBase_ * r_increment).exp() * Local_PoseDesired_.linear();

      // ALSO, GET WRENCH INFORMATION FROM REMOTE SIDE, TRANSFORM, AND PUBLISH TO LOCAL DRIVER. 
      Vector6d RemoteWrench = WrenchToVector6d(msg->wrench);
      
      Vector6d LocalWrench;
      LocalWrench.head(3) = wrench_scale_remotetolocal_ * R_LocalBaseToRemoteBase_ * RemoteWrench.head(3);
      LocalWrench.tail(3) = wrench_scale_remotetolocal_ * R_LocalBaseToRemoteBase_ * RemoteWrench.tail(3);

      iris_teleop::msg::TeleopState state;
      state.header.stamp = rclcpp::Clock{}.now();
      state.pose = Affine3dToPose(Local_PoseDesired_);
      state.wrench = Vector6dToWrench(LocalWrench);

      state.q = msg->q;
      state.dq = msg->dq;

      Fs_ = WrenchToVector6d(msg->tdpa.fs);
      Fe_ = WrenchToVector6d(msg->tdpa.fe);
      Vs_ = TwistToVector6d(msg->tdpa.vs);

      // == TDPA STATE == 
      state.tdpa.header.stamp = rclcpp::Clock{}.now();
      state.tdpa.vm = Vector6dToTwist(Vm_);
      state.tdpa.vs = Vector6dToTwist(Vs_);
      state.tdpa.fh = Vector6dToWrench(Fh_);
      state.tdpa.fe = Vector6dToWrench(Fe_);
      state.tdpa.fs = Vector6dToWrench(Fs_);
      state.tdpa.fic = Vector6dToWrench(F_ic_);

      if (popc_type_ == 0)
      {
        Vector6d E_s_in = EnergyStateToVector6d(msg->tdpa.e_s_in);

        if (controller_activate_)
        {
          Vector6d Fe_modified = popc_master_.update(E_s_in, Fe_, -Vm_, dt);
          state.wrench = Vector6dToWrench(Fe_modified);
          state.tdpa.f_original = Vector6dToWrench(Fe_);
          state.tdpa.f_modified = Vector6dToWrench(Fe_modified_);
        }
        else
        {
          Vector6d Fe_modified = popc_master_.update(E_s_in, Fe_, -Vm_, dt, true);
        }
        state.tdpa.e_s_in = Vector6dToEnergyState(E_s_in);
        state.tdpa.e_m_in = Vector6dToEnergyState(popc_master_.E_m_in_);
        state.tdpa.e_m_out = Vector6dToEnergyState(popc_master_.E_m_out_);
      }

      if (popc_type_ == 1)
      {
        Vector6d E_s_in = EnergyStateToVector6d(msg->tdpa.e_s_in);

        if (controller_activate_)
        {
          Vector6d Fe_modified = popc_master_.update(E_s_in, -Fe_, Vm_, dt);
          state.wrench = Vector6dToWrench(-Fe_modified);
          state.tdpa.f_original = Vector6dToWrench(Fe_);
          state.tdpa.f_modified = Vector6dToWrench(Fe_modified_);
        }
        else
        {
          Vector6d Fe_modified = popc_master_.update(E_s_in, -Fe_, Vm_, dt, true);
        }
        state.tdpa.e_s_in = Vector6dToEnergyState(E_s_in);
        state.tdpa.e_m_in = Vector6dToEnergyState(popc_master_.E_m_in_);
        state.tdpa.e_m_out = Vector6dToEnergyState(popc_master_.E_m_out_);
      }

      if (popc_type_ == 2)
      {
        if (controller_activate_)
        {
          Fe_modified_ = popc_.update_slave(-Fe_, Vm_, dt, false);
          state.wrench = Vector6dToWrench(-Fe_modified_);

          // Fe_modified_ = popc_oneport_.update(Vm_, -Fe_, dt);
          // state.wrench = Vector6dToWrench(-Fe_modified_);

          state.tdpa.f_original = Vector6dToWrench(Fe_);
          state.tdpa.f_modified = Vector6dToWrench(Fe_modified_);
        }
        else
        {
          Fe_modified_ = popc_.update_slave(-Fe_, Vm_, dt, true);
        }
        state.tdpa.e_s_in = Vector6dToEnergyState(popc_.E_s_in_);
        state.tdpa.e_s_out = Vector6dToEnergyState(popc_.E_s_out_);
        state.tdpa.e_m_in = Vector6dToEnergyState(popc_.E_m_in_);
        state.tdpa.e_m_out = Vector6dToEnergyState(popc_.E_m_out_);
      }
      pub_local_desired_->publish(state);
    }
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TeleopControllerLocal>("TeleopControllerLocal"));
  rclcpp::shutdown();
  return 0;
}
