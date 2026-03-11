#include <chrono>
#include <functional>
#include <memory>
#include <string>

// EIGEN
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/QR>
typedef Eigen::Matrix<double, 6, 1> Vector6d;
typedef Eigen::Matrix<double, 7, 1> Vector7d;

// ROS
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float64_multi_array.hpp" 
#include "sensor_msgs/msg/joint_state.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "iris_teleop/msg/teleop_state.hpp"
using namespace std::chrono_literals;


// CUSTOM
#include "examples_common.h"
#include "GravityCompensator.h"
#include "iris_mathlib.h"
#include "MovingAverageFilter.h"

using namespace std;
using namespace Eigen;

bool ft_ready{false};
Vector3d ext_force{0,0,0}, ext_torque{0,0,0};
Vector3d ext_force_compensated{0,0,0}, ext_torque_compensated{0,0,0};
void callback_wrench(const geometry_msgs::msg::WrenchStamped::ConstPtr msg) 
{
  ft_ready = true;
  ext_force << msg->wrench.force.x, msg->wrench.force.y, msg->wrench.force.z;
  ext_torque << msg->wrench.torque.x, msg->wrench.torque.y, msg->wrench.torque.z;
}

Vector6d RemoteWrench_Pelvis;
Affine3d LocalPose_Desired_Pelvis;
bool Teleop_connected{false};
Vector6d Vs_;
void callback_Teleop_LocalDesired(const iris_teleop::msg::TeleopState::ConstPtr msg)
{
  RemoteWrench_Pelvis = WrenchToVector6d(msg->wrench);
  LocalPose_Desired_Pelvis = PoseToAffine3d(msg->pose);
  Teleop_connected = true;
  Vs_ = TwistToVector6d(msg->tdpa.vs);
}

geometry_msgs::msg::Pose RemotePose_Pelvis_pose;
Affine3d RemotePose_Pelvis;
std::array<double, 7> Remote_joint;
bool RemotePose_updated{false};
void callback_Teleop_Remote(const iris_teleop::msg::TeleopState::ConstPtr msg)
{
  if (!RemotePose_updated)
  {
    RemotePose_Pelvis_pose = msg->pose;
    Remote_joint = msg->q;
    RemotePose_updated = true;
  }
  RemotePose_Pelvis = PoseToAffine3d(msg->pose);
}

bool footswitch1{false}, footswitch2{false}, footswitch3{false};
void callback_footswitch1(const std_msgs::msg::Bool::ConstPtr msg)
{
  footswitch1 = msg->data;
}
void callback_footswitch2(const std_msgs::msg::Bool::ConstPtr msg)
{
  footswitch2 = msg->data;
}
void callback_footswitch3(const std_msgs::msg::Bool::ConstPtr msg)
{
  footswitch3 = msg->data;
}

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("local_virtual_human");

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);

    string robot_ip = get_safe_param<string>(node, "robot_ip", "172.16.0.41");
  string robot_place = get_safe_param<string>(node, "robot_place", "local");
  string robot_side = get_safe_param<string>(node, "robot_side", "left");

  std::vector<std::string> joint_names = get_safe_param<std::vector<std::string>>(node, "joint_names", {"local_left_joint1", "local_left_joint2", "local_left_joint3", "local_left_joint4", "local_left_joint5", "local_left_joint6", "local_left_joint7"});

  bool enable_inertia_comp = get_safe_param<bool>(node, "enable_inertia_comp", true);
  bool enable_friction_comp = get_safe_param<bool>(node, "enable_friction_comp", true);
  bool enable_teleoperation = get_safe_param<bool>(node, "enable_teleoperation", false);
  string mapping_type = get_safe_param<string>(node, "mapping_type", "joint");

  double WorldToBase_Roll = get_safe_param<double>(node, "WorldToBase_Roll", -0.831);
  double WorldToBase_Pitch = get_safe_param<double>(node, "WorldToBase_Pitch", 0.212);
  double WorldToBase_Yaw = get_safe_param<double>(node, "WorldToBase_Yaw", -0.155);
  const Vector3d original_g(0, 0, -9.81);
  Matrix3d R_WorldToBase;
  R_WorldToBase = AngleAxisd(WorldToBase_Yaw, Vector3d::UnitZ()) * AngleAxisd(WorldToBase_Pitch, Vector3d::UnitY()) * AngleAxisd(WorldToBase_Roll, Vector3d::UnitX());
  Vector3d tilted_g = R_WorldToBase.inverse() * original_g;

  double Load_mass = get_safe_param<double>(node, "Load_mass", 0.6474);
  double Load_CoM_x = get_safe_param<double>(node, "Load_CoM_x", 0.0);
  double Load_CoM_y = get_safe_param<double>(node, "Load_CoM_y", 0.0048964);
  double Load_CoM_z = get_safe_param<double>(node, "Load_CoM_z", 0.0413412);

  double gravity_earth_x = get_safe_param<double>(node, "gravity_earth_x", 0.0);
  double gravity_earth_y = get_safe_param<double>(node, "gravity_earth_y", 0.0);
  double gravity_earth_z = get_safe_param<double>(node, "gravity_earth_z", -9.81);
  Vector3d gravity_earth{gravity_earth_x, gravity_earth_y, gravity_earth_z};

  double m_load = get_safe_param<double>(node, "m_load", 0.0);
  double force_offset_x = get_safe_param<double>(node, "force_offset_x", 0.0);
  double force_offset_y = get_safe_param<double>(node, "force_offset_y", 0.0);
  double force_offset_z = get_safe_param<double>(node, "force_offset_z", 0.0);
  Vector3d force_offset{force_offset_x, force_offset_y, force_offset_z};

  double torque_offset_x = get_safe_param<double>(node, "torque_offset_x", 0.0);
  double torque_offset_y = get_safe_param<double>(node, "torque_offset_y", 0.0);
  double torque_offset_z = get_safe_param<double>(node, "torque_offset_z", 0.0);
  Vector3d torque_offset{torque_offset_x, torque_offset_y, torque_offset_z};

  double EE_x_Cload_x = get_safe_param<double>(node, "EE_x_Cload_x", 0.0);
  double EE_x_Cload_y = get_safe_param<double>(node, "EE_x_Cload_y", 0.0);
  double EE_x_Cload_z = get_safe_param<double>(node, "EE_x_Cload_z", 0.0);
  Vector3d EE_x_Cload{EE_x_Cload_x, EE_x_Cload_y, EE_x_Cload_z};

  double ic_force_scale = get_safe_param<double>(node, "ic_force_scale", 2.0);
  double ic_torque_scale = get_safe_param<double>(node, "ic_torque_scale", 3.0);

  bool get_force_feedback = get_safe_param<bool>(node, "get_force_feedback", true);
  double force_feedback_scale = get_safe_param<double>(node, "force_feedback_scale", 0.1);
  bool get_position_feedback = get_safe_param<bool>(node, "get_position_feedback", false);
  double position_feedback_stiffness_pos = get_safe_param<double>(node, "position_feedback_stiffness_pos", 1000.0);
  double position_feedback_damping_pos = get_safe_param<double>(node, "position_feedback_damping_pos", 0.1);
  double position_feedback_stiffness_ori = get_safe_param<double>(node, "position_feedback_stiffness_ori", 10.0);
  double position_feedback_damping_ori = get_safe_param<double>(node, "position_feedback_damping_ori", 0.1);
  
  

  executor.spin_some();

  // Set Variables


      // Get state variables
    //   std::array<double, 49> mass_array = model.mass(robot_state);
    //   std::array<double, 7> coriolis_array = model.coriolis(robot_state);
    //   std::array<double, 7> gravity_array = model.gravity(robot_state);
    //   std::array<double, 7> gravity_tilted_array = model.gravity(robot_state, {tilted_g(0), tilted_g(1), tilted_g(2)});
    //   std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);
    //   std::array<double, 16> F_T_ft{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.0464, 1};
    //   std::array<double, 42> ft_jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state.q, F_T_ft, F_T_ft);
    //   std::array<double, 16> F_T_left_hand{1.0, 0.0, 0.0, 0.0, 0.0, -0.506, 0.862, 0.0, 0.0, -0.862, -0.506, 0.0, 0.0, -0.053, 0.171, 1.0};
    //   std::array<double, 16> F_T_right_hand{1.0, 0.0, 0.0, 0.0, 0.0, -0.506, -0.862, 0.0, 0.0, 0.862, -0.506, 0.0, 0.0, 0.053, 0.171, 1.0};
    //   std::array<double, 16> F_T_hand = (robot_side == "left")? F_T_left_hand : F_T_right_hand;
    //   std::array<double, 42> hand_jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state.q, F_T_hand, F_T_hand);

      // Convert to Eigen
    //   Map<const Matrix<double, 7, 7>> mass(mass_array.data());
    //   Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
    //   Map<const Matrix<double, 7, 1>> gravity(gravity_array.data());
    //   Map<const Matrix<double, 7, 1>> gravity_tilted(gravity_tilted_array.data());
    //   Map<const Matrix<double, 6, 7>> jacobian(jacobian_array.data());
    //   Map<const Matrix<double, 6, 7>> jacobian_ft(ft_jacobian_array.data());
    //   Map<const Matrix<double, 6, 7>> jacobian_hand(hand_jacobian_array.data());
    //   Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
    //   Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
    //   Map<const Matrix<double, 6, 1>> f_ext{robot_state.O_F_ext_hat_K.data()};
    //   Map<const Matrix<double, 7, 1>> tau_j(robot_state.tau_J.data());
    //   Map<const Matrix<double, 7, 1>> tau_jd(robot_state.tau_J_d.data());
    //   Affine3d T_BaseToEE(Matrix4d::Map(robot_state.O_T_EE.data()));

    //   Vector7d tau_cmd = coriolis - gravity + gravity_tilted;

        if (enable_teleoperation && (!RemotePose_updated || !Teleop_connected)) // IF TELEOPERATION IS ENABLED, BUT REMOTE POSE IS NOT UPDATED OR TELEOPERATION IS NOT CONNECTED
        {
          //
        }
        else // IF TELEOPERATION IS DISABLED OR TELEOPERATION IS ENABLED AND REMOTE POSE IS UPDATED AND TELEOPERATION IS CONNECTED
        {
          if (footswitch1 || footswitch2)
          {
            // F_op Update
     

            // ======================= INERTIA COMPENSATION AND FRICTION COMPENSATION ====================================================
            if (ft_ready && enable_inertia_comp)
            {
              // Vector6d Wrench_EEFrame, Wrench_BaseFrame;
              // Wrench_EEFrame << ext_force_compensated, ext_torque_compensated;
              // // mafilt_wrench.push(Wrench_EEFrame);
              // Wrench_BaseFrame << 2.0 * T_BaseToEE.rotation()*ext_force_compensated, 2.0 * T_BaseToEE.rotation()*ext_torque_compensated;
              // tau_cmd += jacobian.transpose() * Wrench_BaseFrame;

              Vector6d Wrench_EEFrame, Wrench_BaseFrame;
              Wrench_EEFrame << ext_force_compensated, ext_torque_compensated;
              mafilt_wrench.push(Wrench_EEFrame);
              Wrench_BaseFrame << ic_force_scale * T_BaseToEE.rotation()*mafilt_wrench.getresult().head(3), ic_torque_scale * T_BaseToEE.rotation()*mafilt_wrench.getresult().tail(3);
            //   tau_cmd += jacobian.transpose() * Wrench_BaseFrame;

            }



            // - JOINT LIMIT AVOIDANCE ALGORITHM
            JointLimitAvoidance JLA(robot_side);
            VectorXd tau_jla = JLA.CalculateTorque(q, dq);
            tau_cmd += tau_jla;

            if (enable_teleoperation)
            {
              // TELEOPERATION HAPTIC FEEDBACK. 
              if (get_force_feedback)
              {
                Vector6d RemoteWrench_Base;
                RemoteWrench_Base.head(3) = R_WorldToBase.inverse() * RemoteWrench_Pelvis.head(3);
                RemoteWrench_Base.tail(3) = R_WorldToBase.inverse() * RemoteWrench_Pelvis.tail(3);
                // == 1. Non-filtered Version
                // VectorXd tau_haptics = force_feedback_scale * jacobian_hand.transpose() * RemoteWrench_Base; 
                // == 2. Filtered Version
                mafilt_feedbackwrench.push(RemoteWrench_Base);
                VectorXd tau_haptics = jacobian_hand.transpose() * (force_feedback_scale * mafilt_feedbackwrench.getresult());
                tau_cmd += tau_haptics;
              }
   
            }
  
            q_footswitch_lock = q;
          }
          else
          {
            VectorXd joint_error(7);
            joint_error = q_footswitch_lock - q;
            MatrixXd K = K_vec.asDiagonal();
            MatrixXd D = D_vec.asDiagonal();
            tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);
          }
        }

        auto state = iris_teleop::msg::TeleopState();
        state.header.stamp = rclcpp::Clock{}.now();
        state.pose = Affine3dToPose(T_PelvisToBase * T_BaseToEE * T_EEToPalm);
        state.clutch1.data = footswitch1; 
        state.clutch2.data = footswitch2; 
        state.clutch3.data = footswitch3; 
        Vector6d ext_ft_world;
        // ext_ft_world <<  R_WorldToBase * T_BaseToEE.rotation() * ext_force_compensated, R_WorldToBase * T_BaseToEE.rotation() * ext_torque_compensated;
        ext_ft_world <<  R_WorldToBase * T_BaseToEE.rotation() * ext_force, R_WorldToBase * T_BaseToEE.rotation() * ext_torque;

        state.wrench = Vector6dToWrench(ext_ft_world);
        state.q = robot_state.q;
        state.dq = robot_state.dq;
        Vector6d Wrench_inertia_comp_world;
        // Wrench_inertia_comp_world << ic_force_scale * T_PelvisToBase.rotation() * T_BaseToEE.rotation()*mafilt_wrench.getresult().head(3), ic_torque_scale * T_PelvisToBase.rotation() * T_BaseToEE.rotation()*mafilt_wrench.getresult().tail(3);
        Wrench_inertia_comp_world.setZero();
        state.tdpa.fic = Vector6dToWrench(Wrench_inertia_comp_world);
        // state.tau = 
        teleopstate_pub->publish(state);
      




  rclcpp::shutdown();
  return 0;

}
