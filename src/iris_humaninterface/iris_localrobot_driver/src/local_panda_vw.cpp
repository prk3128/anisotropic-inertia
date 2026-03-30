/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		panda_driver.cpp
 \author	Joong-Ku Lee
 \date		JAN 23, 2024
 *********************************************************************/

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <deque> 

// EIGEN
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/QR>
typedef Eigen::Matrix<double, 6, 1> Vector6d;
typedef Eigen::Matrix<double, 7, 1> Vector7d;

// FRANKA
#include <franka/robot.h>
#include <franka/robot_state.h>
#include <franka/model.h>
#include <franka/exception.h>
#include <franka/rate_limiting.h>

// ROS
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float64_multi_array.hpp" 
#include "sensor_msgs/msg/joint_state.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "iris_teleop/msg/teleop_state.hpp"
using namespace std::chrono_literals;

// TF
#include "tf2_ros/transform_listener.h"
#include "tf2_ros/buffer.h"
#include "tf2_eigen/tf2_eigen.hpp"
#include "tf2_eigen_kdl/tf2_eigen_kdl.hpp"
#include "tf2_kdl/tf2_kdl.hpp"

// KDL
#include <ament_index_cpp/get_package_share_directory.hpp> // get_package_share_directory
#include <kdl/tree.hpp>
#include <kdl/kdl.hpp>
#include <kdl/chain.hpp>
#include <kdl/chaindynparam.hpp>
#include <kdl_parser/kdl_parser.hpp>
#include <boost/scoped_ptr.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <kdl/chainidsolver_recursive_newton_euler.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/frames_io.hpp>
#include <kdl/chainiksolverpos_nr.hpp>
#include <kdl/chainiksolverpos_nr_jl.hpp>
#include <kdl/chainiksolvervel_pinv.hpp>

// CUSTOM
#include "examples_common.h"
#include "GravityCompensator.h"
#include "iris_mathlib.h"
#include "MovingAverageFilter.h"
#include "JointLimitAvoidance.h"
#include "popc.h"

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

bool vf_activate{false};
Vector3d vf_axis{1.0, 0.0, 0.0}, vf_centerpoint{0.0, 0.0, 0.0};

void callback_vf(const geometry_msgs::msg::Pose::ConstPtr msg)
{
  if (!vf_activate)
  {
    vf_activate = true;
    vf_centerpoint(0) = msg->position.x + 0.15;
    vf_centerpoint(1) = msg->position.y + 0.12;
    vf_centerpoint(2) = msg->position.z + 0.23;
  }
}

double MAX_FORCE{20.0}, MAX_TORQUE{5.0};
double Kp_vf_pos{300.0}, Kp_vf_ori{10.0};
double Kd_vf_pos{50.0}, Kd_vf_ori{3.0};
Vector6d generate_vf_force(const Vector3d vf_axis, const Vector3d vf_centerpoint, const Affine3d ee_pose, const Vector6d vel)
{
  Vector3d attraction_force = Vector3d::Zero(); // Initialize the force vector to zero
  Vector3d alignment_torque = Vector3d::Zero();
  Vector6d res;
  res.setZero();

  if (vf_activate) // Only calculate force if the virtual fixture is active
  {
    Vector3d p_ee = ee_pose.translation();
    Vector3d normalized_vf_axis = vf_axis.normalized();
    Vector3d vec_center_to_ee = p_ee - vf_centerpoint;
    Vector3d projection_on_axis = vec_center_to_ee.dot(normalized_vf_axis) * normalized_vf_axis;
    Vector3d vec_ee_to_closest_point = projection_on_axis - vec_center_to_ee;
    double distance_to_axis = vec_ee_to_closest_point.norm();

    Vector3d force_direction = vec_ee_to_closest_point.normalized();
    double force_magnitude = Kp_vf_pos * (distance_to_axis);
    attraction_force = force_magnitude * force_direction;

    Vector3d ee_x_axis = ee_pose.rotation().col(0);
    Vector3d rotation_error_axis = ee_x_axis.cross(normalized_vf_axis);

    double dot_product = ee_x_axis.dot(normalized_vf_axis);
    dot_product = std::fmax(-1.0, std::fmin(1.0, dot_product)); // Clamp to valid range for acos
    double angle_error = std::acos(dot_product);

    Vector3d torque_direction = rotation_error_axis.normalized();
    double torque_magnitude = Kp_vf_ori * angle_error;
    alignment_torque = torque_magnitude * torque_direction;

    if (attraction_force.norm() > MAX_FORCE)
    {
      attraction_force = attraction_force * MAX_FORCE / attraction_force.norm();
    }
    if (alignment_torque.norm() > MAX_TORQUE)
    {
      alignment_torque = alignment_torque * MAX_TORQUE / alignment_torque.norm();
    }
    res << attraction_force, alignment_torque;

    Vector3d linear_vel = vel.head(3);
    Vector3d vel_along_axis = linear_vel.dot(normalized_vf_axis) * normalized_vf_axis;
    Vector3d vel_perpendicular_to_axis = linear_vel - vel_along_axis;
    res.head(3) += Kd_vf_pos * (-vel_perpendicular_to_axis); 

    Vector3d angular_vel = vel.tail(3);
    Vector3d angular_vel_along_axis = angular_vel.dot(normalized_vf_axis) * normalized_vf_axis; 
    Vector3d angular_vel_perpendicular_to_axis = angular_vel - angular_vel_along_axis;
    res.tail(3) += Kd_vf_ori * (-angular_vel_perpendicular_to_axis); 
  }

  return res;
}

class PredictiveTDPA_Z {
public:
    // Constructor
    PredictiveTDPA_Z(int delay_steps, double mass)
        : delay_steps_(delay_steps), mass_(mass),
          total_Ein_(0.0), total_Eout_(0.0) 
    {
        // Initialize Queue with zeros (Scalar)
        for(int i=0; i < delay_steps_; ++i) {
            force_queue_.push_back(0.0);
        }
    }

    // Main Compute Function (Scalar Version for Z-axis)
    // f_ideal: The Z-axis force we WANT to send
    // v_curr: Current Z-axis linear velocity
    // dt: Control period
    double Compute(double f_ideal, double v_curr, double dt) 
    {
        // 1. Observer: Energy check based on delayed force
        double f_delayed = force_queue_.front();
        double P_curr = f_delayed * v_curr; // Power = Force_Z * Vel_Z

        if (P_curr < 0) total_Ein_ -= P_curr * dt;
        else total_Eout_ += P_curr * dt;

        // 2. Prediction: Simulate future based on queue
        double v_sim = v_curr;
        double pred_Ein_add = 0.0;
        double pred_Eout_add = 0.0;

        // Iterate through the queue to simulate "Future"
        for (const auto& f_future : force_queue_) {
            // Dynamics: F = ma  ->  a = F/m (Scalar)
            double acc = f_future / mass_;
            v_sim += acc * dt;

            double P_sim = f_future * v_sim;
            if (P_sim < 0) pred_Ein_add -= P_sim * dt;
            else pred_Eout_add += P_sim * dt;
        }
        // v_sim is now V_pred (Predicted Z Velocity)

        // 3. Passivity Controller
        double f_cmd = f_ideal;
        double W_new_cmd = f_ideal * v_sim * dt; 

        double Ein_future = total_Ein_ + pred_Ein_add;
        double Eout_future_base = total_Eout_ + pred_Eout_add;

        if (W_new_cmd > 0) { // If releasing energy
            double Eout_total = Eout_future_base + W_new_cmd;

            if (Eout_total > Ein_future) {
                // Passivity Violated!
                double W_allowed = Ein_future - Eout_future_base;
                if (W_allowed < 0) W_allowed = 0;

                // Scaling Factor (alpha)
                double alpha = 0.0;
                if (std::abs(W_new_cmd) > 1e-9) {
                    alpha = W_allowed / W_new_cmd;
                }
                
                // Clamp alpha
                if (alpha > 1.0) alpha = 1.0;
                if (alpha < 0.0) alpha = 0.0;

                // Apply scaling ONLY to Z-axis force
                f_cmd = f_ideal * alpha;
            }
        }

        // 4. Update Queue (Shift & Push)
        force_queue_.pop_front();
        force_queue_.push_back(f_cmd);

        return f_cmd;
    }

private:
    int delay_steps_;
    double mass_;
    double total_Ein_;
    double total_Eout_;
    std::deque<double> force_queue_;
};









void shutdown_gracefully(int signal) 
{
  rclcpp::shutdown();
  this_thread::sleep_for(chrono::milliseconds(500));
  exit(signal);
}

KDL::JntArray Vector7dToJntArray(const Vector7d vector7d)
{
    KDL::JntArray q_out(vector7d.size());
    for (int i{0}; i < vector7d.size(); ++i)
    {
        q_out(i) = vector7d(i);
    }
    return q_out;
}

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("local_panda_driver");

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);

  signal(SIGINT, shutdown_gracefully);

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
  
  GravityCompensator gravity_compensator(gravity_earth, m_load, force_offset, torque_offset, EE_x_Cload);
  ExponentialMovingAverageFilter mafilt_wrench(6, 0.99);
  // ExponentialMovingAverageFilter mafilt_wrench(6, 0.941); // 10Hz cutoff frequency
  // ExponentialMovingAverageFilter mafilt_feedbackwrench(6, 0.98);
  // MovingAverageFilter mafilt_wrench(6, 100);
  MovingAverageFilter mafilt_feedbackwrench(6, 1);

  POPC_Desireddamping popc_desireddamping;
  POPC_MasterOnly popc_;
  Oneport_POPC popc_oneport_;

  VectorXd d_k_1 = VectorXd::Zero(7);

  VectorXd Coulomb(7), Viscous(7);
  Coulomb(0) = get_safe_param<double>(node, "joint1_friction_coulomb", 0.0);
  Viscous(0) = get_safe_param<double>(node, "joint1_friction_coulomb", 0.0);
  Coulomb(1) = get_safe_param<double>(node, "joint2_friction_coulomb", 0.0);
  Viscous(1) = get_safe_param<double>(node, "joint2_friction_coulomb", 0.0);
  Coulomb(2) = get_safe_param<double>(node, "joint3_friction_coulomb", 0.0);
  Viscous(2) = get_safe_param<double>(node, "joint3_friction_coulomb", 0.0);
  Coulomb(3) = get_safe_param<double>(node, "joint4_friction_coulomb", 0.0);
  Viscous(3) = get_safe_param<double>(node, "joint4_friction_coulomb", 0.0);
  Coulomb(4) = get_safe_param<double>(node, "joint5_friction_coulomb", 0.0);
  Viscous(4) = get_safe_param<double>(node, "joint5_friction_coulomb", 0.0);
  Coulomb(5) = get_safe_param<double>(node, "joint6_friction_coulomb", 0.0);
  Viscous(5) = get_safe_param<double>(node, "joint6_friction_coulomb", 0.0);
  Coulomb(6) = get_safe_param<double>(node, "joint7_friction_coulomb", 0.0);
  Viscous(6) = get_safe_param<double>(node, "joint7_friction_coulomb", 0.0);

  // TF - GET STATIC TRANSFORMATION BETWEEN PELVIS AND ROBOT BASE, BETWEEN ROBOTEE AND PALM FRAME.
  auto tf_buffer_ = std::make_unique<tf2_ros::Buffer>(node->get_clock());
  auto tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  Affine3d T_PelvisToBase, T_EEToPalm;
  try
  {
    while(!tf_buffer_->canTransform("pelvis", robot_place + "_" + robot_side + "_link0", tf2::TimePointZero) && 
          !tf_buffer_->canTransform(robot_place + "_" + robot_side + "_link8", robot_place + "_" + robot_side + "_palm", tf2::TimePointZero) && 
          rclcpp::ok()) 
    {}
    auto tf_pelvistobase = tf_buffer_->lookupTransform("pelvis", robot_place + "_" + robot_side + "_link0", tf2::TimePointZero);
    auto tf_eetopalm = tf_buffer_->lookupTransform(robot_place + "_" + robot_side + "_link8", robot_place + "_" + robot_side + "_palm", tf2::TimePointZero);
    T_PelvisToBase = tf2::transformToEigen(tf_pelvistobase);
    T_EEToPalm = tf2::transformToEigen(tf_eetopalm);
  }
  catch (tf2::TransformException &ex) 
  {
    RCLCPP_ERROR(node->get_logger(), "%s", ex.what());
  }

  // SUBSCRIBER AND PUBLISHER
  auto ft_sub = node->create_subscription<geometry_msgs::msg::WrenchStamped>("netft_data", rclcpp::SensorDataQoS(), callback_wrench);
  auto footswitch1_sub = node->create_subscription<std_msgs::msg::Bool>("/footswitch1", rclcpp::SensorDataQoS(), callback_footswitch1);
  auto footswitch2_sub = node->create_subscription<std_msgs::msg::Bool>("/footswitch2", rclcpp::SensorDataQoS(), callback_footswitch2);
  auto footswitch3_sub = node->create_subscription<std_msgs::msg::Bool>("/footswitch3", rclcpp::SensorDataQoS(), callback_footswitch3);
  auto teleopstate_sub = node->create_subscription<iris_teleop::msg::TeleopState>("Teleop_LocalDesired", rclcpp::SensorDataQoS(), callback_Teleop_LocalDesired);
  auto remotestate_sub = node->create_subscription<iris_teleop::msg::TeleopState>("Teleop_Remote", rclcpp::SensorDataQoS(), callback_Teleop_Remote);
  auto teleopstate_pub = node->create_publisher<iris_teleop::msg::TeleopState>("Teleop_Local", rclcpp::SensorDataQoS());
  auto jointstate_pub = node->create_publisher<sensor_msgs::msg::JointState>("/operatorstation/joint_states", rclcpp::SensorDataQoS());

  auto vf_sub = node->create_subscription<geometry_msgs::msg::Pose>("/bolt_pose", rclcpp::SensorDataQoS(), callback_vf);

  // JOINT STATE
  sensor_msgs::msg::JointState jointstate;
  jointstate.effort.resize(joint_names.size());
  jointstate.name.resize(joint_names.size());
  jointstate.position.resize(joint_names.size());
  jointstate.velocity.resize(joint_names.size());
  for (size_t i{0}; i < joint_names.size(); ++i)
  {
    jointstate.name[i] = joint_names[i];
  }

  // WAIT FOR REMOTE ROBOT POSE TO BE UPDATED
  if (enable_teleoperation)
  {
    while (rclcpp::ok() && !(RemotePose_updated)) 
    {
        executor.spin_some();
        RCLCPP_INFO(node->get_logger(), "Waiting for remote robot pose to be updated...");
    }
    cout<<"NODE CONNECTED. TELEOPERATION READY"<<endl;
  }

  int tdpa_delay_steps = 5;
  double tdpa_mass = 1.5; 
  PredictiveTDPA_Z tdpa_solver(tdpa_delay_steps, tdpa_mass);
  
  try
  {
    franka::Robot robot(robot_ip.c_str(), franka::RealtimeConfig::kIgnore);
    robot.automaticErrorRecovery();
    franka::Model model = robot.loadModel();

    robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                {{500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0}},
                                {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                {{500.0, 500.0, 500.0, 500.0, 500.0, 500.0}});

    franka::RobotState initial_state = robot.readOnce();

    robot.setLoad(Load_mass, {Load_CoM_x, Load_CoM_y, Load_CoM_z}, {0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001});
    robot.setEE({{1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1}});

    std::array<double, 7> q_goal; // JOINT GOAL POSITION FOR INITIALIZATION
    if (enable_teleoperation) // IF TELEOPERATION IS ENABLED
    {
      if (mapping_type == "Cartesian")
      {
        //=========== SOLVE INVERSE KINEMATICS TO MATCH LOCAL ROBOT POSE TO THE REMOTE ROBOT POSE ===========//
        // KDL SETTINGS
        KDL::Tree kdl_tree;
        KDL::Chain kdl_chain;
        std::string path = ament_index_cpp::get_package_share_directory("iris_localrobot_driver");
        std::string urdf_filename = std::string(path + "/robots/operatorstation.urdf");
        if (!kdl_parser::treeFromFile(urdf_filename, kdl_tree))
        {
            RCLCPP_ERROR(node->get_logger(), "Failed to parse urdf file");
            return 0;
        }
        if(!kdl_tree.getChain("pelvis", robot_place + "_" + robot_side + "_palm", kdl_chain))
        {
            RCLCPP_ERROR(node->get_logger(), "Failed to get chain information");
            return 0;
        }

        Map<const Matrix<double, 7, 1>> initial_q(initial_state.q.data());
        KDL::JntArray q_current = Vector7dToJntArray(initial_q);

        KDL::Frame target_frame;
        tf2::fromMsg(RemotePose_Pelvis_pose, target_frame);

        // JOINT LIMIT SETTINGS
        KDL::JntArray q_min(q_current.rows()), q_max(q_current.rows());
        // Set Joint Limit for each joint 
        if (robot_side == "left")
        {
          q_min(0) = -2.8973; q_max(0) = 2.8973; q_min(1) = -1.7628; q_max(1) = 1.7628;
        }
        else if (robot_side == "right")
        {
          q_min(0) = -2.8973; q_max(0) = 2.8973; q_min(1) = -1.7628; q_max(1) = 1.7628;
        }
        else
        {
          RCLCPP_ERROR(node->get_logger(), "PLEASE CHECK THE ROBOT SIDE PARAMTER");
        }
        q_min(2) = -2.8973; q_max(2) = 2.8973; q_min(3) = -3.0718; q_max(3) = -0.0698; q_min(4) = -2.8973; q_max(4) = 2.8973; 
        q_min(5) = -0.0175; q_max(5) = 3.7525; q_min(6) = -2.8973; q_max(6) = 2.8973;

        // CREATE IK SOLVER
        KDL::ChainFkSolverPos_recursive fksolver(kdl_chain); // Forward position solver
        KDL::ChainIkSolverVel_pinv iksolver_vel(kdl_chain); // Inverse velocity solver
        KDL::ChainIkSolverPos_NR_JL iksolver_pos_nr_jl(kdl_chain,q_min,q_max,fksolver,iksolver_vel,1000,1e-3); // Maximum 200 iterations, stop at accuracy 1e-3

        // SOLVE
        KDL::JntArray q_desired(q_current.rows());
        int IK_Result = iksolver_pos_nr_jl.CartToJnt(q_current,target_frame,q_desired);

        if (IK_Result != 0) 
        {
          RCLCPP_ERROR(node->get_logger(), "UNABLE TO SOLVE INVERSE KINEMATICS! CHANGE REMOTE ROBOT CONFIGURATION AND RUN AGAIN!");
          return 0;
        }

        q_goal = {{q_desired.data(0), q_desired.data(1), q_desired.data(2), q_desired.data(3), q_desired.data(4), q_desired.data(5), q_desired.data(6)}};
        //=================================================================================================================//
      }
      else if (mapping_type == "joint")
      {
        q_goal = Remote_joint;
      }
    }
    else // WHEN TELEOPERATION IS DISABLED (ONLY MASTER)
    {
      if (robot_side == "left")
      {
        // HAND
        q_goal = {{-1.4150384383549335, -1.4669791484078032, 1.2339445994193259, -2.087198725114789, 0.21780116665296545, 2.0476633873913017, 0.04162253842550769}};
      }
      else if (robot_side == "right")
      {
        // HAND
        q_goal = {{1.5695200081098795, -1.1363141751874957, -1.437303851966614, -1.8535655525757624, 0.14424657760385404, 1.9148994740146603, -0.1685920613352806}};
      }
      else
      {
        cout<<"PLEASE CHECK ROBOT SIDE"<<endl;
        rclcpp::shutdown();
      }
      
    }
    Map<const Matrix<double, 7, 1>> q_goal_eigen(q_goal.data());
    VectorXd q_footswitch_lock = q_goal_eigen; 
    MotionGenerator motion_generator(0.1, q_goal);
    robot.control(motion_generator);
    cout << "Finished moving to initial joint configuration." << endl;

    double time = 0.0;
    double stabilization_time = 3.0;

    std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
    {
      time += period.toSec();
      executor.spin_some();

      // Get state variables
      std::array<double, 49> mass_array = model.mass(robot_state);
      std::array<double, 7> coriolis_array = model.coriolis(robot_state);
      std::array<double, 7> gravity_array = model.gravity(robot_state);
      std::array<double, 7> gravity_tilted_array = model.gravity(robot_state, {tilted_g(0), tilted_g(1), tilted_g(2)});
      std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);
      std::array<double, 16> F_T_ft{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.0464, 1};
      std::array<double, 42> ft_jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state.q, F_T_ft, F_T_ft);
      std::array<double, 16> F_T_left_hand{1.0, 0.0, 0.0, 0.0, 0.0, -0.506, 0.862, 0.0, 0.0, -0.862, -0.506, 0.0, 0.0, -0.053, 0.171, 1.0};
      std::array<double, 16> F_T_right_hand{1.0, 0.0, 0.0, 0.0, 0.0, -0.506, -0.862, 0.0, 0.0, 0.862, -0.506, 0.0, 0.0, 0.053, 0.171, 1.0};
      std::array<double, 16> F_T_hand = (robot_side == "left")? F_T_left_hand : F_T_right_hand;
      std::array<double, 42> hand_jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state.q, F_T_hand, F_T_hand);

      // Convert to Eigen
      Map<const Matrix<double, 7, 7>> mass(mass_array.data());
      Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
      Map<const Matrix<double, 7, 1>> gravity(gravity_array.data());
      Map<const Matrix<double, 7, 1>> gravity_tilted(gravity_tilted_array.data());
      Map<const Matrix<double, 6, 7>> jacobian(jacobian_array.data());
      Map<const Matrix<double, 6, 7>> jacobian_ft(ft_jacobian_array.data());
      Map<const Matrix<double, 6, 7>> jacobian_hand(hand_jacobian_array.data());
      Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
      Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
      Map<const Matrix<double, 6, 1>> f_ext{robot_state.O_F_ext_hat_K.data()};
      Map<const Matrix<double, 7, 1>> tau_j(robot_state.tau_J.data());
      Map<const Matrix<double, 7, 1>> tau_jd(robot_state.tau_J_d.data());
      Affine3d T_BaseToEE(Matrix4d::Map(robot_state.O_T_EE.data()));

      // PUBLISH JOINTSTATE (FOR VISUALIZATION)
      jointstate.header.stamp = rclcpp::Clock{}.now();
      for (size_t i{0}; i < joint_names.size(); ++i)
      {
        jointstate.position[i] = robot_state.q[i];
        jointstate.velocity[i] = robot_state.dq[i];
        jointstate.effort[i] = robot_state.tau_J[i];
      }
      jointstate_pub->publish(jointstate);

      gravity_compensator.apply(ext_force, ext_torque, R_WorldToBase * T_BaseToEE.rotation(), ext_force_compensated, ext_torque_compensated);

      // ======================= BASELINE CONTROL INPUT ===========================
      Vector7d tau_cmd = coriolis - gravity + gravity_tilted;
      // ==========================================================================

      // ======================= INITIAL STABILIZATION PROCESS ===========================
      VectorXd K_vec(7), D_vec(7);
      K_vec << 3000.0, 3000.0, 2000.0, 2000.0, 1000.0, 1000.0, 500.0;
      D_vec << 50.0, 50.0, 30.0, 20.0, 10.0, 10.0, 3.0;
      if (time < stabilization_time)
      {
        VectorXd joint_error(7);
				joint_error = q_goal_eigen - q;
        MatrixXd K = (time / stabilization_time) * K_vec.asDiagonal();
        MatrixXd D = (time / stabilization_time) * D_vec.asDiagonal();
        tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);
      }
      // ======================= IF STABILIZATION IS FINISHED ===========================
      else
      {
        if (enable_teleoperation && (!RemotePose_updated || !Teleop_connected)) // IF TELEOPERATION IS ENABLED, BUT REMOTE POSE IS NOT UPDATED OR TELEOPERATION IS NOT CONNECTED
        {
          VectorXd joint_error(7);
          joint_error = q_goal_eigen - q;
          MatrixXd K = K_vec.asDiagonal();
          MatrixXd D = D_vec.asDiagonal();
          tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);
        }
        else // IF TELEOPERATION IS DISABLED OR TELEOPERATION IS ENABLED AND REMOTE POSE IS UPDATED AND TELEOPERATION IS CONNECTED
        {
          // // == FT SENSOR DELAY LOGGING ==
          // Vector6d human_force;
          // human_force << R_WorldToBase * T_BaseToEE.rotation() * ext_force_compensated, R_WorldToBase * T_BaseToEE.rotation() * ext_torque_compensated;

          // static std::ofstream csv_file;
          // static bool csv_initialized = false;
          // if (!csv_initialized) 
          // {
          //   csv_file.open("ftsensor.csv");
          //   csv_file << "time,force_x,force_y,force_z";              
          //   csv_file << std::endl;
          //   csv_initialized = true;
          // }
          // csv_file << time << ","
          //           << human_force(0) << ","
          //           << human_force(1) << ","
          //           << human_force(2) << std::endl;

          if (footswitch1 || footswitch2)
          {
            // - JOINT LIMIT AVOIDANCE ALGORITHM
            JointLimitAvoidance JLA(robot_side);
            VectorXd tau_jla = JLA.CalculateTorque(q, dq);
            tau_cmd += tau_jla;

            Affine3d T_PelvisToEE = T_PelvisToBase * T_BaseToEE * T_EEToPalm;

            Vector6d human_force;
            human_force << R_WorldToBase * T_BaseToEE.rotation() * ext_force_compensated, R_WorldToBase * T_BaseToEE.rotation() * ext_torque_compensated;

            Vector6d Vm_WorldFrame = Vector6d::Zero();
            static Affine3d T_PelvisToEE_before = T_PelvisToEE;
            double dt = 0.001;
            {
              Vm_WorldFrame << (T_PelvisToEE.translation() - T_PelvisToEE_before.translation()) / dt, Vector3d::Zero();
            }
            T_PelvisToEE_before = T_PelvisToEE;

            // {
            //   Vector6d Wrench_EEFrame, Wrench_BaseFrame;
            //   Wrench_EEFrame << ext_force_compensated, ext_torque_compensated;
            //   mafilt_wrench.push(Wrench_EEFrame);
            //   Wrench_BaseFrame << 1.0 * T_BaseToEE.rotation()*mafilt_wrench.getresult().head(3), 1.0 * T_BaseToEE.rotation()*mafilt_wrench.getresult().tail(3);
            //   tau_cmd += jacobian.transpose() * Wrench_BaseFrame;

            //   VectorXd tau_friction = 2 * Coulomb.cwiseProduct((VectorXd::Ones(7,1).cwiseQuotient(VectorXd::Ones(7,1) + (-20 * dq).array().exp().matrix()) - 0.5 * VectorXd::Ones(7,1))) + Viscous.cwiseProduct(dq);  
            //   tau_cmd += tau_friction;
            // }

            // // ACTUATOR DYNAMICS TDPA
            // {
            //   double wall_position = 0.4;
            //   Vector6d wall_force = Vector6d::Zero();
            //   double wall_stiffness = 20000.0;
            //   if (T_PelvisToEE.translation().z() < wall_position) {
            //       double penetration = wall_position - T_PelvisToEE.translation().z();
            //       wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);
            //   }

            //   // 2. TDPA 계산 (Z축만)
            //   double f_z_ADTDPA = tdpa_solver.Compute(wall_force(2), Vm_WorldFrame(2), dt);
              
            //   Vector6d wall_force_modified = wall_force;
            //   wall_force_modified(2) = f_z_ADTDPA;
              
            //   tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*wall_force_modified.head(3), Vector3d::Zero()).finished();

            //   static std::ofstream csv_file;
            //   static bool csv_initialized = false;
            //   if (!csv_initialized) 
            //   {
            //     csv_file.open("haptic_adtdpa.csv");
            //     csv_file << "time,pos,vel,wall_stiffness,wall_position,wall_force,human_force,wall_force_modified";              
            //     csv_file << std::endl;
            //     csv_initialized = true;
            //   }
            //   csv_file << time << ","
            //            << T_PelvisToEE.translation().z() << ","
            //            << Vm_WorldFrame(2) << ","
            //            << wall_stiffness << ","
            //            << wall_position << ","
            //            << wall_force(2) << ","
            //            << human_force(2) << ","
            //            << wall_force_modified(2) << std::endl;

            // }



            // NORMAL VIRTUAL WALL
            {
              double wall_position = 0.4;
              Vector6d wall_force = Vector6d::Zero();
              double wall_stiffness = 20000.0;
              if (T_PelvisToEE.translation().z() < wall_position) {
                  double penetration = wall_position - T_PelvisToEE.translation().z();
                  wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);
              }

              tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*wall_force.head(3), Vector3d::Zero()).finished();


              static std::ofstream csv_file;
              static bool csv_initialized = false;
              if (!csv_initialized) 
              {
                csv_file.open("haptic_nocontroller.csv");
                csv_file << "time,pos,vel,wall_stiffness,wall_position,wall_force,human_force";              
                csv_file << std::endl;
                csv_initialized = true;
              }
              csv_file << time << ","
                       << T_PelvisToEE.translation().z() << ","
                       << Vm_WorldFrame(2) << ","
                       << wall_stiffness << ","
                       << wall_position << ","
                       << wall_force(2) << ","
                       << human_force(2) << std::endl;
            }

            // // FH RESPONSE TEST
            // {
            //   static bool clutch2_active = false;
            //   static double clutch2_start_time = 0.0;
            //   static bool force_applied = false;
            //   static bool force_zeroed = false;
            //   Vector6d fh_force = Vector6d::Zero();

            //   if (footswitch2) {
            //     if (!clutch2_active) {
            //       clutch2_active = true;
            //       clutch2_start_time = time;
            //       force_applied = false;
            //       force_zeroed = false;
            //     }
            //     double elapsed = time - clutch2_start_time;
            //     if (elapsed >= 1.0 && elapsed < 3.0) {
            //       fh_force(2) = 20.0; // Apply 20N in z-direction
            //       force_applied = true;
            //     } else if (elapsed >= 3.0 && !force_zeroed) {
            //       fh_force.setZero();
            //       force_zeroed = true;
            //     }
            //     tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*fh_force.head(3), Vector3d::Zero()).finished();
            //   } else {
            //     clutch2_active = false;
            //     force_applied = false;
            //     force_zeroed = false;
            //   }

            //   static std::ofstream csv_file;
            //   static bool csv_initialized = false;
            //   if (!csv_initialized) 
            //   {
            //     csv_file.open("haptic_fhresponsetest.csv");
            //     csv_file << "time,pos,vel,wall_stiffness,wall_position,wall_force,human_force";              
            //     csv_file << std::endl;
            //     csv_initialized = true;
            //   }
            //   csv_file << time << ","
            //            << T_PelvisToEE.translation().z() << ","
            //            << Vm_WorldFrame(2) << ","
            //            << fh_force(2) << ","
            //            << human_force(2) << std::endl;
            
            // }

            // // VMFH PASSIVATION
            // {
            //   double wall_position = 0.4;
            //   double wall_stiffness = 20000.0;
            //   Vector6d wall_force = Vector6d::Zero();
            //   if (T_PelvisToEE.translation().z() < wall_position) {
            //       double penetration = wall_position - T_PelvisToEE.translation().z();
            //       wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);
            //   }
            //   Vector6d wall_force_modified = wall_force;

            //   static Vector6d HumanAppliedEnergy(Vector6d::Zero()), VEReleasingEnergy(Vector6d::Zero());
            //   {
            //     Vector6d VE_Power, Human_Power;
            //     VE_Power = Vm_WorldFrame.cwiseProduct(wall_force)*dt;
            //     if (VE_Power(2) > 0.0)
            //     {
            //       VEReleasingEnergy += VE_Power;
            //     }

            //     Human_Power = Vm_WorldFrame.cwiseProduct(human_force)*dt;
            //     if (wall_force(2) > 0.0) // ONLY WHEN THE ROBOT IS PUSHING THE WALL
            //     {
            //       if (Human_Power(2) > 0.0)
            //       {
            //         HumanAppliedEnergy += Human_Power;
            //       }
            //     }

            //     if (VEReleasingEnergy(2) > HumanAppliedEnergy(2))
            //     {
            //       double excess_energy = VEReleasingEnergy(2) - HumanAppliedEnergy(2);
            //       double alpha = excess_energy / (Vm_WorldFrame(2) * Vm_WorldFrame(2) * dt);
            //       wall_force_modified(2) -= alpha * Vm_WorldFrame(2);
            //       VEReleasingEnergy(2) -= alpha * Vm_WorldFrame(2) * Vm_WorldFrame(2) * dt;
            //     }
            //   }
            //   tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*wall_force_modified.head(3), Vector3d::Zero()).finished();

            //   static std::ofstream csv_file;
            //   static bool csv_initialized = false;
            //   if (!csv_initialized) 
            //   {
            //     csv_file.open("haptic_vmfhpassivation.csv");
            //     csv_file << "time,pos,vel,wall_stiffness,wall_position,wall_force,human_force,wall_force_modified,HumanAppliedEnergy,VEReleasingEnergy";                
            //     csv_file << std::endl;
            //     csv_initialized = true;
            //   }
            //   csv_file << time << ","
            //            << T_PelvisToEE.translation().z() << ","
            //            << Vm_WorldFrame(2) << ","
            //            << wall_stiffness << ","
            //            << wall_position << ","
            //            << wall_force(2) << ","
            //            << human_force(2) << ","
            //            << wall_force_modified(2) << ","
            //            << HumanAppliedEnergy(2) << ","
            //            << VEReleasingEnergy(2) << std::endl;
            // }

            // // VMFE PASSIVATION
            // {
            //   double wall_position = 0.4;
            //   double wall_stiffness = 10000.0;
            //   Vector6d wall_force = Vector6d::Zero();
            //   if (T_PelvisToEE.translation().z() < wall_position) {
            //       double penetration = wall_position - T_PelvisToEE.translation().z();
            //       wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);
            //   }
            //   static Vector6d wall_force_previous = wall_force;
            //   Vector6d wall_force_modified = wall_force;

            //   static Vector6d VEPressingEnergy(Vector6d::Zero()), VEReleasingEnergy(Vector6d::Zero());
            //   {
            //     Vector6d VE_Power;
            //     VE_Power = Vm_WorldFrame.cwiseProduct(wall_force_previous)*dt;
            //     if (VE_Power(2) < 0.0)
            //     {
            //       VEPressingEnergy -= VE_Power;
            //     }
            //     else if (VE_Power(2) > 0.0)
            //     {
            //       VEReleasingEnergy += VE_Power;
            //     }
            //     if (VEReleasingEnergy(2) > VEPressingEnergy(2))
            //     {
            //       double excess_energy = VEReleasingEnergy(2) - VEPressingEnergy(2);
            //       double alpha = excess_energy / (Vm_WorldFrame(2) * Vm_WorldFrame(2) * dt);
            //       wall_force_modified(2) -= alpha * Vm_WorldFrame(2);
            //       VEReleasingEnergy(2) -= alpha * Vm_WorldFrame(2) * Vm_WorldFrame(2) * dt;
            //     }
            //   }
            //   tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*wall_force_modified.head(3), Vector3d::Zero()).finished();

            //   static std::ofstream csv_file;
            //   static bool csv_initialized = false;
            //   if (!csv_initialized) 
            //   {
            //     csv_file.open("haptic_vmfepassivation.csv");
            //     csv_file << "time,pos,vel,wall_stiffness,wall_position,wall_force,human_force,wall_force_modified,VEPressingEnergy,VEReleasingEnergy";                
            //     csv_file << std::endl;
            //     csv_initialized = true;
            //   }
            //   csv_file << time << ","
            //            << T_PelvisToEE.translation().z() << ","
            // << Vm_WorldFrame(2) << ","
            //            << wall_stiffness << ","
            //            << wall_position << ","
            //            << wall_force(2) << ","
            //            << human_force(2) << ","
            //            << wall_force_modified(2) << ","
            //            << VEPressingEnergy(2) << ","
            //            << VEReleasingEnergy(2) << std::endl;

            //   wall_force_previous = wall_force;
            // }

            // // VMFH DAMPING PASSIVATION
            // {
            //   double wall_position = 0.4;
            //   double wall_stiffness = 10000.0;
            //   Vector6d wall_force = Vector6d::Zero();
            //   if (T_PelvisToEE.translation().z() < wall_position) {
            //       double penetration = wall_position - T_PelvisToEE.translation().z();
            //       wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);
            //   }
            //   Vector6d wall_force_modified = wall_force;

            //   static Vector6d HumanAppliedEnergy(Vector6d::Zero()), HumanReceivedEnergy(Vector6d::Zero());
            //   Vector6d Human_Power = Vm_WorldFrame.cwiseProduct(human_force)*dt;
            //   if (wall_force(2) > 0.0) // ONLY WHEN THE ROBOT IS PUSHING THE WALL
            //   {
            //     if (Human_Power(2) > 0.0)
            //     {
            //       HumanAppliedEnergy += Human_Power;
            //     }
            //     else if (Human_Power(2) < 0.0)
            //     {
            //       HumanReceivedEnergy -= Human_Power;
            //     }
            //   }
            //   if (HumanReceivedEnergy(2) > HumanAppliedEnergy(2))
            //   {
            //     double excess_energy = HumanReceivedEnergy(2) - HumanAppliedEnergy(2);
            //     double alpha = excess_energy / (Vm_WorldFrame(2) * Vm_WorldFrame(2) * dt);
            //     wall_force_modified(2) -= alpha * Vm_WorldFrame(2);
            //     HumanReceivedEnergy(2) -= alpha * Vm_WorldFrame(2) * Vm_WorldFrame(2) * dt;
            //   }
            //   tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*wall_force_modified.head(3), Vector3d::Zero()).finished();

            //   static std::ofstream csv_file;
            //   static bool csv_initialized = false;
            //   if (!csv_initialized) 
            //   {
            //     csv_file.open("haptic_vmfhdampingpassivation.csv");
            //     csv_file << "time,pos,vel,wall_stiffness,wall_position,wall_force,human_force,wall_force_modified,HumanAppliedEnergy,HumanReceivedEnergy";                
            //     csv_file << std::endl;
            //     csv_initialized = true;
            //   }
            //   csv_file << time << ","
            //             << T_PelvisToEE.translation().z() << ","
            //             << Vm_WorldFrame(2) << ","
            //             << wall_stiffness << ","
            //             << wall_position << ","
            //             << wall_force(2) << ","
            //             << human_force(2) << ","
            //             << wall_force_modified(2) << ","
            //             << HumanAppliedEnergy(2) << ","
            //             << HumanReceivedEnergy(2) << std::endl;

            // }

            // // RELEASE FE ZEROING
            // {
            //   double wall_position = 0.4;
            //   double wall_stiffness = 20000.0;
            //   Vector6d wall_force = Vector6d::Zero();
            //   if (T_PelvisToEE.translation().z() < wall_position) {
            //       double penetration = wall_position - T_PelvisToEE.translation().z();
            //       wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);
            //   }
            //   static Vector6d wall_force_previous = wall_force;
            //   Vector6d wall_force_modified = wall_force;

            //   static Vector6d VEPressingEnergy(Vector6d::Zero()), VEReleasingEnergy(Vector6d::Zero());
            //   {
            //     Vector6d VE_Power;
            //     VE_Power = Vm_WorldFrame.cwiseProduct(wall_force_previous)*dt;
            //     if (VE_Power(2) < 0.0)
            //     {
            //       VEPressingEnergy -= VE_Power;
            //     }
            //     else if (VE_Power(2) > 0.0)
            //     {
            //       VEReleasingEnergy += VE_Power;
            //     }
            //     if (VEReleasingEnergy(2) > 0)
            //     {
            //       VEReleasingEnergy(2) = 0.0;
            //       wall_force_modified(2) = 0.0;
            //     }
            //   }
            //   tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*wall_force_modified.head(3), Vector3d::Zero()).finished();

            //   static std::ofstream csv_file;
            //   static bool csv_initialized = false;
            //   if (!csv_initialized) 
            //   {
            //     csv_file.open("haptic_releasefezero.csv");
            //     csv_file << "time,pos,vel,wall_stiffness,wall_position,wall_force,human_force,wall_force_modified";                
            //     csv_file << std::endl;
            //     csv_initialized = true;
            //   }
            //   csv_file << time << ","
            //            << T_PelvisToEE.translation().z() << ","
            //            << Vm_WorldFrame(2) << ","
            //            << wall_stiffness << ","
            //            << wall_position << ","
            //            << wall_force(2) << ","
            //            << human_force(2) << ","
            //            << wall_force_modified(2) << std::endl;

            //   wall_force_previous = wall_force;
            // }

            
            
            // // RELEASING-TIME SSI
            // {
            //   static Vector6d Vm_WorldFrame = Vector6d::Zero();
            //   static Affine3d T_PelvisToEE_before = T_PelvisToEE;
            //   double dt = 0.001;
            //   {
            //     Vm_WorldFrame << (T_PelvisToEE.translation() - T_PelvisToEE_before.translation()) / dt, Vector3d::Zero();
            //   }
            //   T_PelvisToEE_before = T_PelvisToEE;

            //   double wall_position = 0.4;
            //   Vector6d wall_force = Vector6d::Zero();
            //   static int press_count = 0;
            //   static int release_count = 0;
            //   static bool was_pressing = false;
            //   if (T_PelvisToEE.translation().z() < wall_position) 
            //   {
            //     double wall_stiffness = 10000.0;
            //     double wall_release_stiffness = 1000.0;
            //     double penetration = wall_position - T_PelvisToEE.translation().z();

            //     // Determine phase
            //     if (Vm_WorldFrame(2) < 0.0) { // Pressing phase
            //       if (!was_pressing) {
            //         press_count++;
            //         was_pressing = true;
            //       }
            //       wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);
            //     } else { // Releasing phase
            //       if (was_pressing) {
            //         release_count++;
            //         was_pressing = false;
            //       }
            //       // Example: stiffness decreases with each release, but not below a minimum
            //       double adaptive_release_stiffness = std::min(wall_release_stiffness * release_count, wall_stiffness);
            //       wall_force = Vector6d(0, 0, adaptive_release_stiffness * penetration, 0, 0, 0);
            //     }
                
            //     // wall_force = Vector6d(0, 0, wall_stiffness * penetration, 0, 0, 0);

            //   }
            //   else
            //   {
            //     press_count = 0;
            //     release_count = 0;
            //     was_pressing = false;
            //   }

              

            //   tau_cmd += jacobian_hand.transpose() * (Vector6d() << R_WorldToBase.inverse()*wall_force.head(3), Vector3d::Zero()).finished();
            // }
            
  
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
        ext_ft_world <<  R_WorldToBase * T_BaseToEE.rotation() * ext_force_compensated, R_WorldToBase * T_BaseToEE.rotation() * ext_torque_compensated;
        state.wrench = Vector6dToWrench(ext_ft_world);
        state.q = robot_state.q;
        state.dq = robot_state.dq;
        Vector6d Wrench_inertia_comp_world;
        Wrench_inertia_comp_world << ic_force_scale * T_PelvisToBase.rotation() * T_BaseToEE.rotation()*mafilt_wrench.getresult().head(3), ic_torque_scale * T_PelvisToBase.rotation() * T_BaseToEE.rotation()*mafilt_wrench.getresult().tail(3);
        // Wrench_inertia_comp_world.setZero();
        state.tdpa.fic = Vector6dToWrench(Wrench_inertia_comp_world);
        // state.tau = 
        teleopstate_pub->publish(state);
      }
      std::array<double, 7> tau_cmd_array{};
      VectorXd::Map(&tau_cmd_array[0], 7) = tau_cmd;

      std::array<double, 7> tau_d_rate_limited = franka::limitRate(franka::kMaxTorqueRate, tau_cmd_array, robot_state.tau_J_d);

      return tau_cmd_array;
    };
    robot.control(torque_impedance_control_callback, true, franka::kMaxCutoffFrequency);
  }
  catch (const franka::Exception &ex) 
  {
    cout << ex.what() << endl;
  } 

  rclcpp::shutdown();
  return 0;
}

