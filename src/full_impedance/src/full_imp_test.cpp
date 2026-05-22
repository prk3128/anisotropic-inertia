/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		zero_g_panda_driver.cpp
 \author	Seongsu Park
 \date		MAR 17, 2026
 *********************************************************************/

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

// Define fixed-size types for Franka (6x7 Jacobian)
using Matrix6x7d = Eigen::Matrix<double, 6, 7>;
using Matrix6x6d = Eigen::Matrix<double, 6, 6>;
using Matrix7x6d = Eigen::Matrix<double, 7, 6>;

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
#include "AdmittanceController.h"

using namespace std;
using namespace Eigen;

FILE* pfile;

inline Matrix7x6d CalculateDLSInverse(const Matrix6x7d& J, double lambda = 0.05) {
    // 1. Compute J * J^T (Result is 6x6 symmetric)
    Matrix6x6d JJT = J * J.transpose();

    // 2. Add Damping (lambda^2 * Identity)
    // This makes the matrix invertible even at singularities
    double damping_sq = lambda * lambda;
    for (int i = 0; i < 6; ++i) {
        JJT(i, i) += damping_sq;
    }

    // 3. Solve (JJT + damp)*X = J using LLT (Cholesky Decomposition)
    // This is much faster than .inverse() and numerically stable for symmetric positive-definite matrices
    // We want J^T * (...) so we solve for the term in the parenthesis first
    // Actually, efficiency tip: (A)^-1 * B is solved as A.solve(B)
    
    // We want: J_inv = J^T * (JJT)^-1
    // Transpose logic: (JJT)^-1 * J  <-- wait, dimensions don't match for simple solve.
    
    // Correct formulation for code efficiency: 
    // Solve (JJT) * X = J  --> X = (JJT)^-1 * J
    // Then J_inv = X^T
    
    // However, it is often cheaper to solve for the 6x6 inverse explicitly if we need the matrix object,
    // OR just solve linear systems if we only need J_inv * vector.
    
    // If you explicitly need the matrix J_inv:
    return J.transpose() * JJT.llt().solve(Matrix6x6d::Identity());
}

class TaskSpaceBiasCalculator {
public:
    TaskSpaceBiasCalculator() : is_initialized_(false) {}

    /**
     * Calculates J_dot * q_dot (Task Space Bias Acceleration)
     * Output order: [Linear_Acceleration (3x1); Angular_Acceleration (3x1)]
     */
    Eigen::Matrix<double, 6, 1> update(const franka::Model& model, 
                                       const franka::RobotState& state) {
        
        // 1. Get current Jacobian (O_J_EE) - Expressed in Base Frame
        // Note: libfranka returns a 42-element array (column-major). 
        // Rows 0-2: Linear, Rows 3-5: Angular (Standard Franka convention)
        // std::array<double, 42> J_array = model.zeroJacobian(franka::Frame::kFlange, state);
        std::array<double, 16> F_T_ft{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.0464, 1};
        std::array<double, 42> J_array = model.zeroJacobian(franka::Frame::kEndEffector, state.q, F_T_ft, F_T_ft);
        
        // Map to Eigen (6x7)
        Eigen::Map<const Eigen::Matrix<double, 6, 7>> J_curr(J_array.data());

        // 2. Handle first iteration (accel is 0 if we have no history)
        if (!is_initialized_) {
            J_prev_ = J_curr;
            is_initialized_ = true;
            return Eigen::Matrix<double, 6, 1>::Zero();
        }

        // 3. Numerical Differentiation: J_dot approx (J_curr - J_prev) / dt
        // Franka control loops are strictly 1kHz (0.001s)
        double dt = 0.001; 
        Eigen::Matrix<double, 6, 7> J_dot = (J_curr - J_prev_) / dt;

        // 4. Calculate Bias: a_bias = J_dot * q_dot
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq(state.dq.data());
        Eigen::Matrix<double, 6, 1> J_dot_q_dot = J_dot * dq;

        // 5. Update history
        J_prev_ = J_curr;

        return J_dot_q_dot;
    }

private:
    bool is_initialized_;
    Eigen::Matrix<double, 6, 7> J_prev_;
};

bool ft_ready{false};
Vector3d ext_force{0,0,0}, ext_torque{0,0,0};
Vector3d ext_force_compensated{0,0,0}, ext_torque_compensated{0,0,0};
void callback_wrench(const geometry_msgs::msg::WrenchStamped::ConstPtr msg) 
{
  ft_ready = true;
  ext_force << msg->wrench.force.x, msg->wrench.force.y, msg->wrench.force.z;
  ext_torque << msg->wrench.torque.x, msg->wrench.torque.y, msg->wrench.torque.z;
}

geometry_msgs::msg::Pose RemotePose_Pelvis_pose;
Eigen::Affine3d RemotePose_Pelvis;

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

  // rclcpp::executors::MultiThreadedExecutor executor;
  // executor.add_node(node);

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

  // double Load_mass = get_safe_param<double>(node, "Load_mass", 0.6474);
  // double Load_CoM_x = get_safe_param<double>(node, "Load_CoM_x", 0.0);
  // double Load_CoM_y = get_safe_param<double>(node, "Load_CoM_y", 0.0048964);
  // double Load_CoM_z = get_safe_param<double>(node, "Load_CoM_z", 0.0413412);
  double Load_mass = get_safe_param<double>(node, "m_load", 0.6474);
  double Load_CoM_x = get_safe_param<double>(node, "EE_x_Cload_x", 0.0);
  double Load_CoM_y = get_safe_param<double>(node, "EE_x_Cload_y", 0.0048964);
  double Load_CoM_z = get_safe_param<double>(node, "EE_x_Cload_z", 0.0413412);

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

  double position_coupling_p = get_safe_param<double>(node, "position_coudpling_p", 1000.0);
  double position_coupling_d = get_safe_param<double>(node, "position_coupling_d", 100.0);
  double rotation_coupling_p = get_safe_param<double>(node, "rotation_coupling_p", 2.0);
  double rotation_coupling_d = get_safe_param<double>(node, "rotation_coupling_d", 1.0);

  GravityCompensator gravity_compensator(gravity_earth, m_load, force_offset, torque_offset, EE_x_Cload);
  MovingAverageFilter mafilt_wrench(6, 0.98);
  // MovingAverageFilter mafilt_wrench(6, 1);
  MovingAverageFilter mafilt_feedbackwrench(6, 0.98);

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

  // SUBSCRIBER AND PUBLISHER
  auto ft_sub = node->create_subscription<geometry_msgs::msg::WrenchStamped>("netft_data", rclcpp::SensorDataQoS(), callback_wrench);
  auto footswitch1_sub = node->create_subscription<std_msgs::msg::Bool>("/footswitch1", rclcpp::SensorDataQoS(), callback_footswitch1);
  auto footswitch2_sub = node->create_subscription<std_msgs::msg::Bool>("/footswitch2", rclcpp::SensorDataQoS(), callback_footswitch2);
  auto footswitch3_sub = node->create_subscription<std_msgs::msg::Bool>("/footswitch3", rclcpp::SensorDataQoS(), callback_footswitch3);
  // auto remotestate_sub = node->create_subscription<iris_teleop::msg::TeleopState>("Teleop_Remote", rclcpp::SensorDataQoS(), callback_Teleop_Remote);
  auto teleopstate_pub = node->create_publisher<iris_teleop::msg::TeleopState>("Teleop_Local", rclcpp::SensorDataQoS());
  auto jointstate_pub = node->create_publisher<sensor_msgs::msg::JointState>("/operatorstation/joint_states", rclcpp::SensorDataQoS());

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
    // Eigen::Vector3d 
    robot.setLoad(Load_mass+0.7, {Load_CoM_x, Load_CoM_y, Load_CoM_z}, {0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001});
    robot.setEE({{1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1}});

    std::array<double, 7> q_goal; // JOINT GOAL POSITION FOR INITIALIZATION
    // q_goal = {{0.018822042404953367, -0.20294321437633855, -0.028148480185997526, -1.7588073024899529, -0.053334423316849594, 1.664821518977483, -0.2118890734644006}};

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
      cout << "PLEASE CHECK ROBOT SIDE" << endl;
      rclcpp::shutdown();
    }
    
    Map<const Matrix<double, 7, 1>> q_goal_eigen(q_goal.data());
    VectorXd q_footswitch_lock = q_goal_eigen; 
    MotionGenerator motion_generator(0.1, q_goal);
    robot.control(motion_generator);
    cout << "Finished moving to initial joint configuration." << endl;

    // Average Measured Wrench Bias Calculation
    Vector3d force_filtered_compensated{0, 0, 0}, torque_filtered_compensated{0, 0, 0};
    Vector6d measured_force_wrench_bias(6);
    measured_force_wrench_bias.setZero();
    
    Affine3d initial_transform_(Matrix4d::Map(initial_state.O_T_EE.data()));
    Vector3d initial_position_(initial_transform_.translation());
    Quaterniond initial_orientation_(initial_transform_.linear());
    const Matrix3d rot = initial_orientation_.toRotationMatrix();

    double control_period = 500.0; // Unit: [Hz]
    // In ROS 2, rclcpp::Rate needs the node's clock or a duration
    rclcpp::Rate loop_rate(control_period);

    // while (measured_force_wrench_bias == VectorXd::Zero(6) && rclcpp::ok()) {
    //     measured_force_wrench_bias.setZero();
        
    //     for (int i = 0; i < 1000; i++) {
    //         if (!rclcpp::ok()) break;

    //         std::cout << "loop: " << i + 1 << std::endl;

    //         // Process callbacks to update 'measured_force_wrench' data
    //         rclcpp::spin_some(node->get_node_base_interface());

    //         gravity_compensator.apply(ext_force, ext_torque, R_WorldToBase * initial_transform_.rotation(), ext_force_compensated, ext_torque_compensated);
            
    //         measured_force_wrench_bias.head(3) += ext_force_compensated;
    //         measured_force_wrench_bias.tail(3) += ext_torque_compensated;
            

    //         loop_rate.sleep();
    //     }

    //     measured_force_wrench_bias /= 1000.0;
        
    //     std::cout << "Bias Calculated: [" << measured_force_wrench_bias.transpose() << "]" << std::endl;
    //     std::cout << "========================" << std::endl;
    // }

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);

    double time = 0.0;
    double stabilization_time = 3.0;

    // ADM Setting
    TaskSpaceBiasCalculator task_space_bias;
    initial_state = robot.readOnce();
    Affine3d initial_transform(Matrix4d::Map(initial_state.O_T_EE.data()));
    Vector3d initial_position(initial_transform.translation());
    Quaterniond initial_orientation(initial_transform.linear());

    Vector6d Md_vec{1,1,1,0.8,0.8,0.8};
    Vector6d Bd_vec{3,3,3,0.6,0.6,0.6};
    Vector6d Kd_vec{0,0,0,0,0,0};
    Matrix3d I_com = Vector3d(0.0, 0.0, 0.0).asDiagonal();
    double dt = 0.001;

    CartesianAdmittanceModel ISOTROPIC_ADM;
    ISOTROPIC_ADM.SetParam(Md_vec.asDiagonal(), Bd_vec.asDiagonal(), Kd_vec.asDiagonal(), dt);
    ISOTROPIC_ADM.SetInitialPose(initial_transform); // Assuming T_WorldToBase is identity, otherwise need to consider the transformation from World to Base

    // pfile = fopen("/home/iris/Work/seongsu/anisotropic-inertia/exp_data/exp_data.dat", "w");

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
      std::array<double, 16> F_T_hand{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.15, 1};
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

      ext_force_compensated -= measured_force_wrench_bias.head(3);
      ext_torque_compensated -= measured_force_wrench_bias.tail(3);

      Vector6d ext_ft_compensated;
      ext_ft_compensated << ext_force_compensated, ext_torque_compensated;
      // mafilt_wrench.push(ext_ft_compensated);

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
        auto state = iris_teleop::msg::TeleopState();
        state.header.stamp = rclcpp::Clock{}.now();
        state.pose = Affine3dToPose(T_PelvisToBase * T_BaseToEE * T_EEToPalm);
        state.clutch1.data = footswitch1; 
        state.clutch2.data = footswitch2; 
        state.clutch3.data = footswitch3; 
        Vector6d ext_ft_world;
        ext_ft_world <<  R_WorldToBase * T_BaseToEE.rotation() * ext_force_compensated, R_WorldToBase * T_BaseToEE.rotation() * ext_torque_compensated;

        // Vector6d ext_ft = Vector6d::Zero();
        // ext_ft <<  T_BaseToEE.rotation()*ext_force_compensated, T_BaseToEE.rotation()*ext_torque_compensated;
        // mafilt_wrench.push(ext_ft);
        // ext_ft_world = mafilt_wrench.getresult();
        state.wrench = Vector6dToWrench(ext_ft_world);
        state.q = robot_state.q;
        state.dq = robot_state.dq;
        // state.tau = 
        teleopstate_pub->publish(state);

        // if(ft_ready)
        // {
        //   std::cout << "Time (sec): " << time << std::endl;
        //   std::cout << "External Wrench (World Frame): " << ext_ft_world.transpose() << std::endl;
        // }
        
        if (footswitch1)
        {
          if(ft_ready) // Cartesian Full Impedance Control with SVD-based Pseudo-Inverse
          { 

            // This SVD is still heavy, but safer now. 
            // Ideally, switch to Damped Least Squares (J^T * (JJ^T + lambda*I)^-1) for speed if SVD is too slow.
            Eigen::Matrix<double, 7, 6> J_inv = CalculateDLSInverse(jacobian_ft, 0.0001); 
            
            // Eigen::Matrix<double, 6, 6> Lambda = J_inv.transpose() * mass * J_inv; 
            Eigen::Matrix<double, 6, 6> Lambda = (jacobian_ft * mass.inverse() * jacobian_ft.transpose()).inverse(); 
            auto bias_accel = task_space_bias.update(model, robot_state);

            // auto Md_world = ISOTROPIC_ADM.GetInertiaDesiredInWorld(T_BaseToEE);
            // auto Bd_world = ISOTROPIC_ADM.GetDampingDesiredInWorld(T_BaseToEE);

            Vector6d A_vec{2,2,2,0.05,0.05,0.05};
            Vector6d B_vec{2,2,2,0.1,0.1,0.1};

            Eigen::Matrix<double, 6, 6> Md_world = A_vec.asDiagonal(); 
            Eigen::Matrix<double, 6, 6> Bd_world = B_vec.asDiagonal();

            Matrix6d T_ = Matrix6d::Zero();
            T_.topLeftCorner(3,3) = T_BaseToEE.rotation();
            T_.bottomRightCorner(3,3) = T_BaseToEE.rotation();
            Md_world = T_ * Md_world * T_.transpose();

            Vector6d ext_ft = Vector6d::Zero();
            ext_ft <<  T_BaseToEE.rotation()*ext_force_compensated, T_BaseToEE.rotation()*ext_torque_compensated;
            mafilt_wrench.push(ext_ft);
            
            Vector6d F_ext = mafilt_wrench.getresult();
            // Vector6d F_ext = ext_ft;
            
            Vector6d V_world = jacobian_ft * dq;

            // F_ext.tail(3).setZero();
            // V_world.tail(3).setZero();
            Vector6d Fc = Lambda *(bias_accel +  Md_world.inverse() * (F_ext - Bd_world * V_world) );
            // Vector6d Fc = Lambda *(Md_world.inverse() * (F_ext - Bd_world * V_world) );
            // Fc.tail(3).setZero(); // ONLY FEEL FORCES, NOT TORQUES (FOR SAFETY)
            
            Vector7d impedance_control = jacobian_ft.transpose() * (Fc - 1.0*F_ext);
            // Vector7d impedance_control = jacobian_ft.transpose() * F_ext;
            std::cout << "External Force/Torque (World Frame): "<< std::endl << F_ext.transpose() << std::endl;
            std::cout << "Control Force/Torque (World Frame): "<< std::endl << Fc.transpose() << std::endl;
            std::cout << "Admittance Acceleration (World Frame): "<< std::endl << (F_ext - Bd_world * V_world).transpose() << std::endl;
            std::cout << "Inertia Desired Inv (World Frame): "<< std::endl << Md_world.inverse() << std::endl;
            std::cout << "Inertia Robot (World Frame): "<< std::endl << Lambda << std::endl;
            std::cout << "J dot x q dot (World Frame): "<< std::endl << bias_accel << std::endl;
            std::cout << "Inertia Shaped (World Frame): "<< std::endl << Lambda*Md_world.inverse() << std::endl;
            tau_cmd += 1.0*impedance_control;

            auto J_T_inv = Lambda * jacobian_ft * mass.inverse();
            auto null_proj = MatrixXd::Identity(7,7) - jacobian_ft.transpose() * J_T_inv;
            // Vector7d tau_null = null_proj * (-5.0*dq);

            // Vector6d ext_ft = Vector6d::Zero();
            // const double ic_force_scale{2.0}, ic_torque_scale{3.0}; 
            // ext_ft << ic_force_scale * T_BaseToEE.rotation()*ext_force_compensated, ic_torque_scale * T_BaseToEE.rotation()*ext_torque_compensated;
            // mafilt_wrench.push(ext_ft);
            // tau_cmd += jacobian_ft.transpose() * mafilt_wrench.getresult();
          }
          
          if (ft_ready && enable_inertia_comp)
          {
            // Vector6d ext_ft = Vector6d::Zero();
            // const double ic_force_scale{0.5}, ic_torque_scale{0.5}; 
            // ext_ft << ic_force_scale * T_BaseToEE.rotation()*ext_force_compensated, ic_torque_scale * T_BaseToEE.rotation()*ext_torque_compensated;
            // // mafilt_wrench.push(ext_ft);
            // // tau_cmd += jacobian_ft.transpose() * mafilt_wrench.getresult();
          }
          if (enable_friction_comp)
          {
            // VectorXd tau_friction = 2 * Coulomb.cwiseProduct((VectorXd::Ones(7,1).cwiseQuotient(VectorXd::Ones(7,1) + (-20 * dq).array().exp().matrix()) - 0.5 * VectorXd::Ones(7,1))) + Viscous.cwiseProduct(dq);  
            // tau_cmd += tau_friction;
          }

          // - JOINT LIMIT AVOIDANCE ALGORITHM
          JointLimitAvoidance JLA(robot_side);
          VectorXd tau_jla = JLA.CalculateTorque(q, dq);
          tau_cmd += tau_jla;

          q_footswitch_lock = q;

          // fprintf(pfile,"%f\t, %f\t,%f\t,%f\t,%f\t,%f\t,%f\t,%f\t, %f\t,%f\t,%f\t,%f\t,%f\t,%f\t,%f\t, %f\t,%f\t,%f\t,%f\t,%f\t,%f\t, %f\t,%f\t,%f\t,%f\t,%f\t,%f\n",
          //         time, 
          //         current_position(0), current_position(1), current_position(2), current_orientation.w(), current_orientation.x(), current_orientation.y(), current_orientation.z(),
          //         desired_position(0), desired_position(1), desired_position(2), desired_orientation.w(), desired_orientation.x(), desired_orientation.y(), desired_orientation.z(),
          //         ext_ft_world(0), ext_ft_world(1), ext_ft_world(2), ext_ft_world(3), ext_ft_world(4), ext_ft_world(5), 
          //         current_twist(0), current_twist(1), current_twist(2), current_twist(3), current_twist(4), current_twist(5));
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
      std::array<double, 7> tau_cmd_array{};
      VectorXd::Map(&tau_cmd_array[0], 7) = tau_cmd;

      std::array<double, 7> tau_d_rate_limited = franka::limitRate(franka::kMaxTorqueRate, tau_cmd_array, robot_state.tau_J_d);

      return tau_d_rate_limited;
    };

    robot.control(torque_impedance_control_callback, true, franka::kMaxCutoffFrequency);
  }
  catch (const franka::Exception &ex) 
  {
    cout << ex.what() << endl;
  } 
  // fclose(pfile);
  rclcpp::shutdown();
  return 0;
}

