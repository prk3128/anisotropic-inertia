/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		panda_driver.cpp
 \author	Joong-Ku Lee
 \date		JAN 30, 2024
 *********************************************************************/

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <unsupported/Eigen/MatrixFunctions>
typedef Eigen::Matrix<double, 6, 1> Vector6d;
typedef Eigen::Matrix<double, 7, 1> Vector7d;
#include <tf2_eigen/tf2_eigen.h>

// FRANKA
#include <franka/robot.h>
#include <franka/robot_state.h>
#include <franka/model.h>
#include <franka/exception.h>
#include <franka/rate_limiting.h>
#include <franka/gripper.h>

// ROS
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float64.hpp"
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

// CUSTOM
#include "examples_common.h"
#include "GravityCompensator.h"
#include "iris_mathlib.h"
#include "JointLimitAvoidance.h"
using namespace std;
using namespace Eigen;
#include <thread>
#include <mutex>
#include <atomic>
#include <fstream>
#include <csignal>
#include "MovingAverageFilter.h"

// ================= 로깅 및 예외 처리용 전역 변수 =================
std::atomic_bool panda_shutdown_requested{false};
FILE *pfile;

struct LogData {
    std::array<double, 7> q_desired, q, dq, dq_error; 
    std::array<double, 7> mass_uvi, mass_diag_uvi;
    std::array<double, 7> ddq_error_filt, ddq_error_raw;
    std::array<double, 7> f_hard, f_smooth, f_uvi_only, f_ruvi_only, tau_cmd, tau_dob;
};

std::vector<LogData> log_buffer;
// ===============================================================

bool ft_ready{false};
Vector3d ext_force{0,0,0}, ext_torque{0,0,0};
Vector3d ext_force_compensated{0,0,0}, ext_torque_compensated{0,0,0};
void callback_wrench(const geometry_msgs::msg::WrenchStamped::ConstPtr msg) 
{
  ft_ready = true;
  ext_force << msg->wrench.force.x, msg->wrench.force.y, msg->wrench.force.z;
  ext_torque << msg->wrench.torque.x, msg->wrench.torque.y, msg->wrench.torque.z;
}

Vector6d LocalWrench_Pelvis;
Affine3d RemotePose_Desired_Pelvis;
std::array<double, 7> Local_joint;
bool Teleop_connected{false};
Vector6d Vm_, Fh_;
Vector6d RemoteVel_Desired_Pelvis;
void callback_Teleop_RemoteDesired(const iris_teleop::msg::TeleopState::ConstPtr msg)
{
  LocalWrench_Pelvis = WrenchToVector6d(msg->wrench);
  RemotePose_Desired_Pelvis = PoseToAffine3d(msg->pose);
  RemoteVel_Desired_Pelvis = TwistToVector6d(msg->twist);
  Local_joint = msg->q;
  Teleop_connected = true;
  Vm_ = TwistToVector6d(msg->tdpa.vm);
  Fh_ = WrenchToVector6d(msg->tdpa.fh);
}

void shutdown_gracefully(int signal) 
{
    panda_shutdown_requested = true;
    if (rclcpp::ok()) {
        rclcpp::shutdown();
    }
}


int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("remote_panda_driver");

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);

  signal(SIGINT, shutdown_gracefully);

  string robot_ip = get_safe_param<string>(node, "robot_ip", "172.16.0.41");
  string robot_place = get_safe_param<string>(node, "robot_place", "remote");
  string robot_side = get_safe_param<string>(node, "robot_side", "left");

  std::vector<std::string> joint_names = get_safe_param<std::vector<std::string>>(node, "joint_names", {"remote_left_joint1", "remote_left_joint2", "remote_left_joint3", "remote_left_joint4", "remote_left_joint5", "remote_left_joint6", "remote_left_joint7"});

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

  std::vector<double> vec_Cart_Pos_Stiffness = get_safe_param<std::vector<double>>(node, "Cart_Pos_Stiffness", std::vector<double>{1000.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 1000.0});
  Matrix3d Cart_Pos_Stiffness(vec_Cart_Pos_Stiffness.data());
  std::vector<double> vec_Cart_Pos_Damping = get_safe_param<std::vector<double>>(node, "Cart_Pos_Damping", std::vector<double>{10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0});
  Matrix3d Cart_Pos_Damping(vec_Cart_Pos_Damping.data());
  std::vector<double> vec_Cart_Rot_Stiffness = get_safe_param<std::vector<double>>(node, "Cart_Rot_Stiffness", std::vector<double>{70.0, 0.0, 0.0, 0.0, 70.0, 0.0, 0.0, 0.0, 70.0});
  Matrix3d Cart_Rot_Stiffness(vec_Cart_Rot_Stiffness.data());
  std::vector<double> vec_Cart_Rot_Damping = get_safe_param<std::vector<double>>(node, "Cart_Rot_Damping", std::vector<double>{7.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 7.0});
  Matrix3d Cart_Rot_Damping(vec_Cart_Rot_Damping.data());

  std::vector<double> vec_Joint_Stiffness = get_safe_param<std::vector<double>>(node, "Joint_Stiffness", std::vector<double>{3000, 3000, 3000, 1000, 500, 500, 100});
  Vector7d Joint_Stiffness(vec_Joint_Stiffness.data());
  std::vector<double> vec_Joint_Damping = get_safe_param<std::vector<double>>(node, "Joint_Damping", std::vector<double>{50, 50, 50, 30, 10, 10, 5});
  Vector7d Joint_Damping(vec_Joint_Damping.data());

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

  bool get_force_feedforward = get_safe_param<bool>(node, "get_force_feedforward", false);
  double force_feedforward_scale = get_safe_param<double>(node, "force_feedforward_scale", 0.1);

  string hapticglove_topic = get_safe_param<string>(node, "HapticGlove_Topic", "/SG_left/averageflexion"); 

  GravityCompensator gravity_compensator(gravity_earth, m_load, force_offset, torque_offset, EE_x_Cload);

  // TF - GET STATIC TRANSFORMATION BETWEEN PELVIS AND ROBOT BASE, BETWEEN ROBOTEE AND PALM FRAME.
  auto tf_buffer_ = std::make_unique<tf2_ros::Buffer>(node->get_clock());
  auto tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);


  // ... 기존 파라미터 읽기 (robot_ip, mapping_type 등) 아래에 추가 ...

  // ================= 고급 제어기 파라미터 (런치 파일 연동) =================
  bool enable_smc = (get_safe_param<int>(node, "enable_smc", 0) == 1);
  bool enable_uvi = (get_safe_param<int>(node, "enable_uvi", 1) == 1); 
  bool enable_ruvi = (get_safe_param<int>(node, "enable_ruvi", 1) == 1);
  bool use_diag_mass = (get_safe_param<int>(node, "use_diag_mass", 1) == 1);
  bool enable_dob = (get_safe_param<int>(node, "enable_dob", 0) == 1);

  // 로깅 파일명 생성
  std::stringstream file_name_ss;
  file_name_ss << "/home/iris/ros2/HS_ws/Data/Teleop_UVI_Test"; 
  if (enable_smc) file_name_ss << "_SMC";
  else if (!enable_uvi) file_name_ss << "_PD";
  else {
      file_name_ss << (enable_ruvi ? "_RUVI" : "_UVI");
      file_name_ss << (use_diag_mass ? "_Diag" : "_Full");
  }
  if (enable_dob) file_name_ss << "_DOB";
  std::string file_name = file_name_ss.str() + ".dat";
  
  log_buffer.reserve(100000); // 넉넉한 버퍼 할당
  std::thread spin_thread;

  // ================= UVI / SMC / DOB 초기화 변수 =================
  MovingAverageFilter mafilt_ddq_error(7, 0.5);
  MovingAverageFilter mafilt_dq_error(7, 0.3); // [추가] 속도 오차(dq_error) 전용 필터
  
  Vector7d dq_desired_prev = Vector7d::Zero();
  Vector7d dq_error_prev = Vector7d::Zero();
  Vector7d dq_error_prev_raw = Vector7d::Zero();
  
  double uvi_param = enable_uvi ? 1.0 : 0.0; 
  Vector7d VI_vec; VI_vec << uvi_param, uvi_param, uvi_param, uvi_param, 1.0*uvi_param, 1.0*uvi_param, 0.9*uvi_param;

  Vector7d Lambda_vec; Lambda_vec << 10.0, 10.0, 10.0, 10.0, 5.0, 5.0, 3.0; 
  Matrix<double, 7, 7> Lambda_mat = Lambda_vec.asDiagonal();
  Vector7d K_smc_vec; K_smc_vec << 3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 1.0; 
  double smc_phi = 0.1; 

  Vector7d z_dob = Vector7d::Zero();
  Vector7d d_est = Vector7d::Zero();
  Vector7d tau_prev = Vector7d::Zero();
  Vector7d Jn; Jn << 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 0.5;
  double g_dob = 10.0; 
  double alpha_dob = std::exp(-g_dob * 0.001);
  double beta_dob = 1.0 - alpha_dob;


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
  auto teleopstate_sub = node->create_subscription<iris_teleop::msg::TeleopState>("Teleop_RemoteDesired", rclcpp::SensorDataQoS(), callback_Teleop_RemoteDesired);
  auto teleopstate_pub = node->create_publisher<iris_teleop::msg::TeleopState>("Teleop_Remote", rclcpp::SensorDataQoS());
  auto jointstate_pub = node->create_publisher<sensor_msgs::msg::JointState>("/avatarstation/joint_states", rclcpp::SensorDataQoS());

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

  Vm_.setZero();
  Fh_.setZero();

  try
  {
    franka::Robot robot(robot_ip.c_str(), franka::RealtimeConfig::kIgnore);
    robot.automaticErrorRecovery();

    franka::Model model = robot.loadModel();

    robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                {{500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0}},
                                {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                {{500.0, 500.0, 500.0, 500.0, 500.0, 500.0}});

    std::array<double, 7> q_start{0.0, -0.20294321437633855, 0.0, -1.7588073024899529, 0.0, 1.664821518977483, 0};

    if (robot_side == "left")
    {
      // q_start = {{0.06211232728341149, -0.01806612225230351, -0.08908854906027491, -1.8503288170101686, -0.648286984059055, 1.9413800357426636, 0.05926713559889561}};
      // q_start = {{0.2541874483574361, -0.07805764509980376, 0.06537440045089439, -2.0804897595494594, -1.2611325993008093, 1.3676105166739883, 0.8032775540157475}};
      // q_start = {{-0.39844334334135056, -0.42225082306361905, 0.4172104152883965, -2.3241012681193953, -1.1760260420971447, 2.3666344003142665, 0.676457152227918}};
      q_start = {{1.1933532941152338, 1.1656663152701352, -2.2434170191915412, -1.6668647753732244, 1.0854832365247855, 1.1048471372657351, -0.7369597788649568}};
    }
    else if (robot_side == "right")
    {
      // q_start = {{-0.06848230823717617, -0.21533025079442744, 0.2934861670774107, -2.1559081836596987, 0.4968521824147965, 2.1471502054011085, 0.02327421119853104}};
      // q_start = {{-0.2817993124493382, 0.038996521448357066, 0.1786209542366839, -1.9177261303001463, 1.2324545274901775, 1.4177719162279447, -0.5679496592335362}};
      // q_start = {{0.6923178775269782, -0.4018336795851019, -0.4597857238867558, -1.9683574903053147, 0.641080893933773, 2.343965821573055, -0.22616227737234695}};
      q_start = {{2.029408280832725, -1.2649316456707778, -0.8346243842278158, -1.6773767759103497, -1.1879443054795236, 1.0055455627534104, 0.7917855178010315}};
    }
    else
    {
      cout << "Invalid robot side" << endl;
      return -1;
    }

    MotionGenerator motion_generator(0.2, q_start);
    robot.control(motion_generator);

    franka::RobotState initial_state = robot.readOnce();
    Map<const Matrix<double, 7, 1>> initial_q(initial_state.q.data());

    robot.setLoad(Load_mass, {Load_CoM_x, Load_CoM_y, Load_CoM_z}, {0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001});
    robot.setEE({{1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1}});

    double time = 0.0;

    RemotePose_Desired_Pelvis = T_PelvisToBase * Matrix4d::Map(initial_state.O_T_EE.data());
    RemotePose_Desired_Pelvis = RemotePose_Desired_Pelvis * T_EEToPalm;
    // [추가된 부분] IK 목표 조인트 위치를 현재 조인트 위치로 초기화
    Vector7d q_desired_ik = initial_q;

    std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
    {
      if (panda_shutdown_requested) return franka::MotionFinished(franka::Torques({0, 0, 0, 0, 0, 0, 0}));
      
      double dt = period.toSec();
      if (dt == 0.0) dt = 0.001;
      time += dt;

      // Get state variables
      std::array<double, 49> mass_array = model.mass(robot_state);
      std::array<double, 7> coriolis_array = model.coriolis(robot_state);
      std::array<double, 7> gravity_array = model.gravity(robot_state);
      std::array<double, 7> gravity_tilted_array = model.gravity(robot_state, {tilted_g(0), tilted_g(1), tilted_g(2)});
      std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);
      std::array<double, 16> F_T_ft{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0.0464, 1};
      std::array<double, 42> ft_jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state.q, F_T_ft, F_T_ft);
      std::array<double, 16> F_T_hand{1, 0, 0, 0, 0, 0.8865, 0.4627, 0, 0, -0.4627, 0.8865, 0, 0, -0.0347, 0.06649, 1};
      std::array<double, 42> hand_jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state.q, F_T_hand, F_T_hand);
      std::array<double, 42> elbow_jacobian_array = model.zeroJacobian(franka::Frame::kJoint4, robot_state);

      // Convert to Eigen
      Map<const Matrix<double, 7, 7>> mass(mass_array.data());
      Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
      Map<const Matrix<double, 7, 1>> gravity(gravity_array.data());
      Map<const Matrix<double, 7, 1>> gravity_tilted(gravity_tilted_array.data());
      Map<const Matrix<double, 6, 7>> jacobian(jacobian_array.data());
      Map<const Matrix<double, 6, 7>> jacobian_ft(ft_jacobian_array.data());
      Map<const Matrix<double, 6, 7>> jacobian_hand(hand_jacobian_array.data());
      Map<const Matrix<double, 6, 7>> jacobian_elbow(elbow_jacobian_array.data());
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

      // ======================= ADDTIONAL CONTROL INPUT ====================================================
      Vector6d impedance;

      // 1. 목표 궤적 생성 (IK 기반)
      Vector7d q_desired = q;
      Vector7d dq_desired = Vector7d::Zero();

      if (mapping_type == "Cartesian")
      {
        Vector6d cart_error;
        cart_error.head(3) = (T_PelvisToBase.inverse() * RemotePose_Desired_Pelvis).translation() - (T_BaseToEE * T_EEToPalm).translation();
        
        Eigen::Matrix3d error_rotm = (T_BaseToEE * T_EEToPalm).linear().inverse() * (T_PelvisToBase.inverse() * RemotePose_Desired_Pelvis).linear();
        Eigen::AngleAxisd error_aa{error_rotm};
        cart_error.tail(3) = T_BaseToEE.linear() * (error_aa.angle() * error_aa.axis());

        double lambda = 0.02; 
        MatrixXd J_T = jacobian.transpose();
        MatrixXd J_pinv = J_T * (jacobian * J_T + lambda * lambda * MatrixXd::Identity(6, 6)).inverse();

        double K_ik = 10.0; 
        dq_desired = J_pinv * (K_ik * cart_error);
        q_desired_ik += dq_desired * dt;
        q_desired = q_desired_ik;
      }
      else if (mapping_type == "joint")
      {
        q_desired = Teleop_connected ? Vector7d(Local_joint.data()) : initial_q;
      }

      // 2. Error 정의 및 가속도 필터링
      Vector7d joint_error = q_desired - q;
      
      // [수정] 날것의 속도 오차 계산 후 필터링 적용
      Vector7d raw_dq_error = dq_desired - dq; 
      mafilt_dq_error.push(raw_dq_error);
      Vector7d dq_error = mafilt_dq_error.getresult(); 

      Vector7d ddq_desired = (dq_desired - dq_desired_prev) / dt;
      dq_desired_prev = dq_desired;

      // 이제 깨끗해진 dq_error를 바탕으로 가속도 오차를 도출합니다.
      Vector7d raw_ddq_error = (dq_error - dq_error_prev_raw) / dt;
      dq_error_prev_raw = dq_error;

      Vector7d dq_error_temp = dq_error;
      mafilt_ddq_error.NMF(dq_error_temp, dq_error_prev, dt);
      Vector7d ddq_error_filtered = mafilt_ddq_error.get_NMF_result();
      mafilt_ddq_error.push(ddq_error_filtered);
      
      ddq_error_filtered = mafilt_ddq_error.getresult();

      dq_error_prev = dq_error;

      // 3. UVI 질량 계산
      Matrix<double, 7, 7> mass_diag = mass.diagonal().asDiagonal();
      Vector7d mass_uvi = mass * ddq_error_filtered; 
      Vector7d mass_diag_uvi = mass_diag * ddq_error_filtered; 
      Vector7d Used_mass_uvi = use_diag_mass ? mass_diag_uvi : mass_uvi;

      Vector7d f_hard = Vector7d::Zero(), f_smooth = Vector7d::Zero(), f_uvi_only = Vector7d::Zero(), f_ruvi_only = Vector7d::Zero();

      // 4. 제어기 분기 (SMC vs UVI)
      if (enable_smc) {
          Vector7d s = dq_error + Lambda_mat * joint_error;
          for(int i = 0; i < 7; i++) {
              f_hard(i) = K_smc_vec(i) * (s(i) > 0 ? 1.0 : (s(i) < 0 ? -1.0 : 0.0));
              f_smooth(i) = K_smc_vec(i) * std::max(-1.0, std::min(1.0, s(i) / smc_phi));
          }
      } else {
          double lower_bound_val = -0.9 * enable_ruvi; 
          Vector7d v_eps; v_eps << 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3; // v_eps * 5 적용
          for(int i = 0; i < 7; i++){
              double switching_var = dq_error(i) * Used_mass_uvi(i);
              double v_err_abs = std::abs(dq_error(i));
              double alpha_dir = (switching_var > 0) ? 1.0 : lower_bound_val;
              double deadzone_factor = (v_err_abs >= v_eps(i)) ? 1.0 : (v_err_abs / v_eps(i));

              f_hard(i) = (switching_var > 0 ? 1.0 : lower_bound_val) * VI_vec(i) * Used_mass_uvi(i);
              f_smooth(i) = alpha_dir * deadzone_factor * VI_vec(i) * Used_mass_uvi(i);

              if (alpha_dir > 0) f_uvi_only(i) = f_smooth(i);
              else               f_ruvi_only(i) = f_smooth(i);
          }
      }

      // 5. DOB 연산
      if (enable_dob) {
          for (int i = 0; i < 7; ++i) {
              double u_filter = tau_prev(i) + g_dob * Jn(i) * dq(i);
              z_dob(i) = alpha_dob * z_dob(i) + beta_dob * u_filter;
              d_est(i) = std::max(-10.0, std::min(10.0, z_dob(i) - g_dob * Jn(i) * dq(i)));
          }
      }

      // ==========================================================
      // 6. 최종 토크 계산
      // ==========================================================

      // UVI 또는 RUVI가 켜져 있고 SMC가 아닐 때 PD 게인 스케일업
      double pd_gain_scale = 1.0;
      if (!enable_smc && (enable_uvi || enable_ruvi)) {
          pd_gain_scale = 1.7; // 필요에 따라 런치 파일이나 파라미터로 빼셔도 좋습니다.
      }

      // Joint PD (스케일링 적용) + UVI/SMC + DOB
      Vector7d tau_controller = (pd_gain_scale * Joint_Stiffness).cwiseProduct(joint_error) + 
                                (pd_gain_scale * Joint_Damping).cwiseProduct(dq_error) + 
                                f_smooth + d_est;
                                
      tau_prev = tau_controller;
      tau_cmd += tau_controller;


      // - Elbow Null Space Controller
      {
        MatrixXd pseudoJM(7, 7);
        pseudoJM = mass.inverse() * jacobian.transpose() * (jacobian * mass.inverse() * jacobian.transpose()).inverse();

        Vector6d force_elbow;
        if (robot_side == "left")
        {
          force_elbow << 0, 20, 0, 0, 0, 0;
        }
        else if (robot_side == "right")
        {
          force_elbow << 0, -20, 0, 0, 0, 0;
        }
        Vector7d tau_elbow = jacobian_elbow.transpose() * force_elbow;
        Vector7d tau_null = (MatrixXd::Identity(7,7) - jacobian.transpose() * pseudoJM.transpose()) * tau_elbow;

        // tau_cmd += tau_null;
      }

      // - Local Wrench Feedforward
      if (get_force_feedforward)
      {
        Vector6d LocalWrench_Base;
        LocalWrench_Base.head(3) = R_WorldToBase.inverse() * LocalWrench_Pelvis.head(3);
        LocalWrench_Base.tail(3) = R_WorldToBase.inverse() * LocalWrench_Pelvis.tail(3);

        // tau_cmd += jacobian_hand.transpose() * (force_feedforward_scale * LocalWrench_Base);
      }

      // - JOINT LIMIT AVOIDANCE ALGORITHM
      JointLimitAvoidance JLA(robot_side);
      VectorXd tau_jla = JLA.CalculateTorque(q, dq);
      // tau_cmd += tau_jla;

      // PUBLISH REMOTE STATE 
      auto state = iris_teleop::msg::TeleopState();
      state.header.stamp = rclcpp::Clock{}.now();
      state.pose = Affine3dToPose(T_PelvisToBase * T_BaseToEE * T_EEToPalm);
      state.q = robot_state.q;
      state.dq = robot_state.dq;
      Vector6d ext_ft_world;
      ext_ft_world <<  R_WorldToBase * T_BaseToEE.rotation() * ext_force_compensated, R_WorldToBase * T_BaseToEE.rotation() * ext_torque_compensated;
      state.wrench = Vector6dToWrench(ext_ft_world);
      Vector6d impedance_world;
      impedance_world << R_WorldToBase * impedance.head(3), R_WorldToBase * impedance.tail(3);
      state.tdpa.fs = Vector6dToWrench(impedance_world);
      teleopstate_pub->publish(state);
      

      // 7. 실시간 데이터 로깅
      LogData current_data;
      for(int i=0; i<7; i++) {
          current_data.q_desired[i] = q_desired(i); current_data.q[i] = q(i);
          current_data.dq[i] = dq(i); current_data.dq_error[i] = dq_error(i);
          current_data.mass_uvi[i] = mass_uvi(i); current_data.mass_diag_uvi[i] = mass_diag_uvi(i);
          current_data.ddq_error_filt[i] = ddq_error_filtered(i); current_data.ddq_error_raw[i] = raw_ddq_error(i);
          current_data.f_hard[i] = f_hard(i); current_data.f_smooth[i] = f_smooth(i);
          current_data.f_uvi_only[i] = f_uvi_only(i); current_data.f_ruvi_only[i] = f_ruvi_only(i);
          current_data.tau_cmd[i] = tau_cmd(i); current_data.tau_dob[i] = d_est(i);
      }
      log_buffer.push_back(current_data);


      std::array<double, 7> tau_cmd_array{};
      VectorXd::Map(&tau_cmd_array[0], 7) = tau_cmd;

      std::array<double, 7> tau_d_rate_limited = franka::limitRate(franka::kMaxTorqueRate, tau_cmd_array, robot_state.tau_J_d);

      return tau_d_rate_limited;
    };
    spin_thread = std::thread([&]() { executor.spin(); });
    robot.control(torque_impedance_control_callback, true, franka::kMaxCutoffFrequency);
  }
  catch (const franka::Exception &ex) { 
        cout << "\n[ERROR] Franka Exception Caught: " << ex.what() << endl;
        panda_shutdown_requested = true;
        if (rclcpp::ok()) {
            rclcpp::shutdown(); 
        }
        if (spin_thread.joinable()) {
            spin_thread.join();
        }
    } 

    // 원래 쓰시던 파일 저장 블록
    if (!log_buffer.empty()) {
        pfile = fopen(file_name.c_str(), "w");
        if (pfile) {
            cout << "Writing buffered data to file... Please wait." << endl;
            for (const auto& data : log_buffer) {
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.q_desired[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.q[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.dq[i]);        
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.dq_error[i]);  
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.mass_uvi[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.mass_diag_uvi[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.ddq_error_filt[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.ddq_error_raw[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_hard[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_smooth[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_uvi_only[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_ruvi_only[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.tau_cmd[i]);
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.tau_dob[i]);
                fprintf(pfile, "\n");
            }
            fclose(pfile);
            cout << "Data logging finished safely. File saved to:\n>> " << file_name << endl;
        } else {
            cout << "[FAIL] Failed to open file at shutdown. Please check directory exists: " << file_name << endl;
        }
    } else {
        cout << "No data to save (Buffer is empty)." << endl;
    }

    return 0;
}