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

  GravityCompensator gravity_compensator(gravity_earth, m_load, force_offset, torque_offset, EE_x_Cload);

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

    robot.setLoad(Load_mass, {Load_CoM_x, Load_CoM_y, Load_CoM_z}, {0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001});
    robot.setEE({{1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1}});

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

		// JOINT LIMIT SETTINGS
		KDL::JntArray q_min(7), q_max(7);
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
		KDL::ChainIkSolverPos_NR_JL iksolver_pos_nr_jl(kdl_chain,q_min,q_max,fksolver,iksolver_vel); // Maximum 200 iterations, stop at accuracy 1e-3

    std::array<double, 7> q_goal; // JOINT GOAL POSITION FOR INITIALIZATION
    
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
      else
      {
				if (footswitch1)
				{
					static Vector6d vel_pelvis = VectorXd::Zero(6);
					Affine3d pos_pelvis = T_PelvisToBase * T_BaseToEE * T_EEToPalm;
					static Affine3d pos_pelvis_desired = pos_pelvis;

					double M_p = 3.0*3;
					double D_p = 2.0*3;
					double M_r = 0.1*3;
					double D_r = 0.6*3;
					double dt = 0.001;

					if (pos_pelvis_desired.translation()(2) < 0.3)
					{
						M_p = 100000000.0;
						M_r = 100000000.0;
						vel_pelvis.setZero();
					}

					Vector6d ext_ft_world;
        	ext_ft_world <<  R_WorldToBase * T_BaseToEE.rotation() * ext_force_compensated, R_WorldToBase * T_BaseToEE.rotation() * ext_torque_compensated;

					// Compute acceleration in Cartesian space
					Vector6d acc_pelvis;
					acc_pelvis << (ext_ft_world.head(3)) / M_p - D_p * vel_pelvis.head(3), (ext_ft_world.tail(3)) / M_r - D_r * vel_pelvis.tail(3);

					// Integrate acceleration to get velocity
					vel_pelvis += acc_pelvis * dt ;

					// Integrate velocity to get desired position
					pos_pelvis_desired.translation() += vel_pelvis.head(3) * dt;
					pos_pelvis_desired.linear() = skew(vel_pelvis.tail(3) * dt).exp() * pos_pelvis_desired.linear();

					KDL::JntArray q_current = Vector7dToJntArray(q);
					static KDL::JntArray q_desired(7);
					KDL::JntArray q_desired_tmp(7);

					KDL::Frame target_frame;
					target_frame = KDL::Frame(
						KDL::Rotation(
							pos_pelvis_desired.rotation()(0,0), pos_pelvis_desired.rotation()(0,1), pos_pelvis_desired.rotation()(0,2),
							pos_pelvis_desired.rotation()(1,0), pos_pelvis_desired.rotation()(1,1), pos_pelvis_desired.rotation()(1,2),
							pos_pelvis_desired.rotation()(2,0), pos_pelvis_desired.rotation()(2,1), pos_pelvis_desired.rotation()(2,2)
						),
						KDL::Vector(
							pos_pelvis_desired.translation()(0),
							pos_pelvis_desired.translation()(1),
							pos_pelvis_desired.translation()(2)
						)
					);
					int IK_Result = iksolver_pos_nr_jl.CartToJnt(q_current,target_frame,q_desired_tmp);

					if (IK_Result != 0) 
					{
						RCLCPP_ERROR(node->get_logger(), "UNABLE TO SOLVE INVERSE KINEMATICS! CHANGE REMOTE ROBOT CONFIGURATION AND RUN AGAIN!");
					}
					else
					{
						q_desired = q_desired_tmp;
					}

					Vector7d q_goal_eigen;
					q_goal_eigen << q_desired.data(0), q_desired.data(1), q_desired.data(2), q_desired.data(3), q_desired.data(4), q_desired.data(5), q_desired.data(6);

					VectorXd joint_error(7);
					joint_error = q_goal_eigen - q;
					MatrixXd K = K_vec.asDiagonal();
					MatrixXd D = D_vec.asDiagonal();
					tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);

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

  rclcpp::shutdown();
  return 0;
}

