/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		panda_driver.cpp
 \author	Joong-Ku Lee
 \date		DEC 8, 2025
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

void shutdown_gracefully(int signal) 
{
  rclcpp::shutdown();
  this_thread::sleep_for(chrono::milliseconds(500));
  exit(signal);
}

int main(int argc, char * argv[])
{
	rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("panda_virtualwall_1dof");

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);

  signal(SIGINT, shutdown_gracefully);

  string robot_ip = get_safe_param<string>(node, "robot_ip", "172.16.0.41");
  string robot_place = get_safe_param<string>(node, "robot_place", "local");
  string robot_side = get_safe_param<string>(node, "robot_side", "left");

  std::vector<std::string> joint_names = get_safe_param<std::vector<std::string>>(node, "joint_names", {"local_left_joint1", "local_left_joint2", "local_left_joint3", "local_left_joint4", "local_left_joint5", "local_left_joint6", "local_left_joint7"});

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

    // robot.setLoad(Load_mass, {Load_CoM_x, Load_CoM_y, Load_CoM_z}, {0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001});
    robot.setEE({{1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1}});

    std::array<double, 7> q_goal; // JOINT GOAL POSITION FOR INITIALIZATION





		if (robot_side == "left")
		{
			// HAND
			q_goal = {{-1.8506921090228505, 0.8449466768185115, 1.7167750924751823, -1.554175901216689, 0.0, 1.57, 0.0}};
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

    Oneport_POPC_1dof popc_oneport_;      
    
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
      Map<const Matrix<double, 7, 1>> theta(robot_state.theta.data());
      Map<const Matrix<double, 7, 1>> dtheta(robot_state.dtheta.data());
      Map<const Matrix<double, 6, 1>> f_ext{robot_state.O_F_ext_hat_K.data()};
      Map<const Matrix<double, 7, 1>> tau_j(robot_state.tau_J.data());
      Map<const Matrix<double, 7, 1>> tau_jd(robot_state.tau_J_d.data());
      Affine3d T_BaseToEE(Matrix4d::Map(robot_state.O_T_EE.data()));


      // ======================= BASELINE CONTROL INPUT ===========================
      Vector7d tau_cmd = coriolis - gravity + gravity_tilted;
      // ==========================================================================

      // ======================= INITIAL STABILIZATION PROCESS ===========================
      VectorXd K_vec_init(7), D_vec_init(7), K_vec(7), D_vec(7);
      K_vec_init << 3000.0, 3000.0, 2000.0, 2000.0, 1000.0, 1000.0, 500.0;
      D_vec_init << 50.0, 50.0, 30.0, 20.0, 10.0, 10.0, 3.0;
      K_vec << 3000.0, 3000.0, 0.0, 2000.0, 1000.0, 1000.0, 500.0;
      D_vec << 50.0, 50.0, 0.0, 20.0, 10.0, 10.0, 3.0;
      if (time < stabilization_time)
      {
        VectorXd joint_error(7);
				joint_error = q_goal_eigen - q;
        MatrixXd K = (time / stabilization_time) * K_vec_init.asDiagonal();
        MatrixXd D = (time / stabilization_time) * D_vec_init.asDiagonal();
        tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);
      }
      // ======================= IF STABILIZATION IS FINISHED ===========================
      else
      {

				VectorXd joint_error(7);
				joint_error = q_goal_eigen - q;
				MatrixXd K = K_vec.asDiagonal();
				MatrixXd D = D_vec.asDiagonal();
				tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);

        // Virtual wall for joint 3 (index 2) at position 1.0
        const double wall_pos = 1.5;
        const double wall_stiffness = 3000.0; // Nm/rad

        double penetration = wall_pos - q(2);
        // double penetration = wall_pos - theta(2);
        double tau_wall{0.0};
        double tau_ctrl{0.0};

        double friction_viscous = 1.3;
        double friction_coulomb = 0.1;
        double tau_friction = 2 * friction_coulomb * (1 / (1 + exp(-20 * dq(2))) - 0.5) + friction_viscous * dq(2);
        tau_cmd(2) += tau_friction;

        if (penetration > 0.0)
        {
          tau_wall = wall_stiffness * penetration;
        
          tau_ctrl = tau_wall;

          // POPC 
          double dt = 0.001;
          tau_ctrl = popc_oneport_.update(dtheta(2), -tau_wall, dt);
          tau_ctrl = -tau_ctrl;

          tau_cmd(2) += tau_ctrl;
        }


        static std::ofstream csv_file;
        static bool csv_initialized = false;
        if (!csv_initialized) 
        {
          csv_file.open("1dof.csv");
          csv_file << "time,q,dq,theta,dtheta,tau_wall,tau_j,tau_jd,tau_ctrl";              
          csv_file << std::endl;
          csv_initialized = true;
        }
        csv_file << time << ","
                 << q(2) << ","
                 << dq(2) << ","
                 << theta(2) << ","
                 << dtheta(2) << ","
                 << tau_wall << ","
                 << tau_j(2) << ","
                 << tau_jd(2) << ","
                 << tau_ctrl << std::endl;
      }


      // // ======================= INITIAL STABILIZATION PROCESS ===========================
      // VectorXd K_vec_init(7), D_vec_init(7), K_vec(7), D_vec(7);
      // K_vec_init << 3000.0, 3000.0, 2000.0, 2000.0, 1000.0, 1000.0, 500.0;
      // D_vec_init << 50.0, 50.0, 30.0, 20.0, 10.0, 10.0, 3.0;
      // K_vec << 3000.0, 3000.0, 2000.0, 2000.0, 1000.0, 1000.0, 0.0;
      // D_vec << 50.0, 50.0, 30.0, 20.0, 10.0, 10.0, 0.0;
      // if (time < stabilization_time)
      // {
      //   VectorXd joint_error(7);
			// 	joint_error = q_goal_eigen - q;
      //   MatrixXd K = (time / stabilization_time) * K_vec_init.asDiagonal();
      //   MatrixXd D = (time / stabilization_time) * D_vec_init.asDiagonal();
      //   tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);
      // }
      // // ======================= IF STABILIZATION IS FINISHED ===========================
      // else
      // {

			// 	VectorXd joint_error(7);
			// 	joint_error = q_goal_eigen - q;
			// 	MatrixXd K = K_vec.asDiagonal();
			// 	MatrixXd D = D_vec.asDiagonal();
			// 	tau_cmd = coriolis - gravity + gravity_tilted + K * joint_error + D * (-dq);


      //   // Virtual wall for joint 7 (index 6) at position -0.3
      //   const double wall_pos = -0.3;
      //   const double wall_stiffness = 200.0; // Nm/rad

      //   double penetration = wall_pos - q(6);
      //   // double penetration = wall_pos - theta(6);
      //   double tau_wall{0.0};
      //   double tau_ctrl{0.0};
      //   if (penetration > 0.0)
      //   {
      //     tau_wall = wall_stiffness * penetration;

      //     // POPC 
      //     double dt = 0.001;
      //     tau_ctrl = popc_oneport_.update(dtheta(6), -tau_wall, dt);
      //     tau_ctrl = -tau_ctrl;

      //     tau_cmd(6) += tau_ctrl;
      //   }

      //   static std::ofstream csv_file;
      //   static bool csv_initialized = false;
      //   if (!csv_initialized) 
      //   {
      //     csv_file.open("1dof.csv");
      //     csv_file << "time,q,dq,theta,dtheta,tau_wall,tau_j,tau_jd,tau_ctrl";              
      //     csv_file << std::endl;
      //     csv_initialized = true;
      //   }
      //   csv_file << time << ","
      //            << q(6) << ","
      //            << dq(6) << ","
      //            << theta(6) << ","
      //            << dtheta(6) << ","
      //            << tau_wall << ","
      //            << tau_j(6) << ","
      //            << tau_jd(6) << ","
      //            << tau_ctrl << std::endl;
      // }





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














