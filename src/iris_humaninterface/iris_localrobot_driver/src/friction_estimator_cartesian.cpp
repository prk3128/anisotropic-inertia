/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		friction_estimator.cpp
 \author	Joong-Ku Lee
 \date		OCT 13, 2023
 *********************************************************************/

#include <cmath>
#include <iostream>
#include <fstream>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <franka/control_types.h>
#include <franka/exception.h>
#include <franka/gripper.h>
#include <franka/model.h>
#include <franka/rate_limiting.h>
#include <franka/robot.h>
#include <franka/robot_state.h>
#include <thread>
#include <unsupported/Eigen/MatrixFunctions>
#include "rclcpp/rclcpp.hpp"

#include "examples_common.h"
#include "MovingAverageFilter.h"
#include "GravityCompensator.h"
// #include "JointLimitAvoidance.h"
#include "EnergyBasedFrictionCompensator.h"
#include "iris_mathlib.h"

using namespace Eigen;
using namespace std;

typedef Eigen::Matrix<double, 6, 1> Vector6d;
typedef Eigen::Matrix<double, 7, 1> Vector7d;

void shutdown_gracefully(int signal) 
{
  rclcpp::shutdown();
  this_thread::sleep_for(chrono::milliseconds(500));
  exit(signal);
}

int main(int argc, char **argv)
{
  signal(SIGINT, shutdown_gracefully);

  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("friction_estimator_cartesian");

  string robot_ip = get_safe_param<string>(node, "robot_ip", "172.16.0.41");
  string robot_place = get_safe_param<string>(node, "robot_place", "local");
  string robot_side = get_safe_param<string>(node, "robot_side", "left");
  string package_path = get_safe_param<string>(node, "package_path", "/home/joongku/ros2/bimanualteleop_ws/src/HumanInterface/iris_localrobot_driver");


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

    std::array<double, 7> q_goal;
    if (robot_side == "left")
    {
      q_goal[0] = 0.9274497958555741;
      q_goal[1] = 0.7145844142658053;
      q_goal[2] = -0.9098745136795988;
      q_goal[3] = -1.7105955010037757;
      q_goal[4] = 0.35329980664372806;
      q_goal[5] = 2.2347363122673047;
      q_goal[6] = 0.07558146526042488;
    }
    else if (robot_side == "right")
    {
      q_goal[0] = 2.1500898032349394;
      q_goal[1] = -1.1882678868208127;
      q_goal[2] = -2.068138147609954;
      q_goal[3] = -1.2466590809951528;
      q_goal[4] = 0.13123295397762283;
      q_goal[5] = 1.7296537421177707;
      q_goal[6] = -0.24838702110410202;
    }
    Map<const Matrix<double, 7, 1>> q_goal_eigen(q_goal.data());
    MotionGenerator motion_generator(0.1, q_goal);
    robot.control(motion_generator);
    cout << "Finished moving to initial joint configuration." << endl;

    double time = 0.0;
    double stabilization_time = 5.0;

    ExponentialMovingAverageFilter mafilt_wrench(6, 0.99);
    ExponentialMovingAverageFilter mafilt_vel(7, 0.99);
    MultiDOF_EBFC_Mixed Friction_Compensator;

    std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
    {
      time += period.toSec();

      // GET STATE VARIABLES  
      std::array<double, 49> mass_array = model.mass(robot_state);
      std::array<double, 7> coriolis_array = model.coriolis(robot_state);
      std::array<double, 7> gravity_array = model.gravity(robot_state);
      std::array<double, 7> gravity_tilted_array = model.gravity(robot_state, {tilted_g(0), tilted_g(1), tilted_g(2)});

      // CONVERT TO EIGEN
      Map<const Matrix<double, 7, 7>> mass(mass_array.data());
      Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
      Map<const Matrix<double, 7, 1>> gravity(gravity_array.data());
      Map<const Matrix<double, 7, 1>> gravity_tilted(gravity_tilted_array.data());
      Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
      Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
      Map<const Matrix<double, 7, 1>> tau_j(robot_state.tau_J.data());
      Affine3d T_BaseToEE(Matrix4d::Map(robot_state.O_T_EE.data()));

      // NET JOINT TORQUE
      VectorXd tau_ext = tau_j - gravity_tilted;
      // MOVING AVERAGE FILTER(VELOCITY)
      mafilt_vel.push(dq);
      VectorXd dq_filtered = mafilt_vel.getresult();

      // FINAL CONTROL INPUT TO THE ROBOT
      VectorXd tau_cmd(7);

      // INITIAL STABILIZATION PROCESS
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
      else // IF STABILIZATION TIME IS OVER
      {
        // BASELINE GRAVITY COMPENSATION TORQUE
        tau_cmd = coriolis - gravity + gravity_tilted;

        // FRICTION COMPENSATOR
        VectorXd E_cyclic_prev = Friction_Compensator.getEnergyCyclic();

        Friction_Compensator.run(dq, -tau_ext, dq_filtered, period.toSec());
        Vector7d Viscous = Friction_Compensator.getViscousFrictionCoeff();
        Vector7d Coulomb = Friction_Compensator.getCoulombFrictionCoeff();
        VectorXd tau_friction = 2 * Coulomb.cwiseProduct((VectorXd::Ones(7,1).cwiseQuotient(VectorXd::Ones(7,1) + (-20 * dq).array().exp().matrix()) - 0.5 * VectorXd::Ones(7,1))) + Viscous.cwiseProduct(dq);  
        tau_cmd += tau_friction;

        // if (!(Friction_Compensator.getEnergyCyclic() - E_cyclic_prev).isZero())
        // {
        //   ofstream param_yaml(package_path + "/config/" + robot_place + "_" + robot_side +"_friction_params.yaml");
        //   if(param_yaml.is_open())
        //   {
        //       param_yaml << "joint1_friction_coulomb: " << Coulomb(0) << "\n";
        //       param_yaml << "joint1_friction_viscous: " << Viscous(0) << "\n";
        //       param_yaml << "joint2_friction_coulomb: " << Coulomb(1) << "\n";
        //       param_yaml << "joint2_friction_viscous: " << Viscous(1) << "\n";
        //       param_yaml << "joint3_friction_coulomb: " << Coulomb(2) << "\n";
        //       param_yaml << "joint3_friction_viscous: " << Viscous(2) << "\n";
        //       param_yaml << "joint4_friction_coulomb: " << Coulomb(3) << "\n";
        //       param_yaml << "joint4_friction_viscous: " << Viscous(3) << "\n";
        //       param_yaml << "joint5_friction_coulomb: " << Coulomb(4) << "\n";
        //       param_yaml << "joint5_friction_viscous: " << Viscous(4) << "\n";
        //       param_yaml << "joint6_friction_coulomb: " << Coulomb(5) << "\n";
        //       param_yaml << "joint6_friction_viscous: " << Viscous(5) << "\n";
        //       param_yaml << "joint7_friction_coulomb: " << Coulomb(6) << "\n";
        //       param_yaml << "joint7_friction_viscous: " << Viscous(6) << "\n";
        //   }
        //   param.yaml.close();
        // }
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






















