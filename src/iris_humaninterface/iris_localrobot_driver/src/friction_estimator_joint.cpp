/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		friction_estimator_jointbyjoint.cpp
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
  auto node = rclcpp::Node::make_shared("friction_estimator_joint");

  string robot_ip = get_safe_param<string>(node, "robot_ip", "172.16.0.41");
  string robot_place = get_safe_param<string>(node, "robot_place", "local");
  string robot_side = get_safe_param<string>(node, "robot_side", "left");
  string package_path = get_safe_param<string>(node, "package_path", "/home/joongku/ros2/bimanualteleop_ws/src/iris_humaninterface/iris_localrobot_driver");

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
    // if (robot_side == "left")
    // {
    //   q_goal[0] = 0.9274497958555741;
    //   q_goal[1] = 0.7145844142658053;
    //   q_goal[2] = -0.9098745136795988;
    //   q_goal[3] = -1.7105955010037757;
    //   q_goal[4] = 0.35329980664372806;
    //   q_goal[5] = 2.2347363122673047;
    //   q_goal[6] = 0.07558146526042488;
    // }
    // else if (robot_side == "right")
    // {
    //   q_goal[0] = 2.1500898032349394;
    //   q_goal[1] = -1.1882678868208127;
    //   q_goal[2] = -2.068138147609954;
    //   q_goal[3] = -1.2466590809951528;
    //   q_goal[4] = 0.13123295397762283;
    //   q_goal[5] = 1.7296537421177707;
    //   q_goal[6] = -0.24838702110410202;
    // }
    q_goal[0] = 0.0;
    q_goal[1] = 0.0;
    q_goal[2] = 0.0;
    q_goal[3] = -1.7588073024899529;
    q_goal[4] = 0.0;
    q_goal[5] = 1.664821518977483;
    q_goal[6] = 0.0;

    
    
    
    
    
    
    

    Map<Matrix<double, 7, 1>> q_goal_eigen(q_goal.data());
    MotionGenerator motion_generator(0.1, q_goal);
    robot.control(motion_generator);
    cout << "Finished moving to initial joint configuration." << endl;

    double time = 0.0;
    double stabilization_time = 5.0;

    ExponentialMovingAverageFilter mafilt_wrench(6, 0.99);
    ExponentialMovingAverageFilter mafilt_vel(7, 0.99);

    std::vector<EBFC_Mixed> Friction_Compensator;
    EBFC_Mixed Friction_Compensator1;
    EBFC_Mixed Friction_Compensator2;
    EBFC_Mixed Friction_Compensator3;
    EBFC_Mixed Friction_Compensator4;
    EBFC_Mixed Friction_Compensator5;
    EBFC_Mixed Friction_Compensator6;
    EBFC_Mixed Friction_Compensator7;
    Friction_Compensator.push_back(Friction_Compensator1);
    Friction_Compensator.push_back(Friction_Compensator2);
    Friction_Compensator.push_back(Friction_Compensator3);
    Friction_Compensator.push_back(Friction_Compensator4);
    Friction_Compensator.push_back(Friction_Compensator5);
    Friction_Compensator.push_back(Friction_Compensator6);
    Friction_Compensator.push_back(Friction_Compensator7);

    int current_estimating_joint{0}, current_iteration{0}, max_iteration{5};
    bool friction_estimation_finished{false};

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
        VectorXd tau_controller(7);
        tau_cmd = coriolis - gravity + gravity_tilted;

        VectorXd joint_error(7);
        joint_error = q_goal_eigen - q;
        tau_controller = K_vec.asDiagonal() * joint_error + D_vec.asDiagonal() * (-dq);

        if (!friction_estimation_finished)
        {
          double prev_E_cyclic = Friction_Compensator[current_estimating_joint].getEnergyCyclic();

          Friction_Compensator[current_estimating_joint].run(dq(current_estimating_joint), -tau_ext(current_estimating_joint), dq_filtered(current_estimating_joint), period.toSec());
          double Viscous = Friction_Compensator[current_estimating_joint].getViscousFrictionCoeff();
          double Coulomb = Friction_Compensator[current_estimating_joint].getCoulombFrictionCoeff();
          tau_controller(current_estimating_joint) = 2 * Coulomb * (1 / (1 + exp(-20*dq(current_estimating_joint))) - 0.5) + Viscous * dq(current_estimating_joint);

          if (Friction_Compensator[current_estimating_joint].getEnergyCyclic() != prev_E_cyclic)
          {
            cout<<"ESTIMATED FRICTION COEFFICIENT OF "<<current_estimating_joint+1<<"th JOINT:"<<endl;
            cout<<"Coulomb: "<<Coulomb<<", Viscous: "<<Viscous<<endl;
            current_iteration++;
          }
          
          if(current_iteration >= max_iteration)
          {
            if(current_estimating_joint == 6)
            {
              friction_estimation_finished = true;
              // WRITE PARAM
              ofstream param_yaml(package_path + "/config/" + robot_place + "_" + robot_side +"_friction_params.yaml");
              if(param_yaml.is_open())
              {
                  param_yaml << "/**:" <<"\n";
                  param_yaml << "  ros__parameters:" <<"\n";
                  param_yaml << "    joint1_friction_coulomb: " << Friction_Compensator[0].getCoulombFrictionCoeff() << "\n";
                  param_yaml << "    joint1_friction_viscous: " << Friction_Compensator[0].getViscousFrictionCoeff() << "\n";
                  param_yaml << "    joint2_friction_coulomb: " << Friction_Compensator[1].getCoulombFrictionCoeff() << "\n";
                  param_yaml << "    joint2_friction_viscous: " << Friction_Compensator[1].getViscousFrictionCoeff() << "\n";
                  param_yaml << "    joint3_friction_coulomb: " << Friction_Compensator[2].getCoulombFrictionCoeff() << "\n";
                  param_yaml << "    joint3_friction_viscous: " << Friction_Compensator[2].getViscousFrictionCoeff() << "\n";
                  param_yaml << "    joint4_friction_coulomb: " << Friction_Compensator[3].getCoulombFrictionCoeff() << "\n";
                  param_yaml << "    joint4_friction_viscous: " << Friction_Compensator[3].getViscousFrictionCoeff() << "\n";
                  param_yaml << "    joint5_friction_coulomb: " << Friction_Compensator[4].getCoulombFrictionCoeff() << "\n";
                  param_yaml << "    joint5_friction_viscous: " << Friction_Compensator[4].getViscousFrictionCoeff() << "\n";
                  param_yaml << "    joint6_friction_coulomb: " << Friction_Compensator[5].getCoulombFrictionCoeff() << "\n";
                  param_yaml << "    joint6_friction_viscous: " << Friction_Compensator[5].getViscousFrictionCoeff() << "\n";
                  param_yaml << "    joint7_friction_coulomb: " << Friction_Compensator[6].getCoulombFrictionCoeff() << "\n";
                  param_yaml << "    joint7_friction_viscous: " << Friction_Compensator[6].getViscousFrictionCoeff() << "\n";
              }
              param_yaml.close();
            }
            else
            {
              current_estimating_joint++;
            }
            current_iteration = 0;
            q_goal_eigen = q;
          }
        }
        tau_cmd += tau_controller;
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
