/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \file    friction_estimator_experiment.cpp
 \author  Joong-Ku Lee (Modified)
 \date    OCT 13, 2023
 *********************************************************************/
#include <cmath>
#include <iostream>
#include <fstream>
#include <vector>     // Added for logging
#include <string>     // Added for filename
#include <ctime>      // Added for timestamp
#include <iomanip>    // Added for logging format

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
#include "EnergyBasedFrictionCompensator.h" // EBFC_Mixed, EBFC_Stribeck 헤더 포함 가정
#include "iris_mathlib.h"

// ===================================================================
// [USER SETTING] 
// 1. 추정 및 제어 대상 관절 (1 ~ 7)
const int TARGET_JOINT_ID = 1; 

// 2. 실험 모드 설정
// 0: None (마찰 보상 없음, 데이터 수집용)
// 1: Combined (EBFC_Mixed 사용: Viscous + Coulomb 보상)
// 2: Stribeck (EBFC_Stribeck 사용: Full Model 보상)
const int EXPERIMENT_MODE = 2; 

// 3. 로그 저장 경로 (끝에 슬래시 '/' 필수)
const std::string LOG_PATH = "/home/iris/Desktop/";
// ===================================================================

using namespace Eigen;
using namespace std;

typedef Eigen::Matrix<double, 6, 1> Vector6d;
typedef Eigen::Matrix<double, 7, 1> Vector7d;

// --- [ADDED] Data Logging Structures & Global Variables ---
struct LogData {
    double time;
    double q, dq, tau_J, tau_ext, tau_cmd_total;
    double fric_comp_torque; // 실제로 적용된 마찰 보상 토크
    double est_Vc, est_Vv, est_Fs, est_Vs; // 추정된 파라미터들
    double energy, energy_cyclic;
    int mode;
};

std::vector<LogData> experiment_log; // 메모리에 데이터 저장
bool g_run_loop = true; // 루프 제어용 플래그

// CSV 저장 함수
void save_data_to_csv() {
    if (experiment_log.empty()) return;
    
    // 파일명 생성 (날짜_시간_모드)
    time_t now = time(0);
    tm *ltm = localtime(&now);
    char buffer[80];
    strftime(buffer, 80, "%Y%m%d_%H%M%S", ltm);
    
    string mode_str = (EXPERIMENT_MODE == 0) ? "NONE" : ((EXPERIMENT_MODE == 1) ? "COMBINED" : "STRIBECK");
    string filename = LOG_PATH + "Exp_J" + to_string(TARGET_JOINT_ID) + "_" + mode_str + "_" + string(buffer) + ".csv";

    ofstream file(filename);
    if (file.is_open()) {
        cout << "Saving " << experiment_log.size() << " data points to " << filename << "..." << endl;
        file << "Time,q,dq,tau_J,tau_ext,tau_cmd_total,fric_comp_torque,est_Vc,est_Vv,est_Fs,est_Vs,energy,energy_cyclic,mode\n";
        for (const auto &d : experiment_log) {
            file << d.time << "," << d.q << "," << d.dq << "," << d.tau_J << "," << d.tau_ext << "," 
                 << d.tau_cmd_total << "," << d.fric_comp_torque << "," 
                 << d.est_Vc << "," << d.est_Vv << "," << d.est_Fs << "," << d.est_Vs 
                 << ","<<d.energy<<","<<d.energy_cyclic<<","<<d.mode<<"\n";
        }
        file.close();
        cout << "Data save complete." << endl;
    } else {
        cerr << "Error opening file: " << filename << endl;
    }
}

void shutdown_gracefully(int signal) 
{
  g_run_loop = false; // 루프 종료 플래그 설정 (파일 저장을 위해 즉시 exit하지 않음)
  // rclcpp::shutdown()은 main 끝에서 호출
}
// ----------------------------------------------------------

int main(int argc, char **argv)
{
  signal(SIGINT, shutdown_gracefully);

  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("friction_estimator_joint");
  
  // 데이터 예약 (약 10분 분량)
  experiment_log.reserve(1000 * 60 * 10);

  string robot_ip = get_safe_param<string>(node, "robot_ip", "172.16.0.41");
  
  // 파라미터 로딩 (필요한 부분만 남김)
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

    robot.setLoad(Load_mass, {Load_CoM_x, Load_CoM_y, Load_CoM_z}, {0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001});
    robot.setEE({{1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1}});

    // 초기 자세 설정
    std::array<double, 7> q_goal;
    q_goal[0] = 0.0;
    q_goal[1] = 0.0;
    q_goal[2] = 0.0;
    q_goal[3] = -1.57;
    q_goal[4] = 0.0;
    q_goal[5] = 1.57;
    q_goal[6] = 0.0;

    Map<Matrix<double, 7, 1>> q_goal_eigen(q_goal.data());
    MotionGenerator motion_generator(0.1, q_goal);
    robot.control(motion_generator);
    cout << "Finished moving to initial joint configuration." << endl;
    cout << "Start Estimating Joint " << TARGET_JOINT_ID << "..." << endl;
    if(EXPERIMENT_MODE == 1) cout << "MODE: Combined (EBFC_Mixed)" << endl;
    else if(EXPERIMENT_MODE == 2) cout << "MODE: Stribeck (EBFC_Stribeck)" << endl;
    else cout << "MODE: None (Control Only)" << endl;

    double time = 0.0;
    double stabilization_time = 5.0;

    ExponentialMovingAverageFilter mafilt_vel(7, 0.99);

    // [MODIFIED] Friction Compensator 객체 생성 (두 가지 타입 모두 준비)
    std::vector<EBFC_Mixed> Friction_Compensator_Mixed(7);       // For Combined Mode
    std::vector<EBFC_Stribeck> Friction_Compensator_Stribeck(7); // For Stribeck Mode & Logging

    // 설정된 Joint ID를 0-index로 변환
    int current_estimating_joint = TARGET_JOINT_ID - 1; 
    int current_iteration{0};
    
    // 루프 제어용
    std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
    {
      // [ADDED] Graceful Shutdown Check
      if (!g_run_loop) {
          return franka::MotionFinished(franka::Torques(robot_state.tau_J));
      }

      time += period.toSec();

      // GET STATE VARIABLES  
      std::array<double, 49> mass_array = model.mass(robot_state);
      std::array<double, 7> coriolis_array = model.coriolis(robot_state);
      std::array<double, 7> gravity_array = model.gravity(robot_state);
      std::array<double, 7> gravity_tilted_array = model.gravity(robot_state, {tilted_g(0), tilted_g(1), tilted_g(2)});

      // CONVERT TO EIGEN
      Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
      Map<const Matrix<double, 7, 1>> gravity(gravity_array.data());
      Map<const Matrix<double, 7, 1>> gravity_tilted(gravity_tilted_array.data());
      Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
      Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
      Map<const Matrix<double, 7, 1>> tau_j(robot_state.tau_J.data());

      // NET JOINT TORQUE
      VectorXd tau_ext = tau_j - gravity_tilted;
      
      // MOVING AVERAGE FILTER(VELOCITY)
      mafilt_vel.push(dq);
      VectorXd dq_filtered = mafilt_vel.getresult();

      // FINAL CONTROL INPUT TO THE ROBOT
      VectorXd tau_cmd(7);

      // GAINS
      VectorXd K_vec(7), D_vec(7);
      K_vec << 3000.0, 3000.0, 2000.0, 2000.0, 1000.0, 1000.0, 500.0;
      D_vec << 50.0, 50.0, 30.0, 20.0, 10.0, 10.0, 3.0;

      // INITIAL STABILIZATION PROCESS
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

        // [MODIFIED] Friction Compensation Logic with Experiment Mode
        double tau_friction_comp = 0.0;
        double est_Vc = 0.0, est_Vv = 0.0, est_Fs = 0.0, est_Vs = 0.0;
        double Energy = 0.0, Energy_cyclic = 0.0;
        double current_dq = dq(current_estimating_joint);
        double current_tau_ext = -tau_ext(current_estimating_joint);
        double current_dq_filt = dq_filtered(current_estimating_joint);

        // Smooth sign function for compensation
        double smooth_sign = std::tanh(20.0 * current_dq);

        if (EXPERIMENT_MODE == 1) // Combined Mode (using EBFC_Mixed)
        {
            double prev_E = Friction_Compensator_Mixed[current_estimating_joint].getEnergyCyclic();
            
            // Run Estimator
            Friction_Compensator_Mixed[current_estimating_joint].run(current_dq, current_tau_ext, current_dq_filt, period.toSec());
            
            // Get Parameters
            est_Vc = Friction_Compensator_Mixed[current_estimating_joint].getCoulombFrictionCoeff();
            est_Vv = Friction_Compensator_Mixed[current_estimating_joint].getViscousFrictionCoeff();
            Energy = Friction_Compensator_Mixed[current_estimating_joint].getEnergy();
            Energy_cyclic = Friction_Compensator_Mixed[current_estimating_joint].getEnergyCyclic();
            
            // Calculate Compensation (Combined Model)
            tau_friction_comp = est_Vv * current_dq + est_Vc * smooth_sign;
            
            // Console Output on Update
            if (Friction_Compensator_Mixed[current_estimating_joint].getEnergyCyclic() != prev_E) {
                 cout << "Iter [" << ++current_iteration << "] Mixed - Vc: " << est_Vc << ", Vv: " << est_Vv << endl;
            }
        }
        else 
        {
            double prev_E = Friction_Compensator_Stribeck[current_estimating_joint].getEnergyCyclic();
            
            // Run Estimator
            Friction_Compensator_Stribeck[current_estimating_joint].run(current_dq, current_tau_ext, current_dq_filt, period.toSec());
            
            // Get Parameters
            // Note: Assuming EBFC_Stribeck class has these getter names
            est_Vc = Friction_Compensator_Stribeck[current_estimating_joint].getCoulombFrictionCoeff();
            est_Vv = Friction_Compensator_Stribeck[current_estimating_joint].getViscousFrictionCoeff();
            est_Fs = Friction_Compensator_Stribeck[current_estimating_joint].getStribeckFrictionCoeff();
            est_Vs = Friction_Compensator_Stribeck[current_estimating_joint].getStribeckVelocity();
            Energy = Friction_Compensator_Stribeck[current_estimating_joint].getEnergy();
            Energy_cyclic = Friction_Compensator_Stribeck[current_estimating_joint].getEnergyCyclic();

            double stribeck_term = 0.0;
            if(est_Vs > 1e-4) stribeck_term = est_Fs * std::exp(-std::pow(current_dq/est_Vs, 2));
            tau_friction_comp = est_Vv * current_dq + (est_Vc + stribeck_term) * smooth_sign;

            if (EXPERIMENT_MODE == 0) tau_friction_comp = 0.0; // No Compensation Mode Override, but Energy Cyclic은 계속 계산해서 로그에 남김

            // Console Output on Update
            if (Friction_Compensator_Stribeck[current_estimating_joint].getEnergyCyclic() != prev_E) {
                 cout << "Iter [" << ++current_iteration << "] Stribeck - Vc: " << est_Vc << ", Fs: " << est_Fs << endl;
            }
        }

        // Apply Compensation Torque
        tau_controller(current_estimating_joint) = tau_friction_comp;
        tau_cmd += tau_controller;

        // [ADDED] Data Logging
        LogData data;
        data.time = time;
        data.q = q(current_estimating_joint);
        data.dq = current_dq;
        data.tau_J = tau_j(current_estimating_joint);
        data.tau_ext = tau_ext(current_estimating_joint);
        data.tau_cmd_total = tau_cmd(current_estimating_joint);
        data.fric_comp_torque = tau_friction_comp;
        data.est_Vc = est_Vc;
        data.est_Vv = est_Vv;
        data.est_Fs = est_Fs;
        data.est_Vs = est_Vs;
        data.energy = Energy;
        data.energy_cyclic = Energy_cyclic;
        data.mode = EXPERIMENT_MODE;
        experiment_log.push_back(data);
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

  // [ADDED] Save Data on Exit
  save_data_to_csv();

  rclcpp::shutdown();
  return 0;
}