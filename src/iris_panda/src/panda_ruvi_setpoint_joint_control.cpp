/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks       Integrated custom NMF & UVI logic with Setpoint Regulation,
                SMC Boundary Layer Smoothing, Memory-buffered Logging, 
                Exception-safe File Saving, and Disturbance Observer (DOB).
 \file          panda_forcecontrol.cpp
 \author        Joong-Ku Lee
 \date          NOV 07, 2024 (Updated with DOB)
 *********************************************************************/

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <atomic>
#include <csignal>
#include <fstream>
#include <thread>
#include <vector>
#include <cmath> 

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <unsupported/Eigen/MatrixFunctions>

typedef Eigen::Matrix<double, 6, 1> Vector6d;
typedef Eigen::Matrix<double, 7, 1> Vector7d;

#include <tf2_eigen/tf2_eigen.hpp>

// FRANKA
#include <franka/robot.h>
#include <franka/robot_state.h>
#include <franka/model.h>
#include <franka/exception.h>
#include <franka/rate_limiting.h>

// ROS 2
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/bool.hpp"
#include <std_msgs/msg/float64_multi_array.hpp>
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/joy.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"

// CUSTOM
#include "examples_common.h"
#include "GravityCompensator.h"
#include "iris_mathlib.h"
#include "MovingAverageFilter.h" 

#include <sstream>
#include <iomanip>
#include <algorithm>

using namespace std;
using namespace Eigen;

std::atomic_bool panda_shutdown_requested{false};
FILE *pfile;

void shutdown_gracefully(int signal) 
{
    panda_shutdown_requested = true;
    if (rclcpp::ok()) {
        rclcpp::shutdown();
    }
}

bool ft_ready{false};
Vector3d ext_force{0,0,0}, ext_torque{0,0,0};
Vector3d ext_force_compensated{0,0,0}, ext_torque_compensated{0,0,0};
void callback_wrench(const geometry_msgs::msg::WrenchStamped::ConstSharedPtr msg) 
{
    ft_ready = true;
    ext_force << msg->wrench.force.x, msg->wrench.force.y, msg->wrench.force.z;
    ext_torque << msg->wrench.torque.x, msg->wrench.torque.y, msg->wrench.torque.z;
}

// ================= 로깅을 위한 데이터 구조체 (98 columns) =================
struct LogData {
    std::array<double, 7> q_desired, q, dq, dq_error; 
    std::array<double, 7> mass_uvi, mass_diag_uvi;
    std::array<double, 7> ddq_error_filt, ddq_error_raw;
    std::array<double, 7> f_hard, f_smooth, f_uvi_only, f_ruvi_only, tau_cmd, tau_dob; // tau_dob 추가
};
// =========================================================================

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("panda_tracking_joint_control");

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);

    signal(SIGINT, shutdown_gracefully);

    string robot_ip = get_safe_param<string>(node, "robot_ip", "192.168.50.221");
    std::vector<std::string> joint_names = get_safe_param<std::vector<std::string>>(node, "joint_names", {"panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"});

    // ================= 런치 파일 파라미터 연동 =================
    int trajectory_mode = get_safe_param<int>(node, "trajectory_mode", 2); 
    
    int enable_smc_int = get_safe_param<int>(node, "enable_smc", 0); 
    bool enable_smc = (enable_smc_int == 1);

    int enable_uvi_int = get_safe_param<int>(node, "enable_uvi", 1); 
    int enable_ruvi_int = get_safe_param<int>(node, "enable_ruvi", 1);
    bool enable_uvi = (enable_uvi_int == 1); 
    bool enable_ruvi = (enable_ruvi_int == 1);

    int use_diag_mass_int = get_safe_param<int>(node, "use_diag_mass", 1);
    bool use_diag_mass = (use_diag_mass_int == 1);

    // [DOB 파라미터 추가]
    int enable_dob_int = get_safe_param<int>(node, "enable_dob", 0);
    bool enable_dob = (enable_dob_int == 1);

    double joint_sine_freq = get_safe_param<double>(node, "joint_sine_freq", 2.5);
    double joint_sine_scale = get_safe_param<double>(node, "joint_sine_scale", 1.0);
    
    double square_size = get_safe_param<double>(node, "square_size", 0.06);
    double square_t_edge = get_safe_param<double>(node, "square_t_edge", 0.2);

    double step_interval = get_safe_param<double>(node, "step_interval", 3.0);
    std::vector<double> step_target_vec = get_safe_param<std::vector<double>>(node, "joint_step_target", {0.1, -0.1, 0.1, -0.1, 0.05, -0.05, 0.0});
    Vector7d q_step_target = Map<const Matrix<double, 7, 1>>(step_target_vec.data());

    // ================= 자동 파일 이름 생성 =================
    std::stringstream file_name_ss;
    file_name_ss << "/home/iris/ros2/HS_ws/Data/Joint_Setpoint_test/"; 

    if (trajectory_mode == 0) {
        std::stringstream tmp_ss;
        tmp_ss << std::fixed << std::setprecision(1) << joint_sine_freq;
        std::string freq_str = tmp_ss.str();
        std::replace(freq_str.begin(), freq_str.end(), '.', 'p'); 
        file_name_ss << "JointSine_Freq" << freq_str;
    } else if (trajectory_mode == 1) {
        std::stringstream tmp_ss;
        tmp_ss << std::fixed << std::setprecision(2) << square_t_edge;
        std::string t_edge_str = tmp_ss.str();
        std::replace(t_edge_str.begin(), t_edge_str.end(), '.', 'p'); 
        file_name_ss << "CartSquare_tEdge" << t_edge_str;
    } else if (trajectory_mode == 2) {
        std::stringstream step_ss;
        
        std::stringstream tmp_interval;
        tmp_interval << std::fixed << std::setprecision(1) << step_interval;
        std::string interval_str = tmp_interval.str();
        std::replace(interval_str.begin(), interval_str.end(), '.', 'p');
        
        step_ss << "Setpoint_Step" << interval_str << "s_Tgt";
        
        for(int i = 0; i < 7; i++) {
            std::stringstream tmp_tgt;
            tmp_tgt << std::fixed << std::setprecision(3) << q_step_target(i);
            std::string tgt_str = tmp_tgt.str();
            
            tgt_str.erase(tgt_str.find_last_not_of('0') + 1, std::string::npos);
            if(!tgt_str.empty() && tgt_str.back() == '.') {
                tgt_str.pop_back();
            }
            if(tgt_str == "-0") tgt_str = "0";
            
            std::replace(tgt_str.begin(), tgt_str.end(), '.', 'p');
            step_ss << "_" << tgt_str; 
        }
        file_name_ss << step_ss.str();
    }

    // 제어기 구분을 위한 Suffix
    if (enable_smc) {
        file_name_ss << "_SMC";
    } else if (!enable_uvi) {
        file_name_ss << "_PD";
    } else {
        if (enable_ruvi) file_name_ss << "_RUVI";
        else             file_name_ss << "_UVI";

        if (use_diag_mass) file_name_ss << "_Diag";
        else               file_name_ss << "_Full";
    }
    
    // DOB가 켜져 있으면 Suffix 추가
    if (enable_dob) {
        file_name_ss << "_DOB";
    }
    
    std::string file_name = file_name_ss.str() + ".dat";
    
    // ================= 메모리 버퍼 및 제어 변수 선언 =================
    std::vector<LogData> log_buffer;
    log_buffer.reserve(50000); 
    
    long long num_samples = 0;
    Vector7d sum_sq_error = Vector7d::Zero();
    Vector7d max_overshoot = Vector7d::Zero();

    std::thread spin_thread; 

    try
    {
        franka::Robot robot(robot_ip.c_str(), franka::RealtimeConfig::kIgnore);
        robot.automaticErrorRecovery();
        franka::Model model = robot.loadModel();

        robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});
        robot.setEE({0, 0, 1, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1});
        robot.setK({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
        
        std::array<double, 7> q_goal = {{0, -0.4204836873740345, 0, -2.065243645042001, 0, 1.6994223888686217, 0}};
        MotionGenerator motion_generator(0.09, q_goal);
        robot.control(motion_generator);
        cout << "Finished moving to initial joint configuration." << endl;

        franka::RobotState initial_state = robot.readOnce();
        Vector7d q_init = Map<const Matrix<double, 7, 1>>(initial_state.q.data());
        Affine3d initial_transform(Matrix4d::Map(initial_state.O_T_EE.data()));
        Vector3d initial_position(initial_transform.translation());

        MovingAverageFilter mafilt_ddq_error(7, 0.5);

        double time = 0.0;
        bool init = true;
        int loop_counter = 0;

        Vector7d q_desired, dq_desired, ddq_desired;
        Vector7d dq_error, dq_error_prev, dq_error_prev_raw, ddq_error_filtered, ddq_error_NM_filtered;
        Vector7d dq_desired_prev = Vector7d::Zero();
        Vector7d joint_mag;
        
        dq_error_prev.setZero();
        dq_error_prev_raw.setZero();
        q_desired.setZero(); dq_desired.setZero(); ddq_desired.setZero();
        
        Vector7d q_desired_prev_step = q_init;
        Vector7d step_direction = Vector7d::Zero();

        // ================= 기존 제어 게인 및 UVI 파라미터 세팅 =================
        double pd_gain_scale = 1.0;
        if (!enable_smc && enable_uvi) {
            pd_gain_scale = 1.5; 
        }

        Vector7d K_vec; 
        K_vec << 600.0, 600.0, 600.0, 600.0, 250.0, 180.0, 50.0;
        K_vec = K_vec * pd_gain_scale; 
        Matrix<double, 7, 7> K_mat = K_vec.asDiagonal();

        Vector7d D_vec; 
        D_vec << 40.0, 40.0, 40.0, 40.0, 10.0, 7.0, 1.5;
        D_vec = D_vec * pd_gain_scale; 
        Matrix<double, 7, 7> D_mat = D_vec.asDiagonal();
        
        double uvi_param = enable_uvi ? 1.3 : 0.0; 
        Vector7d VI_vec; VI_vec << uvi_param, uvi_param, uvi_param, uvi_param, 1.0*uvi_param, 1.0*uvi_param, 0.9*uvi_param;

        Vector7d epsilon;
        epsilon << 0.005, 0.5, 0.005, 0.005, 0.005, 0.05, 0.005;

        // ================= SMC 전용 파라미터 세팅 =================
        Vector7d Lambda_vec; Lambda_vec << 10.0, 10.0, 10.0, 10.0, 5.0, 5.0, 3.0; 
        Matrix<double, 7, 7> Lambda_mat = Lambda_vec.asDiagonal();
        
        Vector7d K_smc_vec; K_smc_vec << 3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 1; 
        double smc_phi = 0.1; 

        // ================= 초안전(Ultra-safe) DOB 전용 변수 =================
        Vector7d z_dob = Vector7d::Zero();
        Vector7d d_est = Vector7d::Zero();
        Vector7d tau_prev = Vector7d::Zero();

        // [핵심 1] 실제보다 넉넉하게 잡은 고정 공칭 관성 (발산 절대 불가)
        Vector7d Jn;
        Jn << 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 0.5; // 4번 축에 무거운 3.0 적용하여 둔감하게 만듦

        // [핵심 2] 대역폭을 10 rad/s (약 1.5Hz)로 대폭 낮춰서 궤적 개입을 원천 차단
        double g_dob = 10.0; 
        double dt = 0.001;
        double alpha_dob = std::exp(-g_dob * dt);
        double beta_dob = 1.0 - alpha_dob;


        std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
        {
            if (panda_shutdown_requested) return franka::MotionFinished(franka::Torques({0, 0, 0, 0, 0, 0, 0}));
            
            double dt = period.toSec();
            if (dt == 0.0) dt = 0.001;
            time += dt;

            std::array<double, 49> mass_array = model.mass(robot_state);
            std::array<double, 7> coriolis_array = model.coriolis(robot_state);
            std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);

            Map<const Matrix<double, 7, 7>> mass(mass_array.data());
            Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
            Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
            Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
            Map<const Matrix<double, 6, 7>> jacobian(jacobian_array.data());

            if (init) {
                q_desired = q_init;
                dq_desired_prev.setZero();
                q_desired_prev_step = q_init;
                
                // // 제어 시작 시점의 질량 대각 성분만 상수로 고정 (커플링 배제)
                // Mn_nom = mass.diagonal(); 
                // dq_prev_dob = dq;
            }

            // 1. 목표 궤적 생성
            if (trajectory_mode == 0) {
                joint_mag << -0.015, -0.015, -0.015, 0.015, -0.015, 0.015, -0.015; 
                if(time <= 10.0){
                    for(int i=0; i<5; i++){
                        q_desired(i) = q_init(i) + joint_sine_scale * joint_mag(i) * sin(2 * M_PI * joint_sine_freq * time);
                        dq_desired(i) = joint_sine_scale * joint_mag(i) * 2 * M_PI * joint_sine_freq * cos(2 * M_PI * joint_sine_freq * time);
                    }
                    for(int i=5; i<7; i++){
                        q_desired(i) = q_init(i) - joint_sine_scale * joint_mag(i) * sin(2 * M_PI * joint_sine_freq * time);
                        dq_desired(i) = -joint_sine_scale * joint_mag(i) * 2 * M_PI * joint_sine_freq * cos(2 * M_PI * joint_sine_freq * time);
                    }
                } else {
                    dq_desired.setZero(); 
                    panda_shutdown_requested = true;
                }
            } else if (trajectory_mode == 1) {
                double T_total = square_t_edge * 4.0; 
                double t_cycle = fmod(time, T_total);
                int edge_idx = (int)(t_cycle / square_t_edge);
                double t_local = t_cycle - edge_idx * square_t_edge;

                double L = square_size;
                double s = L * (t_local / square_t_edge - 1.0 / (2.0 * M_PI) * sin(2.0 * M_PI * t_local / square_t_edge));
                double v = (L / square_t_edge) * (1.0 - cos(2.0 * M_PI * t_local / square_t_edge));
                
                Vector3d p_desired = initial_position; 
                Vector3d v_desired = Vector3d::Zero();

                if (edge_idx == 0) { p_desired(0) = initial_position(0) - L/2.0 + s; p_desired(1) = initial_position(1) - L/2.0; v_desired(0) = v; } 
                else if (edge_idx == 1) { p_desired(0) = initial_position(0) + L/2.0; p_desired(1) = initial_position(1) - L/2.0 + s; v_desired(1) = v; } 
                else if (edge_idx == 2) { p_desired(0) = initial_position(0) + L/2.0 - s; p_desired(1) = initial_position(1) + L/2.0; v_desired(0) = -v; } 
                else if (edge_idx == 3) { p_desired(0) = initial_position(0) - L/2.0; p_desired(1) = initial_position(1) + L/2.0 - s; v_desired(1) = -v; }

                Eigen::MatrixXd jacobian_matxd = jacobian;
                Eigen::MatrixXd jacobian_pinv = jacobian_matxd.completeOrthogonalDecomposition().pseudoInverse();
                VectorXd twist_desired = VectorXd::Zero(6);
                twist_desired.head(3) = v_desired; 

                dq_desired = jacobian_pinv * twist_desired;
                q_desired = q_desired + dq_desired * dt;
                
            } else if (trajectory_mode == 2) {
                int phase = (int)(time / step_interval);
                if (phase % 2 == 0) q_desired = q_init;
                else                q_desired = q_init + q_step_target;
                
                dq_desired.setZero();
            }

            ddq_desired = (dq_desired - dq_desired_prev) / dt;
            dq_desired_prev = dq_desired;

            // 2. Error 정의 및 Overshoot 계산
            Vector7d joint_error = q_desired - q;
            dq_error = dq_desired - dq;

            sum_sq_error += joint_error.cwiseProduct(joint_error);
            num_samples++;

            if (trajectory_mode == 2) {
                if ((q_desired - q_desired_prev_step).norm() > 1e-5) {
                    for(int i = 0; i < 7; ++i) {
                        step_direction(i) = (q_desired(i) > q_desired_prev_step(i)) ? 1.0 : ((q_desired(i) < q_desired_prev_step(i)) ? -1.0 : 0.0);
                    }
                    q_desired_prev_step = q_desired;
                }
                for (int i = 0; i < 7; ++i) {
                    if (step_direction(i) != 0.0) {
                        double current_overshoot = (q(i) - q_desired(i)) * step_direction(i);
                        if (current_overshoot > max_overshoot(i)) {
                            max_overshoot(i) = current_overshoot;
                        }
                    }
                }
            }

            // 3. 커스텀 필터링 적용 (가속도 에러 도출)
            Vector7d raw_ddq_error = (dq_error - dq_error_prev_raw) / dt;
            dq_error_prev_raw = dq_error;

            Vector7d dq_error_temp = dq_error;
            mafilt_ddq_error.NMF(dq_error_temp, dq_error_prev, dt);
            ddq_error_NM_filtered = mafilt_ddq_error.get_NMF_result();
            mafilt_ddq_error.push(ddq_error_NM_filtered);

            ddq_error_filtered = ddq_error_NM_filtered;

            dq_error_prev = dq_error;

            Matrix<double, 7, 7> mass_diag = mass.diagonal().asDiagonal();
            Vector7d mass_uvi = mass * ddq_error_filtered; 
            Vector7d mass_diag_uvi = mass_diag * ddq_error_filtered; 
            Vector7d Used_mass_uvi = use_diag_mass ? mass_diag_uvi : mass_uvi;

            Vector7d f_hard = Vector7d::Zero();
            Vector7d f_smooth = Vector7d::Zero();
            Vector7d f_uvi_only = Vector7d::Zero();
            Vector7d f_ruvi_only = Vector7d::Zero();

            // 4. 추가 제어기 분기 (SMC vs UVI)
            if (enable_smc) {
                Vector7d s = dq_error + Lambda_mat * joint_error;
                
                for(int i = 0; i < 7; i++) {
                    f_hard(i) = K_smc_vec(i) * (s(i) > 0 ? 1.0 : (s(i) < 0 ? -1.0 : 0.0));
                    double sat_s = std::max(-1.0, std::min(1.0, s(i) / smc_phi));
                    f_smooth(i) = K_smc_vec(i) * sat_s;
                }
                
                f_uvi_only.setZero();
                f_ruvi_only.setZero();

            } else {
                double lower_bound_val = -0.9 * enable_ruvi; 
                
                Vector7d v_eps; 
                v_eps << 0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.1; 
                v_eps = v_eps * 5;

                for(int i = 0; i < 7; i++){
                    double switching_var = dq_error(i) * Used_mass_uvi(i);
                    double v_err_abs = std::abs(dq_error(i));

                    if (switching_var > 0) f_hard(i) = VI_vec(i) * Used_mass_uvi(i);
                    else                   f_hard(i) = lower_bound_val * VI_vec(i) * Used_mass_uvi(i);

                    double alpha_dir = (switching_var > 0) ? 1.0 : lower_bound_val;

                    double deadzone_factor = 0.0;
                    if (v_err_abs >= v_eps(i)) {
                        deadzone_factor = 1.0; 
                    } else {
                        deadzone_factor = v_err_abs / v_eps(i);
                    }

                    double final_alpha = alpha_dir * deadzone_factor;
                    f_smooth(i) = final_alpha * VI_vec(i) * Used_mass_uvi(i);

                    if (alpha_dir > 0) {
                        f_uvi_only(i) = f_smooth(i);
                        f_ruvi_only(i) = 0.0;
                    } else {
                        f_uvi_only(i) = 0.0;
                        f_ruvi_only(i) = f_smooth(i);
                    }
                }
            }

            // 필터링된 '실제 가속도(ddq_act)' 역산
            Vector7d ddq_act_filtered = ddq_desired - ddq_error_filtered;

            // ==============================================================
            // 5. Ultra-Safe Velocity-based DOB (No Acceleration, No Dynamic Mass)
            // ==============================================================
            if (enable_dob) {
                for (int i = 0; i < 7; ++i) {
                    // 상태 변수 z를 위한 입력 계산 (제어 토크 + 모멘텀)
                    double u_filter = tau_prev(i) + g_dob * Jn(i) * dq(i);
                    
                    // Exact Discretization 1차 필터
                    z_dob(i) = alpha_dob * z_dob(i) + beta_dob * u_filter;
                    
                    // 외란 추정 (수학적으로 d_est는 "실제 외란의 음수(-d_ext)"를 의미하게 됩니다)
                    double d_raw = z_dob(i) - g_dob * Jn(i) * dq(i);
                    
                    // [핵심 3] 출력 제한 (Saturation): 4번 축이 폭주하지 못하도록 10Nm로 컷!
                    d_est(i) = std::max(-10.0, std::min(10.0, d_raw));
                }
            } else {
                d_est.setZero();
                z_dob.setZero();
            }

            // 6. 최종 토크 계산 
            // d_est가 음수(-d_ext)이므로, '더하기(+)'를 해야 실제 외란을 상쇄하는 올바른 방향이 됩니다.
            Vector7d tau_controller = K_mat * joint_error + D_mat * dq_error + f_smooth + d_est;
            
            // 다음 루프를 위한 상태 업데이트
            tau_prev = tau_controller; 
            
            // 중력 및 코리올리 보상 더하여 최종 명령 인가
            Vector7d tau_cmd = coriolis + tau_controller;


            // 7. 실시간 메모리 버퍼에 데이터 푸시
            LogData current_data;
            for(int i=0; i<7; i++) {
                current_data.q_desired[i] = q_desired(i);
                current_data.q[i] = q(i);
                current_data.dq[i] = dq(i);                  
                current_data.dq_error[i] = dq_error(i);      
                current_data.mass_uvi[i] = mass_uvi(i);
                current_data.mass_diag_uvi[i] = mass_diag_uvi(i);
                current_data.ddq_error_filt[i] = ddq_error_filtered(i);
                current_data.ddq_error_raw[i] = raw_ddq_error(i);
                current_data.f_hard[i] = f_hard(i);
                current_data.f_smooth[i] = f_smooth(i);
                current_data.f_uvi_only[i] = f_uvi_only(i);
                current_data.f_ruvi_only[i] = f_ruvi_only(i);
                current_data.tau_cmd[i] = tau_cmd(i);
                current_data.tau_dob[i] = d_est(i); // DOB 로그 저장
            }
            log_buffer.push_back(current_data);

            init = false;
            loop_counter++;

            std::array<double, 7> tau_cmd_array{};
            VectorXd::Map(&tau_cmd_array[0], 7) = tau_cmd;
            return franka::limitRate(franka::kMaxTorqueRate, tau_cmd_array, robot_state.tau_J_d);
        };

        spin_thread = std::thread([&]() { executor.spin(); });
        robot.control(torque_impedance_control_callback, true, franka::kMaxCutoffFrequency);
        
        if (num_samples > 0) {
            Vector7d rmse = (sum_sq_error / static_cast<double>(num_samples)).cwiseSqrt();
            
            cout << "\n\n================ EXPERIMENT SUMMARY ================" << endl;
            if (trajectory_mode == 0)      cout << "Mode      : Joint Sine" << endl;
            else if (trajectory_mode == 1) cout << "Mode      : Cartesian Square" << endl;
            else                           cout << "Mode      : Setpoint Regulation (Step)" << endl;
            
            cout << "Control   : ";
            if (enable_smc) cout << "SMC ON" << endl;
            else if (!enable_uvi) cout << "PD Only" << endl;
            else {
                if (enable_ruvi) cout << "RUVI ON" << endl;
                else             cout << "UVI ON" << endl;
                cout << "Mass Type : " << (use_diag_mass ? "Diagonal Only" : "Full Matrix (Coupled)") << endl;
            }
            
            // if (enable_dob) cout << "Observer  : DOB ON (Cut-off " << g_dob << " rad/s)" << endl;
            
            cout << "Total Time: " << (num_samples * 0.001) << " sec (" << num_samples << " samples)" << endl;
            cout << "----------------------------------------------------" << endl;
            
            printf("%-10s | %-15s | %-15s\n", "Joint", "RMSE [rad]", "Max Overshoot [rad]");
            printf("----------------------------------------------------\n");
            for(int i = 0; i < 7; ++i){
                if (trajectory_mode == 2) printf("Joint %d    | %-15.6f | %-15.6f\n", i+1, rmse(i), max_overshoot(i));
                else                      printf("Joint %d    | %-15.6f | N/A (Step Mode Only)\n", i+1, rmse(i));
            }
            cout << "====================================================\n\n" << endl;
        }

        panda_shutdown_requested = true;
        if (rclcpp::ok()) {
            rclcpp::shutdown(); 
        }
        if (spin_thread.joinable()) {
            spin_thread.join();
        }

    } 
    catch (const franka::Exception &ex) { 
        cout << "\n[ERROR] Franka Exception Caught: " << ex.what() << endl;
        cout << "제어기가 발산하거나 에러가 발생했습니다. 지금까지 버퍼에 수집된 데이터를 저장합니다..." << endl;
        
        if (!log_buffer.empty()) {
            auto last_data = log_buffer.back(); 
            int culprit_joint = 0;
            double max_torque = 0.0;
            double max_acc_err = 0.0;
            int acc_culprit_joint = 0;

            for (int i = 0; i < 7; i++) {
                if (std::abs(last_data.tau_cmd[i]) > max_torque) {
                    max_torque = std::abs(last_data.tau_cmd[i]);
                    culprit_joint = i + 1; 
                }
                if (std::abs(last_data.ddq_error_raw[i]) > max_acc_err) {
                    max_acc_err = std::abs(last_data.ddq_error_raw[i]);
                    acc_culprit_joint = i + 1;
                }
            }
            cout << "\n================ DIVERGENCE ANALYSIS ================" << endl;
            cout << "발산 직전 최대 토크 발생 : Joint " << culprit_joint << " (" << max_torque << " Nm)" << endl;
            cout << "발산 직전 최대 가속 진동 : Joint " << acc_culprit_joint << " (" << max_acc_err << " rad/s^2)" << endl;
            cout << "=====================================================" << endl;
        }

        panda_shutdown_requested = true;
        if (rclcpp::ok()) {
            rclcpp::shutdown(); 
        }
        if (spin_thread.joinable()) {
            spin_thread.join();
        }
    } 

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
                for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.tau_dob[i]); // 로그에 반영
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










// /*********************************************************************
//  Interactive Robotic Systems Lab
//  Korea Advanced Institute of Science and Technology
//  Prof. JeeHwan Ryu
//  *********************************************************************
//  \remarks       Integrated custom NMF & UVI logic with Setpoint Regulation,
//                 SMC Boundary Layer Smoothing, Memory-buffered Logging, 
//                 and Exception-safe File Saving (Thread-Safe).
//  \file          panda_forcecontrol.cpp
//  \author        Joong-Ku Lee
//  \date          NOV 07, 2024 (Updated)
//  *********************************************************************/

// #include <chrono>
// #include <functional>
// #include <memory>
// #include <string>
// #include <atomic>
// #include <csignal>
// #include <fstream>
// #include <thread>
// #include <vector>
// #include <cmath> // std::max, std::min 추가

// #include <Eigen/Core>
// #include <Eigen/Dense>
// #include <Eigen/Geometry>
// #include <Eigen/QR>
// #include <unsupported/Eigen/MatrixFunctions>

// typedef Eigen::Matrix<double, 6, 1> Vector6d;
// typedef Eigen::Matrix<double, 7, 1> Vector7d;

// #include <tf2_eigen/tf2_eigen.hpp>

// // FRANKA
// #include <franka/robot.h>
// #include <franka/robot_state.h>
// #include <franka/model.h>
// #include <franka/exception.h>
// #include <franka/rate_limiting.h>

// // ROS 2
// #include "rclcpp/rclcpp.hpp"
// #include "std_msgs/msg/string.hpp"
// #include "std_msgs/msg/bool.hpp"
// #include <std_msgs/msg/float64_multi_array.hpp>
// #include "sensor_msgs/msg/joint_state.hpp"
// #include "sensor_msgs/msg/joy.hpp"
// #include "geometry_msgs/msg/wrench_stamped.hpp"

// // CUSTOM
// #include "examples_common.h"
// #include "GravityCompensator.h"
// #include "iris_mathlib.h"
// #include "MovingAverageFilter.h" 

// #include <sstream>
// #include <iomanip>
// #include <algorithm>

// using namespace std;
// using namespace Eigen;

// std::atomic_bool panda_shutdown_requested{false};
// FILE *pfile;

// void shutdown_gracefully(int signal) 
// {
//     panda_shutdown_requested = true;
//     if (rclcpp::ok()) {
//         rclcpp::shutdown();
//     }
// }

// bool ft_ready{false};
// Vector3d ext_force{0,0,0}, ext_torque{0,0,0};
// Vector3d ext_force_compensated{0,0,0}, ext_torque_compensated{0,0,0};
// void callback_wrench(const geometry_msgs::msg::WrenchStamped::ConstSharedPtr msg) 
// {
//     ft_ready = true;
//     ext_force << msg->wrench.force.x, msg->wrench.force.y, msg->wrench.force.z;
//     ext_torque << msg->wrench.torque.x, msg->wrench.torque.y, msg->wrench.torque.z;
// }

// // ================= 로깅을 위한 데이터 구조체 (91 columns) =================
// struct LogData {
//     std::array<double, 7> q_desired, q, dq, dq_error; 
//     std::array<double, 7> mass_uvi, mass_diag_uvi;
//     std::array<double, 7> ddq_error_filt, ddq_error_raw;
//     std::array<double, 7> f_hard, f_smooth, f_uvi_only, f_ruvi_only, tau_cmd;
// };
// // =========================================================================

// int main(int argc, char *argv[])
// {
//     rclcpp::init(argc, argv);
//     auto node = rclcpp::Node::make_shared("panda_tracking_joint_control");

//     rclcpp::executors::MultiThreadedExecutor executor;
//     executor.add_node(node);

//     signal(SIGINT, shutdown_gracefully);

//     string robot_ip = get_safe_param<string>(node, "robot_ip", "192.168.50.221");
//     std::vector<std::string> joint_names = get_safe_param<std::vector<std::string>>(node, "joint_names", {"panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"});

//     // ================= 런치 파일 파라미터 연동 =================
//     int trajectory_mode = get_safe_param<int>(node, "trajectory_mode", 2); 
    
//     int enable_smc_int = get_safe_param<int>(node, "enable_smc", 0); 
//     bool enable_smc = (enable_smc_int == 1);

//     int enable_uvi_int = get_safe_param<int>(node, "enable_uvi", 1); 
//     int enable_ruvi_int = get_safe_param<int>(node, "enable_ruvi", 1);
//     bool enable_uvi = (enable_uvi_int == 1); 
//     bool enable_ruvi = (enable_ruvi_int == 1);

//     int use_diag_mass_int = get_safe_param<int>(node, "use_diag_mass", 1);
//     bool use_diag_mass = (use_diag_mass_int == 1);

//     double joint_sine_freq = get_safe_param<double>(node, "joint_sine_freq", 2.5);
//     double joint_sine_scale = get_safe_param<double>(node, "joint_sine_scale", 1.0);
    
//     double square_size = get_safe_param<double>(node, "square_size", 0.06);
//     double square_t_edge = get_safe_param<double>(node, "square_t_edge", 0.2);

//     double step_interval = get_safe_param<double>(node, "step_interval", 3.0);
//     std::vector<double> step_target_vec = get_safe_param<std::vector<double>>(node, "joint_step_target", {0.1, -0.1, 0.1, -0.1, 0.05, -0.05, 0.0});
//     Vector7d q_step_target = Map<const Matrix<double, 7, 1>>(step_target_vec.data());

//     // ================= 자동 파일 이름 생성 =================
//     std::stringstream file_name_ss;
//     file_name_ss << "/home/iris/ros2/HS_ws/Data/Joint_Setpoint_test/"; 

//     if (trajectory_mode == 0) {
//         std::stringstream tmp_ss;
//         tmp_ss << std::fixed << std::setprecision(1) << joint_sine_freq;
//         std::string freq_str = tmp_ss.str();
//         std::replace(freq_str.begin(), freq_str.end(), '.', 'p'); 
//         file_name_ss << "JointSine_Freq" << freq_str;
//     } else if (trajectory_mode == 1) {
//         std::stringstream tmp_ss;
//         tmp_ss << std::fixed << std::setprecision(2) << square_t_edge;
//         std::string t_edge_str = tmp_ss.str();
//         std::replace(t_edge_str.begin(), t_edge_str.end(), '.', 'p'); 
//         file_name_ss << "CartSquare_tEdge" << t_edge_str;
//     } else if (trajectory_mode == 2) {
//         std::stringstream step_ss;
        
//         std::stringstream tmp_interval;
//         tmp_interval << std::fixed << std::setprecision(1) << step_interval;
//         std::string interval_str = tmp_interval.str();
//         std::replace(interval_str.begin(), interval_str.end(), '.', 'p');
        
//         step_ss << "Setpoint_Step" << interval_str << "s_Tgt";
        
//         for(int i = 0; i < 7; i++) {
//             std::stringstream tmp_tgt;
//             tmp_tgt << std::fixed << std::setprecision(3) << q_step_target(i);
//             std::string tgt_str = tmp_tgt.str();
            
//             tgt_str.erase(tgt_str.find_last_not_of('0') + 1, std::string::npos);
//             if(!tgt_str.empty() && tgt_str.back() == '.') {
//                 tgt_str.pop_back();
//             }
//             if(tgt_str == "-0") tgt_str = "0";
            
//             std::replace(tgt_str.begin(), tgt_str.end(), '.', 'p');
//             step_ss << "_" << tgt_str; 
//         }
//         file_name_ss << step_ss.str();
//     }

//     // 제어기 구분을 위한 Suffix
//     if (enable_smc) {
//         file_name_ss << "_SMC";
//     } else if (!enable_uvi) {
//         file_name_ss << "_PD";
//     } else {
//         if (enable_ruvi) file_name_ss << "_RUVI";
//         else             file_name_ss << "_UVI";

//         if (use_diag_mass) file_name_ss << "_Diag";
//         else               file_name_ss << "_Full";
//     }
    
//     std::string file_name = file_name_ss.str() + ".dat";
    
//     // ================= 메모리 버퍼 및 제어 변수 선언 =================
//     std::vector<LogData> log_buffer;
//     log_buffer.reserve(50000); 
    
//     long long num_samples = 0;
//     Vector7d sum_sq_error = Vector7d::Zero();
//     Vector7d max_overshoot = Vector7d::Zero();

//     std::thread spin_thread; 

//     try
//     {
//         franka::Robot robot(robot_ip.c_str(), franka::RealtimeConfig::kIgnore);
//         robot.automaticErrorRecovery();
//         franka::Model model = robot.loadModel();

//         robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
//                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
//                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
//                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});
//         robot.setEE({0, 0, 1, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1});
//         robot.setK({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
        
//         array<double, 7> q_goal = {{0, -0.4204836873740345, 0, -2.065243645042001, 0, 1.6994223888686217, 0}};
//         MotionGenerator motion_generator(0.09, q_goal);
//         robot.control(motion_generator);
//         cout << "Finished moving to initial joint configuration." << endl;

//         franka::RobotState initial_state = robot.readOnce();
//         Vector7d q_init = Map<const Matrix<double, 7, 1>>(initial_state.q.data());
//         Affine3d initial_transform(Matrix4d::Map(initial_state.O_T_EE.data()));
//         Vector3d initial_position(initial_transform.translation());

//         MovingAverageFilter mafilt_ddq_error(7, 0.5);
//         // MovingAverageFilter mafilt_ddq_error(7, 0.995);

//         double time = 0.0;
//         bool init = true;
//         int loop_counter = 0;

//         Vector7d q_desired, dq_desired, ddq_desired;
//         Vector7d dq_error, dq_error_prev, dq_error_prev_raw, ddq_error_filtered, ddq_error_NM_filtered;
//         Vector7d dq_desired_prev = Vector7d::Zero();
//         Vector7d joint_mag;
        
//         dq_error_prev.setZero();
//         dq_error_prev_raw.setZero();
//         q_desired.setZero(); dq_desired.setZero(); ddq_desired.setZero();
        
//         Vector7d q_desired_prev_step = q_init;
//         Vector7d step_direction = Vector7d::Zero();

//         // ================= 기존 제어 게인 및 UVI 파라미터 세팅 =================
//         // [수정된 부분] UVI/RUVI 동작 시에만 PD 게인을 1.5배 스케일업
//         double pd_gain_scale = 1.0;
//         if (!enable_smc && enable_uvi) {
//             // pd_gain_scale = 1.85; 
//             pd_gain_scale = 1.5; 
//         }

//         Vector7d K_vec; 
//         K_vec << 600.0, 600.0, 600.0, 600.0, 250.0, 180.0, 50.0;
//         // K_vec << 400.0, 400.0, 400.0, 400.0, 160.0, 120.0, 33.0;
//         // K_vec = K_vec * pd_gain_scale; // 스케일 팩터 적용
//         K_vec = K_vec * pd_gain_scale; // 스케일 팩터 적용
//         Matrix<double, 7, 7> K_mat = K_vec.asDiagonal();

//         Vector7d D_vec; 
//         // D_vec << 50.0, 50.0, 50.0, 50.0, 17.0, 10.0, 2.0;

//         // D_vec << 25.0, 25.0, 25.0, 25.0, 13.0, 5.0, 2.0;
//         D_vec << 40.0, 40.0, 40.0, 40.0, 10.0, 7.0, 1.5;
//         D_vec = D_vec * pd_gain_scale; // 스케일 팩터 적용
//         Matrix<double, 7, 7> D_mat = D_vec.asDiagonal();
        
//         double uvi_param = enable_uvi ? 1.3 : 0.0; 
//         Vector7d VI_vec; VI_vec << uvi_param, uvi_param, uvi_param, uvi_param, 1.0*uvi_param, 1.0*uvi_param, 0.9*uvi_param;
//         // ====================================================================

//         Vector7d epsilon;
//         epsilon << 0.005, 0.5, 0.005, 0.005, 0.005, 0.05, 0.005;

//         // ================= SMC 전용 파라미터 세팅 =================
//         Vector7d Lambda_vec; Lambda_vec << 10.0, 10.0, 10.0, 10.0, 5.0, 5.0, 3.0; // Sliding surface slope
//         Matrix<double, 7, 7> Lambda_mat = Lambda_vec.asDiagonal();
        
//         Vector7d K_smc_vec; K_smc_vec << 3.0, 3.0, 3.0, 3.0, 2.0, 2.0, 1; // SMC Robust Switching Gain (Nm)
//         double smc_phi = 0.1; // Boundary Layer Thickness (Saturation smoothing)
        
//         std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
//         {
//             if (panda_shutdown_requested) return franka::MotionFinished(franka::Torques({0, 0, 0, 0, 0, 0, 0}));
            
//             double dt = period.toSec();
//             if (dt == 0.0) dt = 0.001;
//             time += dt;

//             std::array<double, 49> mass_array = model.mass(robot_state);
//             std::array<double, 7> coriolis_array = model.coriolis(robot_state);
//             std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);

//             Map<const Matrix<double, 7, 7>> mass(mass_array.data());
//             Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
//             Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
//             Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
//             Map<const Matrix<double, 6, 7>> jacobian(jacobian_array.data());

//             if (init) {
//                 q_desired = q_init;
//                 dq_desired_prev.setZero();
//                 q_desired_prev_step = q_init;
//             }

//             // 1. 목표 궤적 생성
//             if (trajectory_mode == 0) {
//                 joint_mag << -0.015, -0.015, -0.015, 0.015, -0.015, 0.015, -0.015; 
//                 if(time <= 10.0){
//                     for(int i=0; i<5; i++){
//                         q_desired(i) = q_init(i) + joint_sine_scale * joint_mag(i) * sin(2 * M_PI * joint_sine_freq * time);
//                         dq_desired(i) = joint_sine_scale * joint_mag(i) * 2 * M_PI * joint_sine_freq * cos(2 * M_PI * joint_sine_freq * time);
//                     }
//                     for(int i=5; i<7; i++){
//                         q_desired(i) = q_init(i) - joint_sine_scale * joint_mag(i) * sin(2 * M_PI * joint_sine_freq * time);
//                         dq_desired(i) = -joint_sine_scale * joint_mag(i) * 2 * M_PI * joint_sine_freq * cos(2 * M_PI * joint_sine_freq * time);
//                     }
//                 } else {
//                     dq_desired.setZero(); 
//                     panda_shutdown_requested = true;
//                 }
//             } else if (trajectory_mode == 1) {
//                 double T_total = square_t_edge * 4.0; 
//                 double t_cycle = fmod(time, T_total);
//                 int edge_idx = (int)(t_cycle / square_t_edge);
//                 double t_local = t_cycle - edge_idx * square_t_edge;

//                 double L = square_size;
//                 double s = L * (t_local / square_t_edge - 1.0 / (2.0 * M_PI) * sin(2.0 * M_PI * t_local / square_t_edge));
//                 double v = (L / square_t_edge) * (1.0 - cos(2.0 * M_PI * t_local / square_t_edge));
                
//                 Vector3d p_desired = initial_position; 
//                 Vector3d v_desired = Vector3d::Zero();

//                 if (edge_idx == 0) { p_desired(0) = initial_position(0) - L/2.0 + s; p_desired(1) = initial_position(1) - L/2.0; v_desired(0) = v; } 
//                 else if (edge_idx == 1) { p_desired(0) = initial_position(0) + L/2.0; p_desired(1) = initial_position(1) - L/2.0 + s; v_desired(1) = v; } 
//                 else if (edge_idx == 2) { p_desired(0) = initial_position(0) + L/2.0 - s; p_desired(1) = initial_position(1) + L/2.0; v_desired(0) = -v; } 
//                 else if (edge_idx == 3) { p_desired(0) = initial_position(0) - L/2.0; p_desired(1) = initial_position(1) + L/2.0 - s; v_desired(1) = -v; }

//                 Eigen::MatrixXd jacobian_matxd = jacobian;
//                 Eigen::MatrixXd jacobian_pinv = jacobian_matxd.completeOrthogonalDecomposition().pseudoInverse();
//                 VectorXd twist_desired = VectorXd::Zero(6);
//                 twist_desired.head(3) = v_desired; 

//                 dq_desired = jacobian_pinv * twist_desired;
//                 q_desired = q_desired + dq_desired * dt;
                
//             } else if (trajectory_mode == 2) {
//                 int phase = (int)(time / step_interval);
//                 if (phase % 2 == 0) q_desired = q_init;
//                 else                q_desired = q_init + q_step_target;
                
//                 dq_desired.setZero();
//             }

//             ddq_desired = (dq_desired - dq_desired_prev) / dt;
//             dq_desired_prev = dq_desired;

//             // 2. Error 정의 및 Overshoot 계산
//             Vector7d joint_error = q_desired - q;
//             dq_error = dq_desired - dq;

//             sum_sq_error += joint_error.cwiseProduct(joint_error);
//             num_samples++;

//             if (trajectory_mode == 2) {
//                 if ((q_desired - q_desired_prev_step).norm() > 1e-5) {
//                     for(int i = 0; i < 7; ++i) {
//                         step_direction(i) = (q_desired(i) > q_desired_prev_step(i)) ? 1.0 : ((q_desired(i) < q_desired_prev_step(i)) ? -1.0 : 0.0);
//                     }
//                     q_desired_prev_step = q_desired;
//                 }
//                 for (int i = 0; i < 7; ++i) {
//                     if (step_direction(i) != 0.0) {
//                         double current_overshoot = (q(i) - q_desired(i)) * step_direction(i);
//                         if (current_overshoot > max_overshoot(i)) {
//                             max_overshoot(i) = current_overshoot;
//                         }
//                     }
//                 }
//             }

//             // 3. 커스텀 필터링 적용 (가속도 에러 도출)
//             Vector7d raw_ddq_error = (dq_error - dq_error_prev_raw) / dt;
//             dq_error_prev_raw = dq_error;

//             Vector7d dq_error_temp = dq_error;
//             mafilt_ddq_error.NMF(dq_error_temp, dq_error_prev, dt);
//             ddq_error_NM_filtered = mafilt_ddq_error.get_NMF_result();
//             mafilt_ddq_error.push(ddq_error_NM_filtered);

//             //ddq_error_filtered = mafilt_ddq_error.getresult();
//             ddq_error_filtered = ddq_error_NM_filtered;

//             dq_error_prev = dq_error;

//             Matrix<double, 7, 7> mass_diag = mass.diagonal().asDiagonal();
//             Vector7d mass_uvi = mass * ddq_error_filtered; 
//             Vector7d mass_diag_uvi = mass_diag * ddq_error_filtered; 
//             Vector7d Used_mass_uvi = use_diag_mass ? mass_diag_uvi : mass_uvi;

//             Vector7d f_hard = Vector7d::Zero();
//             Vector7d f_smooth = Vector7d::Zero();
//             Vector7d f_uvi_only = Vector7d::Zero();
//             Vector7d f_ruvi_only = Vector7d::Zero();
            
//             // std::cout << mass << std::endl;
//             // std::cout << " " << std::endl;

//             // 4. 추가 제어기 분기 (SMC vs UVI)
//             if (enable_smc) {
//                 // ==============================================================
//                 // [Sliding Mode Control]
//                 // ==============================================================
//                 Vector7d s = dq_error + Lambda_mat * joint_error;
                
//                 for(int i = 0; i < 7; i++) {
//                     // 순수 Hard switching (데이터 기록용, 실제 인가 X)
//                     f_hard(i) = K_smc_vec(i) * (s(i) > 0 ? 1.0 : (s(i) < 0 ? -1.0 : 0.0));
                    
//                     // Saturation smoothing을 이용한 제어 인가용 토크 (에러 방지)
//                     double sat_s = std::max(-1.0, std::min(1.0, s(i) / smc_phi));
//                     f_smooth(i) = K_smc_vec(i) * sat_s;
//                 }
                
//                 // UVI/RUVI 변수들은 0으로 남겨둡니다 (로깅 시 SMC 데이터만 뚜렷하게 보이도록)
//                 f_uvi_only.setZero();
//                 f_ruvi_only.setZero();

//             } else {
//                 // ==============================================================
//                 // [기존 UVI / RUVI 로직]
//                 // ==============================================================
//                 double lower_bound_val = -0.9 * enable_ruvi; 
                
//                 Vector7d v_eps; 
//                 v_eps << 0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.1; 
//                 v_eps = v_eps * 5;

//                 for(int i = 0; i < 7; i++){
//                     double switching_var = dq_error(i) * Used_mass_uvi(i);
//                     double v_err_abs = std::abs(dq_error(i));

//                     if (switching_var > 0) f_hard(i) = VI_vec(i) * Used_mass_uvi(i);
//                     else                   f_hard(i) = lower_bound_val * VI_vec(i) * Used_mass_uvi(i);

//                     double alpha_dir = (switching_var > 0) ? 1.0 : lower_bound_val;

//                     double deadzone_factor = 0.0;
//                     if (v_err_abs >= v_eps(i)) {
//                         deadzone_factor = 1.0; 
//                     } else {
//                         deadzone_factor = v_err_abs / v_eps(i);
//                     }

//                     double final_alpha = alpha_dir * deadzone_factor;
//                     f_smooth(i) = final_alpha * VI_vec(i) * Used_mass_uvi(i);

//                     if (alpha_dir > 0) {
//                         f_uvi_only(i) = f_smooth(i);
//                         f_ruvi_only(i) = 0.0;
//                     } else {
//                         f_uvi_only(i) = 0.0;
//                         f_ruvi_only(i) = f_smooth(i);
//                     }
//                 }
//             }
            
//             // 5. 최종 토크 계산
//             Vector7d tau_controller = K_mat * joint_error + D_mat * dq_error + f_smooth;
//             Vector7d tau_cmd = coriolis + tau_controller;

//             // 6. 실시간 메모리 버퍼에 데이터 푸시
//             LogData current_data;
//             for(int i=0; i<7; i++) {
//                 current_data.q_desired[i] = q_desired(i);
//                 current_data.q[i] = q(i);
//                 current_data.dq[i] = dq(i);                  
//                 current_data.dq_error[i] = dq_error(i);      
//                 current_data.mass_uvi[i] = mass_uvi(i);
//                 current_data.mass_diag_uvi[i] = mass_diag_uvi(i);
//                 current_data.ddq_error_filt[i] = ddq_error_filtered(i);
//                 current_data.ddq_error_raw[i] = raw_ddq_error(i);
//                 current_data.f_hard[i] = f_hard(i);
//                 current_data.f_smooth[i] = f_smooth(i);
//                 current_data.f_uvi_only[i] = f_uvi_only(i);
//                 current_data.f_ruvi_only[i] = f_ruvi_only(i);
//                 current_data.tau_cmd[i] = tau_cmd(i);
//             }
//             log_buffer.push_back(current_data);

//             init = false;
//             loop_counter++;

//             std::array<double, 7> tau_cmd_array{};
//             VectorXd::Map(&tau_cmd_array[0], 7) = tau_cmd;
//             return franka::limitRate(franka::kMaxTorqueRate, tau_cmd_array, robot_state.tau_J_d);
//         };

//         spin_thread = std::thread([&]() { executor.spin(); });
//         robot.control(torque_impedance_control_callback, true, franka::kMaxCutoffFrequency);
        
//         if (num_samples > 0) {
//             Vector7d rmse = (sum_sq_error / static_cast<double>(num_samples)).cwiseSqrt();
            
//             cout << "\n\n================ EXPERIMENT SUMMARY ================" << endl;
//             if (trajectory_mode == 0)      cout << "Mode      : Joint Sine" << endl;
//             else if (trajectory_mode == 1) cout << "Mode      : Cartesian Square" << endl;
//             else                           cout << "Mode      : Setpoint Regulation (Step)" << endl;
            
//             cout << "Control   : ";
//             if (enable_smc) cout << "SMC ON" << endl;
//             else if (!enable_uvi) cout << "PD Only" << endl;
//             else {
//                 if (enable_ruvi) cout << "RUVI ON" << endl;
//                 else             cout << "UVI ON" << endl;
//                 cout << "Mass Type : " << (use_diag_mass ? "Diagonal Only" : "Full Matrix (Coupled)") << endl;
//             }
//             cout << "Total Time: " << (num_samples * 0.001) << " sec (" << num_samples << " samples)" << endl;
//             cout << "----------------------------------------------------" << endl;
            
//             printf("%-10s | %-15s | %-15s\n", "Joint", "RMSE [rad]", "Max Overshoot [rad]");
//             printf("----------------------------------------------------\n");
//             for(int i = 0; i < 7; ++i){
//                 if (trajectory_mode == 2) printf("Joint %d    | %-15.6f | %-15.6f\n", i+1, rmse(i), max_overshoot(i));
//                 else                      printf("Joint %d    | %-15.6f | N/A (Step Mode Only)\n", i+1, rmse(i));
//             }
//             cout << "====================================================\n\n" << endl;
//         }

//         panda_shutdown_requested = true;
//         if (rclcpp::ok()) {
//             rclcpp::shutdown(); 
//         }
//         if (spin_thread.joinable()) {
//             spin_thread.join();
//         }

//     } 
//     catch (const franka::Exception &ex) { 
//         cout << "\n[ERROR] Franka Exception Caught: " << ex.what() << endl;
//         cout << "제어기가 발산하거나 에러가 발생했습니다. 지금까지 버퍼에 수집된 데이터를 저장합니다..." << endl;
        
//         if (!log_buffer.empty()) {
//             auto last_data = log_buffer.back(); 
//             int culprit_joint = 0;
//             double max_torque = 0.0;
//             double max_acc_err = 0.0;
//             int acc_culprit_joint = 0;

//             for (int i = 0; i < 7; i++) {
//                 if (std::abs(last_data.tau_cmd[i]) > max_torque) {
//                     max_torque = std::abs(last_data.tau_cmd[i]);
//                     culprit_joint = i + 1; 
//                 }
//                 if (std::abs(last_data.ddq_error_raw[i]) > max_acc_err) {
//                     max_acc_err = std::abs(last_data.ddq_error_raw[i]);
//                     acc_culprit_joint = i + 1;
//                 }
//             }
//             cout << "\n================ DIVERGENCE ANALYSIS ================" << endl;
//             cout << "발산 직전 최대 토크 발생 : Joint " << culprit_joint << " (" << max_torque << " Nm)" << endl;
//             cout << "발산 직전 최대 가속 진동 : Joint " << acc_culprit_joint << " (" << max_acc_err << " rad/s^2)" << endl;
//             cout << "=====================================================" << endl;
//         }

//         panda_shutdown_requested = true;
//         if (rclcpp::ok()) {
//             rclcpp::shutdown(); 
//         }
//         if (spin_thread.joinable()) {
//             spin_thread.join();
//         }
//     } 

//     if (!log_buffer.empty()) {
//         pfile = fopen(file_name.c_str(), "w");
//         if (pfile) {
//             cout << "Writing buffered data to file... Please wait." << endl;
//             for (const auto& data : log_buffer) {
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.q_desired[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.q[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.dq[i]);        
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.dq_error[i]);  
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.mass_uvi[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.mass_diag_uvi[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.ddq_error_filt[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.ddq_error_raw[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_hard[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_smooth[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_uvi_only[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.f_ruvi_only[i]);
//                 for(int i=0; i<7; i++) fprintf(pfile, "%lf\t", data.tau_cmd[i]);
//                 fprintf(pfile, "\n");
//             }
//             fclose(pfile);
//             cout << "Data logging finished safely. File saved to:\n>> " << file_name << endl;
//         } else {
//             cout << "[FAIL] Failed to open file at shutdown. Please check directory exists: " << file_name << endl;
//         }
//     } else {
//         cout << "No data to save (Buffer is empty)." << endl;
//     }

//     return 0;
// }