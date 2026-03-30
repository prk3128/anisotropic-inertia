/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks       Integrated custom NMF & UVI logic with Launch Params
 \file          panda_forcecontrol.cpp
 \author        Joong-Ku Lee
 \date          NOV 07, 2024
 *********************************************************************/

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <atomic>
#include <csignal>
#include <fstream>
#include <thread>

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
#include "MovingAverageFilter.h" // 연구실 커스텀 필터 포함

#include <sstream>
#include <iomanip>
#include <algorithm>

using namespace std;
using namespace Eigen;

std::atomic_bool panda_shutdown_requested{false};
FILE *pfile;

void shutdown_gracefully(int signal) 
{
    // 강제 종료(exit)하지 않고 플래그만 변경하여 제어 루프가 스스로 종료되도록 유도
    panda_shutdown_requested = true;
    rclcpp::shutdown();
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
    // 모드 설정
    int trajectory_mode = get_safe_param<int>(node, "trajectory_mode", 1); 
    
    // [수정] string/bool 타입 충돌을 막기 위해 int(1 또는 0)로 확실하게 받아옴
    int enable_uvi_int = get_safe_param<int>(node, "enable_uvi", 1); 
    bool enable_uvi = (enable_uvi_int == 1); // 1이면 true, 0이면 false
    
    // [추가] Diagonal Mass 사용 여부 파라미터 받아오기
    int use_diag_mass_int = get_safe_param<int>(node, "use_diag_mass", 1);
    bool use_diag_mass = (use_diag_mass_int == 1);

    // 궤적 파라미터 (모드 0)
    double joint_sine_freq = get_safe_param<double>(node, "joint_sine_freq", 2.5);
    double joint_sine_scale = get_safe_param<double>(node, "joint_sine_scale", 1.0);
    
    // 궤적 파라미터 (모드 1)
    double square_size = get_safe_param<double>(node, "square_size", 0.06);
    double square_t_edge = get_safe_param<double>(node, "square_t_edge", 0.2);
    // ===========================================================

    // ================= 자동 파일 이름 생성 =================
    std::stringstream file_name_ss;
    file_name_ss << "/home/iris/ros2/HS_ws/Data/"; // 기본 저장 경로

    // 1. 궤적 모드 및 파라미터(소수점 치환) 추가
    if (trajectory_mode == 0) {
        std::stringstream tmp_ss;
        tmp_ss << std::fixed << std::setprecision(1) << joint_sine_freq;
        std::string freq_str = tmp_ss.str();
        std::replace(freq_str.begin(), freq_str.end(), '.', '_'); // 3.5 -> 3_5 로 변환
        
        file_name_ss << "JointSine_Freq" << freq_str;
    } else if (trajectory_mode == 1) {
        std::stringstream tmp_ss;
        tmp_ss << std::fixed << std::setprecision(2) << square_t_edge;
        std::string t_edge_str = tmp_ss.str();
        std::replace(t_edge_str.begin(), t_edge_str.end(), '.', '_'); // 0.15 -> 0_15 로 변환
        
        file_name_ss << "CartSquare_tEdge" << t_edge_str;
    }

    // 2. UVI 사용 여부 및 관성 행렬 타입 추가
    if (enable_uvi) {
        file_name_ss << "_UVI_ON";
        // [추가] UVI가 켜져 있을 때만 파일명에 Diagonal 여부 표시
        if (use_diag_mass) {
            file_name_ss << "_DiagMass";
        } else {
            file_name_ss << "_FullMass";
        }
    } else {
        file_name_ss << "_UVI_OFF";
    }
    std::string file_name = file_name_ss.str();
    
    // 생성된 파일명으로 파일 열기
    pfile = fopen(file_name.c_str(), "w");
    if (!pfile) {
        RCLCPP_ERROR(node->get_logger(), "Failed to open file: %s", file_name.c_str());
    } else {
        RCLCPP_INFO(node->get_logger(), "Data logging started. File: %s", file_name.c_str());
    }
    // =======================================================

    try
    {
        franka::Robot robot(robot_ip.c_str(), franka::RealtimeConfig::kIgnore);
        robot.automaticErrorRecovery();
        franka::Model model = robot.loadModel();

        // set collision behavior
        robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                   {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});

        robot.setEE({0, 0, 1, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1}); // NOTHING!!
        robot.setK({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
        
        // 초기 자세 이동
        std::array<double, 7> q_goal = {{0, -0.4204836873740345, 0, -2.065243645042001, 0, 1.6994223888686217, 0}};
        MotionGenerator motion_generator(0.09, q_goal);
        robot.control(motion_generator);
        cout << "Finished moving to initial joint configuration." << endl;

        // 변수 초기화
        franka::RobotState initial_state = robot.readOnce();
        Vector7d q_init = Map<const Matrix<double, 7, 1>>(initial_state.q.data());
        
        // 초기 데카르트 좌표(EE) 위치 추출 및 저장
        Affine3d initial_transform(Matrix4d::Map(initial_state.O_T_EE.data()));
        Vector3d initial_position(initial_transform.translation());

        MovingAverageFilter mafilt_ddq_error(7, 0.00001);

        double time = 0.0;
        bool init = true;
        int loop_counter = 0;

        Vector7d q_desired, dq_desired, ddq_desired;
        Vector7d dq_error, dq_error_prev, ddq_error_filtered, ddq_error_NM_filtered;
        Vector7d dq_desired_prev = Vector7d::Zero();
        Vector7d joint_mag;
        Vector3d position_desired;
        
        dq_error_prev.setZero();
        q_desired.setZero(); dq_desired.setZero(); ddq_desired.setZero();

        // 게인 세팅 
        Vector7d K_vec; K_vec << 1500.0, 1500.0, 800.0, 650.0, 650.0, 500.0, 300.0;
        Matrix<double, 7, 7> K_mat = K_vec.asDiagonal();

        Vector7d D_vec; D_vec << 20.0, 20.0, 15.0, 15.0, 6.0, 6.0, 1.0;
        Matrix<double, 7, 7> D_mat = D_vec.asDiagonal();
        
        // ... (기존 게인 세팅 및 UVI 설정 부분) ...
        double uvi_param = enable_uvi ? 0.5 : 0.0; 
        Vector7d VI_vec; VI_vec << uvi_param, uvi_param, uvi_param, uvi_param, 1.0*uvi_param, 1.0*uvi_param, 0.9*uvi_param;

        // [추가] RMSE 계산을 위한 누적 변수
        Vector7d sum_sq_error = Vector7d::Zero();
        long long num_samples = 0;

        std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
        {
            if (panda_shutdown_requested) { return franka::MotionFinished(franka::Torques({0, 0, 0, 0, 0, 0, 0})); }
            
            double dt = period.toSec();
            if (dt == 0.0) dt = 0.001;
            time += dt;

            // 로봇 상태 변수
            std::array<double, 49> mass_array = model.mass(robot_state);
            std::array<double, 7> coriolis_array = model.coriolis(robot_state);
            std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);

            Map<const Matrix<double, 7, 7>> mass(mass_array.data());
            Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
            Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
            Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
            Map<const Matrix<double, 6, 7>> jacobian(jacobian_array.data());

            // 첫 루프 초기화
            if (init) {
                q_desired = q_init;
                dq_desired_prev.setZero();
            }

            // ================= 1. 목표 궤적 생성 =================
            if (trajectory_mode == 0) 
            {
                // [모드 0] Joint Space Sine Trajectory
                joint_mag << 0.01, -0.01, 0.01, 0.01, 0.01, 0.01, 0.01; 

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
                    dq_desired.setZero(); // 10초 이후 정지
                    panda_shutdown_requested = true;
                }
            } 
            else if (trajectory_mode == 1) 
            {
                // [모드 1] Cartesian Square Trajectory
                double T_total = square_t_edge * 4.0; 
                double t_cycle = fmod(time, T_total);
                int edge_idx = (int)(t_cycle / square_t_edge);
                double t_local = t_cycle - edge_idx * square_t_edge;

                double L = square_size;
                double s = L * (t_local / square_t_edge - 1.0 / (2.0 * M_PI) * sin(2.0 * M_PI * t_local / square_t_edge));
                double v = (L / square_t_edge) * (1.0 - cos(2.0 * M_PI * t_local / square_t_edge));
                
                Vector3d p_desired = initial_position; 
                Vector3d v_desired = Vector3d::Zero();

                if (edge_idx == 0) {
                    p_desired(0) = initial_position(0) - L/2.0 + s;
                    p_desired(1) = initial_position(1) - L/2.0;
                    v_desired(0) = v;
                } else if (edge_idx == 1) {
                    p_desired(0) = initial_position(0) + L/2.0;
                    p_desired(1) = initial_position(1) - L/2.0 + s;
                    v_desired(1) = v;
                } else if (edge_idx == 2) {
                    p_desired(0) = initial_position(0) + L/2.0 - s;
                    p_desired(1) = initial_position(1) + L/2.0;
                    v_desired(0) = -v;
                } else if (edge_idx == 3) {
                    p_desired(0) = initial_position(0) - L/2.0;
                    p_desired(1) = initial_position(1) + L/2.0 - s;
                    v_desired(1) = -v;
                }

                position_desired = p_desired;

                Eigen::MatrixXd jacobian_matxd = jacobian;
                Eigen::MatrixXd jacobian_pinv = jacobian_matxd.completeOrthogonalDecomposition().pseudoInverse();
                
                VectorXd twist_desired = VectorXd::Zero(6);
                twist_desired.head(3) = v_desired; 

                dq_desired = jacobian_pinv * twist_desired;
                q_desired = q_desired + dq_desired * dt;
            }

            // 공통: 목표 가속도(ddq) 수치 미분 수행
            ddq_desired = (dq_desired - dq_desired_prev) / dt;
            dq_desired_prev = dq_desired;
            // =====================================================


            // 2. Error 정의
            Vector7d joint_error = q_desired - q;
            dq_error = dq_desired - dq;
            // [추가] 각 축별 위치 에러 제곱 누적 (e^2) 및 샘플 수 증가
            sum_sq_error += joint_error.cwiseProduct(joint_error);
            num_samples++;

            // 3. 커스텀 필터링 적용 (가속도 에러 도출)
            Vector7d dq_error_temp = dq_error;
            mafilt_ddq_error.NMF(dq_error_temp, dq_error_prev, dt);
            ddq_error_NM_filtered = mafilt_ddq_error.get_NMF_result();
            mafilt_ddq_error.push(ddq_error_NM_filtered);
            
            ddq_error_filtered = ddq_error_NM_filtered; // Use Only NMF 
            // ddq_error_filtered = mafilt_ddq_error.getresult();


            dq_error_prev = dq_error;

            // 4. Unidirectional Virtual Inertia (UVI) 계산
            Matrix<double, 7, 7> mass_diag = mass.diagonal().asDiagonal();
            
            Vector7d mass_uvi = mass * ddq_error_filtered; // Full (Coupled)
            Vector7d mass_diag_uvi = mass_diag * ddq_error_filtered; // Diagonal (Decoupled)
            
            // [수정] 런치 파라미터에 따라 사용할 관성 에러 항을 동적으로 선택
            Vector7d Used_mass_uvi;
            if (use_diag_mass) {
                Used_mass_uvi = mass_diag_uvi;
            } else {
                Used_mass_uvi = mass_uvi;
            }

            Vector7d f_uvi = Vector7d::Zero();

            for(int i=0; i<7; i++){
                // 조건: e_dot * M_v_used > 0
                if(dq_error(i) * Used_mass_uvi(i) > 0){
                    f_uvi(i) = 1*VI_vec(i) * Used_mass_uvi(i); 
                } else {
                    f_uvi(i) = -0.5*VI_vec(i) * Used_mass_uvi(i); ;
                }
            }

            // 5. 최종 토크 계산
            Vector7d tau_controller = K_mat * joint_error + D_mat * dq_error + f_uvi;
            Vector7d tau_cmd = coriolis + tau_controller;

            // 데이터 로깅
            if (pfile) {
                fprintf(pfile, "%lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t , %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t, %lf\t \n", 
                q_desired(0), q_desired(1),q_desired(2), q_desired(3), q_desired(4),q_desired(5), q_desired(6), q(0),q(1), q(2), q(3),q(4), q(5), q(6),
                mass_uvi(0), mass_uvi(1), mass_uvi(2), mass_uvi(3), mass_uvi(4), mass_uvi(5), mass_uvi(6), 
                mass_diag_uvi(0), mass_diag_uvi(1), mass_diag_uvi(2), mass_diag_uvi(3), mass_diag_uvi(4), mass_diag_uvi(5), mass_diag_uvi(6),
                ddq_error_filtered(0), ddq_error_filtered(1), ddq_error_filtered(2), ddq_error_filtered(3), ddq_error_filtered(4), ddq_error_filtered(5), ddq_error_filtered(6) );
            }

            std::array<double, 7> tau_cmd_array{};
            VectorXd::Map(&tau_cmd_array[0], 7) = tau_cmd;
            std::array<double, 7> tau_d_rate_limited = franka::limitRate(franka::kMaxTorqueRate, tau_cmd_array, robot_state.tau_J_d);

            init = false;
            loop_counter++;

            return tau_d_rate_limited;
        };

        // 비동기 스피너 대신 Executor 사용
        std::thread spin_thread([&]() { executor.spin(); });

        // 제어 루프 실행 (블로킹 함수)
        robot.control(torque_impedance_control_callback, true, franka::kMaxCutoffFrequency);
        
        // =====================================================================
        // [추가] 제어 루프가 끝난 뒤 RMSE 최종 연산 및 출력
        if (num_samples > 0) {
            Vector7d rmse = (sum_sq_error / static_cast<double>(num_samples)).cwiseSqrt();
            
            cout << "\n\n================ RUVI EXPERIMENT SUMMARY ================" << endl;
            cout << "Mode      : " << (trajectory_mode == 0 ? "Joint Sine" : "Cartesian Square") << endl;
            cout << "UVI State : " << (enable_uvi ? "ON" : "OFF") << endl;
            if (enable_uvi) {
                cout << "UVI Mass  : " << (use_diag_mass ? "Diagonal Only" : "Full Matrix (Coupled)") << endl;
            }            
            cout << "Total Time: " << (num_samples * 0.001) << " sec (" << num_samples << " samples)" << endl;
            cout << "----------------------------------------------------" << endl;
            cout << "Joint Position Tracking RMSE [rad]:" << endl;
            for(int i = 0; i < 7; ++i){
                cout << "  - Joint " << (i+1) << " : " << rmse(i) << endl;
            }
            cout << "====================================================\n\n" << endl;
        }
        // =====================================================================

        panda_shutdown_requested = true;
        spin_thread.join();
    }
    catch (const franka::Exception &ex) 
    {
        cout << ex.what() << endl;
    } 

    // 파일 포인터는 안전하게 여기서 닫습니다.
    if(pfile) {
        fclose(pfile);
        cout << "Data logging finished safely." << endl;
    }
    return 0;
}