/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		panda_rate_control.cpp
 \author	Joong-Ku Lee
 \date		NOV 05, 2024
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
#include <tf2_eigen/tf2_eigen.hpp>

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
#include "sensor_msgs/msg/joy.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
using namespace std::chrono_literals;

// CUSTOM
#include "examples_common.h"
#include "iris_mathlib.h"
using namespace std;
using namespace Eigen;

void shutdown_gracefully(int signal) 
{
  rclcpp::shutdown();
  this_thread::sleep_for(chrono::milliseconds(500));
  exit(signal);
}

Affine3d T_BaseToEE_Desired;
bool robot_connected{false};
void callback_mouse(const sensor_msgs::msg::Joy::ConstSharedPtr msg)
{
    const double threshold = 0.5;

    Vector3d linear(
        std::abs(msg->axes[0]) > threshold ? (msg->axes[0] - std::copysign(threshold, msg->axes[0])) : 0.0,
        std::abs(msg->axes[1]) > threshold ? (msg->axes[1] - std::copysign(threshold, msg->axes[1])) : 0.0,
        std::abs(msg->axes[2]) > threshold ? (msg->axes[2] - std::copysign(threshold, msg->axes[2])) : 0.0
    );

    Vector3d angular(
        std::abs(msg->axes[3]) > threshold ? (msg->axes[3] - std::copysign(threshold, msg->axes[3])) : 0.0,
        std::abs(msg->axes[4]) > threshold ? (msg->axes[4] - std::copysign(threshold, msg->axes[4])) : 0.0,
        std::abs(msg->axes[5]) > threshold ? (msg->axes[5] - std::copysign(threshold, msg->axes[5])) : 0.0
    );

    if (robot_connected)
    {
        const double dt{0.001}, scaling_trans{0.3}, scaling_rot{1.0};
        Matrix3d R_MouseToCam;
        R_MouseToCam = AngleAxisd(M_PI, Vector3d::UnitX());

        T_BaseToEE_Desired.translation() += T_BaseToEE_Desired.linear() * R_MouseToCam * linear * dt * scaling_trans;
        Matrix3d rot_increment;
        rot_increment = AngleAxisd(angular[0] * dt * scaling_rot, Vector3d::UnitX()) *
                    AngleAxisd(angular[1] * dt * scaling_rot, Vector3d::UnitY()) *
                    AngleAxisd(angular[2] * dt * scaling_rot, Vector3d::UnitZ());
        
        rot_increment = skew(R_MouseToCam * vex(rot_increment.log())).exp();
        T_BaseToEE_Desired.linear() = T_BaseToEE_Desired.linear() * rot_increment;
}
}

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("panda_rate_control");

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);

    signal(SIGINT, shutdown_gracefully);

    string robot_ip = get_safe_param<string>(node, "robot_ip", "192.168.50.211");
    std::vector<std::string> joint_names = get_safe_param<std::vector<std::string>>(node, "joint_names", {"panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"});

    double Load_mass = get_safe_param<double>(node, "Load_mass", 0.8);
    double Load_CoM_x = get_safe_param<double>(node, "Load_CoM_x", 0.0);
    double Load_CoM_y = get_safe_param<double>(node, "Load_CoM_y", 0.0);
    double Load_CoM_z = get_safe_param<double>(node, "Load_CoM_z", 0.0413412);

    vector<double> vec_Cart_Pos_Stiffness = get_safe_param<vector<double>>(node, "Cart_Pos_Stiffness", vector<double>{3000.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0, 0.0, 3000.0});
    Matrix3d Cart_Pos_Stiffness(vec_Cart_Pos_Stiffness.data());
    vector<double> vec_Cart_Pos_Damping = get_safe_param<vector<double>>(node, "Cart_Pos_Damping", vector<double>{70.0, 0.0, 0.0, 0.0, 70.0, 0.0, 0.0, 0.0, 70.0});
    Matrix3d Cart_Pos_Damping(vec_Cart_Pos_Damping.data());
    vector<double> vec_Cart_Rot_Stiffness = get_safe_param<vector<double>>(node, "Cart_Rot_Stiffness", vector<double>{100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0});
    Matrix3d Cart_Rot_Stiffness(vec_Cart_Rot_Stiffness.data());
    vector<double> vec_Cart_Rot_Damping = get_safe_param<vector<double>>(node, "Cart_Rot_Damping", vector<double>{10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0});
    Matrix3d Cart_Rot_Damping(vec_Cart_Rot_Damping.data());

    // SUBSCRIBER AND PUBLISHER
    // auto ft_sub = node->create_subscription<geometry_msgs::msg::WrenchStamped>("netft_data", rclcpp::SensorDataQoS(), callback_wrench);
    auto mouse_sub = node->create_subscription<sensor_msgs::msg::Joy>("/spacenav/joy", rclcpp::SensorDataQoS(), callback_mouse);
    // auto input_sub = node->create_subscription<
    auto jointstate_pub = node->create_publisher<sensor_msgs::msg::JointState>("/joint_states", rclcpp::SensorDataQoS());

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

        robot.setLoad(Load_mass, {Load_CoM_x, Load_CoM_y, Load_CoM_z}, {0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001});
        robot.setEE({{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}); 

        std::array<double, 7> q_start{0.0, -0.20294321437633855, 0.0, -1.7588073024899529, 0.0, 1.664821518977483, 0.0};
        MotionGenerator motion_generator(0.2, q_start);
        robot.control(motion_generator);

        franka::RobotState initial_state = robot.readOnce();
        Map<const Matrix<double, 7, 1>> initial_q(initial_state.q.data());
        T_BaseToEE_Desired = Matrix4d::Map(initial_state.O_T_EE.data());
        robot_connected = true;

        double time = 0.0;

        std::function<franka::Torques(const franka::RobotState &, franka::Duration)> torque_impedance_control_callback = [&](const franka::RobotState &robot_state, franka::Duration period) -> franka::Torques 
        {
            time += period.toSec();
            executor.spin_some();

            // Get state variables
            std::array<double, 49> mass_array = model.mass(robot_state);
            std::array<double, 7> coriolis_array = model.coriolis(robot_state);
            std::array<double, 7> gravity_array = model.gravity(robot_state);
            std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);

            // Convert to Eigen
            Map<const Matrix<double, 7, 7>> mass(mass_array.data());
            Map<const Matrix<double, 7, 1>> coriolis(coriolis_array.data());
            Map<const Matrix<double, 7, 1>> gravity(gravity_array.data());
            Map<const Matrix<double, 6, 7>> jacobian(jacobian_array.data());
            Map<const Matrix<double, 7, 1>> q(robot_state.q.data());
            Map<const Matrix<double, 7, 1>> dq(robot_state.dq.data());
            Map<const Matrix<double, 7, 1>> tau_j(robot_state.tau_J.data());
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

            // ======================= BASELINE CONTROL INPUT ===========================
            Vector7d tau_cmd = coriolis;
            // ==========================================================================

            Vector6d impedance;
            // TRANSLATION ERROR
            impedance.head(3) << Cart_Pos_Stiffness * (T_BaseToEE_Desired.translation() - T_BaseToEE.translation()) + Cart_Pos_Damping * (-(jacobian*dq).head(3));
            // QUATERNION DIFFERENCE
            Eigen::Matrix3d error_rotm = T_BaseToEE.linear().inverse() * T_BaseToEE_Desired.linear();
            Eigen::AngleAxisd error_aa{error_rotm};
            Eigen::Vector3d error_rotvec;
            error_rotvec = error_aa.angle() * error_aa.axis();
            impedance.tail(3) << Cart_Rot_Stiffness * (T_BaseToEE.linear() * error_rotvec) + Cart_Rot_Damping *(-(jacobian*dq).tail(3));
            tau_cmd += jacobian.transpose() * impedance;
            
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















