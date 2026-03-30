/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		panda_forcecontrol.cpp
 \author	Joong-Ku Lee
 \date		NOV 07, 2024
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
#include <std_msgs/msg/float64_multi_array.hpp>
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/joy.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
using namespace std::chrono_literals;

// CUSTOM
#include "examples_common.h"
#include "GravityCompensator.h"
#include "iris_mathlib.h"
using namespace std;
using namespace Eigen;

void shutdown_gracefully(int signal) 
{
  rclcpp::shutdown();
  this_thread::sleep_for(chrono::milliseconds(500));
  exit(signal);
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

bool clutch{false};
void callback_hdjoint(const sensor_msgs::msg::JointState::ConstSharedPtr msg)
{
    auto it = std::find(msg->name.begin(), msg->name.end(), "fd_clutch");
    if (it != msg->name.end())
    {
        int index = std::distance(msg->name.begin(), it);
        msg->position[index] < 0.05? clutch=true: clutch=false;
    }
}

rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr omega_feedback_pub;
void publish_haptic_feedback(Vector3d Force_feedback, double gripper_feedback)
{
    std_msgs::msg::Float64MultiArray command;
    command.data.resize(7); 

    command.data[0] = Force_feedback(0);
    command.data[1] = Force_feedback(1);
    command.data[2] = Force_feedback(2);

    command.data[6] = gripper_feedback;
    omega_feedback_pub->publish(command);
}

Affine3d T_BaseToEE_Desired;
Affine3d T_hd_before;
bool hd_connected{false}, hd_initialized{false};
double hd_time{0.0}, hd_stabilization_time{5.0};
double stiffness{1000.0}, damping{10.0};
Vector3d Wall_force{0.0, 0.0, 0.0};
void callback_hdpose(const geometry_msgs::msg::PoseStamped::ConstSharedPtr msg)
{
    Affine3d T_hd = PoseToAffine3d(msg->pose);
    if (!hd_connected)
    {
        hd_connected = true;
        T_hd_before = T_hd;
    }
    Vector3d hd_vel = (T_hd.translation() - T_hd_before.translation()) / 0.001;

    Vector3d hd_force{0.0, 0.0, 0.0};
    if (!hd_initialized)
    {
        hd_time += 0.001;
        if (hd_time <= hd_stabilization_time)
        {
            hd_force = stiffness * (hd_time / hd_stabilization_time) * (-T_hd.translation()) + damping * (-hd_vel);
        }
        else
        {
            hd_force = stiffness * (-T_hd.translation()) + damping * (-hd_vel);
            hd_initialized = true;
        }
    }
    else // IF INITIALIZED
    {
        // ENABLE VIRTUAL WALL
        // if (T_hd.translation().x() <= 0.0)
        // {
            Wall_force(0) = stiffness * (-T_hd.translation().x()) + damping * (-hd_vel(0));
            hd_force = hd_force + Wall_force;
        // }
        // ENABLE TELEOPERATION
        if(clutch)
        {
            // CALCULATE INCREMENT
            Vector3d linear_increment = 0.5 * (PoseToAffine3d(msg->pose).translation() - T_hd_before.translation());

            // APPLY INCREMENT TO ROBOT
            Matrix3d R_OmegaToRobotEE;
            R_OmegaToRobotEE = AngleAxisd(M_PI/2, Vector3d::UnitY());
            T_BaseToEE_Desired.translation() = T_BaseToEE_Desired.translation() + T_BaseToEE_Desired.linear() * R_OmegaToRobotEE * linear_increment;

            // ENABLE FORCE FEEDBACK
            Matrix3d R_OmegaToRobotEE_force;
            R_OmegaToRobotEE_force = AngleAxisd(-M_PI/2, Vector3d::UnitY());
            Vector3d ext_force_compensated_rotated = R_OmegaToRobotEE_force * ext_force_compensated;
            hd_force = hd_force + 0.1 * ext_force_compensated_rotated;
        }
    }
    publish_haptic_feedback(hd_force, 1.0);

    T_hd_before = T_hd;
}

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("panda_forcecontrol");

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);

    signal(SIGINT, shutdown_gracefully);

    string robot_ip = get_safe_param<string>(node, "robot_ip", "");
    std::vector<std::string> joint_names = get_safe_param<std::vector<std::string>>(node, "joint_names", {"panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"});

    double Load_mass = get_safe_param<double>(node, "Load_mass", 0.8);
    double Load_CoM_x = get_safe_param<double>(node, "Load_CoM_x", 0.0);
    double Load_CoM_y = get_safe_param<double>(node, "Load_CoM_y", 0.0);
    double Load_CoM_z = get_safe_param<double>(node, "Load_CoM_z", 0.0413412);

    std::vector<double> vec_Cart_Pos_Stiffness = get_safe_param<std::vector<double>>(node, "Cart_Pos_Stiffness", std::vector<double>{3000.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0, 0.0, 3000.0});
    Matrix3d Cart_Pos_Stiffness(vec_Cart_Pos_Stiffness.data());
    std::vector<double> vec_Cart_Pos_Damping = get_safe_param<std::vector<double>>(node, "Cart_Pos_Damping", std::vector<double>{70.0, 0.0, 0.0, 0.0, 70.0, 0.0, 0.0, 0.0, 70.0});
    Matrix3d Cart_Pos_Damping(vec_Cart_Pos_Damping.data());
    std::vector<double> vec_Cart_Rot_Stiffness = get_safe_param<std::vector<double>>(node, "Cart_Rot_Stiffness", std::vector<double>{100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0});
    Matrix3d Cart_Rot_Stiffness(vec_Cart_Rot_Stiffness.data());
    std::vector<double> vec_Cart_Rot_Damping = get_safe_param<std::vector<double>>(node, "Cart_Rot_Damping", std::vector<double>{10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0});
    Matrix3d Cart_Rot_Damping(vec_Cart_Rot_Damping.data());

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

    // SUBSCRIBER AND PUBLISHER
    auto jointstate_pub = node->create_publisher<sensor_msgs::msg::JointState>("/joint_states", rclcpp::SensorDataQoS());
    auto ft_sub = node->create_subscription<geometry_msgs::msg::WrenchStamped>("netft_data", rclcpp::SensorDataQoS(), callback_wrench);
    auto hdpose_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>("/fd/ee_pose", rclcpp::SensorDataQoS(), callback_hdpose);
    auto hdjoint_sub = node->create_subscription<sensor_msgs::msg::JointState>("/fd/joint_states", rclcpp::SensorDataQoS(), callback_hdjoint);
    omega_feedback_pub = node->create_publisher<std_msgs::msg::Float64MultiArray>("/fd/fd_controller/commands", rclcpp::SystemDefaultsQoS());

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

        // array<double, 7> q_start{-0.5151546421971237, 0.16664522078161093, 0.11134125228131549, -2.2669615557151923, 1.3200285601393795, 1.3747647464142905, -2.468929668777149};
        std::array<double, 7> q_start{0.0, -0.20294321437633855, 0.0, -1.7588073024899529, 0.0, 1.664821518977483, 0.0};
        MotionGenerator motion_generator(0.2, q_start);
        robot.control(motion_generator);

        franka::RobotState initial_state = robot.readOnce();
        Map<const Matrix<double, 7, 1>> initial_q(initial_state.q.data());
        T_BaseToEE_Desired = Matrix4d::Map(initial_state.O_T_EE.data());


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

            gravity_compensator.apply(ext_force, ext_torque, T_BaseToEE.linear(), ext_force_compensated, ext_torque_compensated);
            // ======================= BASELINE CONTROL INPUT ===========================
            Vector7d tau_cmd = coriolis;
            // ==========================================================================

            Vector6d impedance;
            // TRANSLATION ERROR
            impedance.head(3) << Cart_Pos_Stiffness * (T_BaseToEE_Desired.translation() - T_BaseToEE.translation()) + Cart_Pos_Damping * (-(jacobian*dq).head(3));
            
            // EXTRACT END-EFFECTOR Z DIRECTION IMPEDANCE FOR FORCE CONTORL
            Vector3d impedance_ee_z = impedance.head(3).dot(T_BaseToEE.linear() * Vector3d(0.0, 0.0, 1.0)) * T_BaseToEE.linear() * Vector3d(0.0, 0.0, 1.0);
            impedance.head(3) -= impedance_ee_z;

            // APPLY FORCE CONTROL TO THE END-EFFECTOR Z DIRECTION BASED ON THE HAPTIC DEVICE FORCE
            if (clutch)
            {
                Matrix3d R_OmegaToRobotEE_force;
                R_OmegaToRobotEE_force = AngleAxisd(-M_PI/2, Vector3d::UnitY());
                Vector3d impedance_ee_z_force = (T_BaseToEE * R_OmegaToRobotEE_force * Wall_force).cwiseProduct(T_BaseToEE.linear() * Vector3d(0.0, 0.0, 1.0));
                impedance.head(3) += impedance_ee_z_force;
            }
            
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
    


















}













