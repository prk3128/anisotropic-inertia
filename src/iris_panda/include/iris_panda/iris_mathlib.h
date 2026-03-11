/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks       ...
 \file      IRiS_mathlib.h
 \author    Joong-Ku Lee
 \date      JAN 30, 2024 (Updated for Cartesian & Joint Controls)
 *********************************************************************/

#ifndef IRIS_MATHLIB_H
#define IRIS_MATHLIB_H

#include <deque>
#include <vector>
#include <algorithm>
#include <cmath>

#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/wrench.hpp"
#include "geometry_msgs/msg/vector3.hpp"

#include "eigen3/Eigen/Core"
#include "eigen3/Eigen/Geometry"
#include "eigen3/Eigen/Dense"
#include <unsupported/Eigen/MatrixFunctions>

#include <kdl/tree.hpp>
#include <kdl/kdl.hpp>
#include <kdl/chain.hpp>
#include <kdl/chaindynparam.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <kdl/chainidsolver_recursive_newton_euler.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/frames_io.hpp>
#include <kdl/chainiksolverpos_nr.hpp>
#include <kdl/chainiksolverpos_nr_jl.hpp>
#include <kdl/chainiksolvervel_pinv.hpp>

using namespace Eigen;

typedef Matrix<double, 7, 1> Vector7d;  
typedef Matrix<double, 6, 1> Vector6d;
typedef Matrix<double, 6, 6> Matrix6d;

//===================================== ROS =====================================

template <class T>
T get_safe_param(std::shared_ptr<rclcpp::Node> n, const std::string name, T def){
  if (n->has_parameter(name)) {
    T p(def);
    n->get_parameter(name, p);
    return (p);
  }
  return (n->declare_parameter<T>(name, def));
};

template <class T>
T get_safe_param(rclcpp::Node * n, const std::string name, T def){
  if (n->has_parameter(name)) {
    T p(def);
    n->get_parameter(name, p);
    return (p);
  }
  return (n->declare_parameter<T>(name, def));
};
//===============================================================================

//===================================== EIGEN =====================================
inline Eigen::Matrix3d skew(const Eigen::Vector3d &v) {
    Eigen::Matrix3d skew_mat;
    skew_mat << 0, -v.z(), v.y(),
            v.z(), 0, -v.x(),
            -v.y(), v.x(), 0;
    return skew_mat;
}

inline Eigen::Vector3d vex(const Eigen::Matrix3d &m) {
    return 0.5 * Eigen::Vector3d{
                         m(2,1)-m(1,2),
                         m(0,2)-m(2,0),
                         m(1,0)-m(0,1)
    };
}
//===============================================================================

//===================================== FILTERS =====================================
template <typename T>
class MedianFilter {
private:
    size_t window_size_;
    std::deque<T> buffer_;

public:
    explicit MedianFilter(size_t window_size = 5) : window_size_(window_size) {}

    T filter(const T& new_value) {
        buffer_.push_back(new_value);
        if (buffer_.size() > window_size_) buffer_.pop_front();
        std::vector<T> sorted_buffer(buffer_.begin(), buffer_.end());
        std::sort(sorted_buffer.begin(), sorted_buffer.end());
        return sorted_buffer[sorted_buffer.size() / 2];
    }
    void reset() { buffer_.clear(); }
    void setWindowSize(size_t window_size) { window_size_ = window_size; reset(); }
};

template <typename Derived>
class EigenMedianFilter {
private:
    size_t window_size_;
    std::deque<Derived> buffer_;

public:
    explicit EigenMedianFilter(size_t window_size = 5) : window_size_(window_size) {}

    Derived filter(const Derived& new_value) {
        buffer_.push_back(new_value);
        if (buffer_.size() > window_size_) buffer_.pop_front();

        Derived median_vec = new_value; 
        size_t n_elements = new_value.size();

        for (size_t i = 0; i < n_elements; ++i) {
            std::vector<double> dim_values;
            dim_values.reserve(buffer_.size());
            for (const auto& vec : buffer_) {
                dim_values.push_back(vec(i));
            }
            std::sort(dim_values.begin(), dim_values.end());
            median_vec(i) = dim_values[dim_values.size() / 2];
        }
        return median_vec;
    }
    void reset() { buffer_.clear(); }
    void setWindowSize(size_t window_size) { window_size_ = window_size; reset(); }
};
//===============================================================================

//===================================== TRAJECTORY GENERATION =====================================

/**
 * @brief Generates a desired trajectory using a sine wave (Cartesian Space).
 * @param t             Current time (seconds)
 * @param initial_pose  The starting pose of the robot
 * @param amplitude     Amplitude of the sine wave (meters)
 * @param frequency     Frequency of the sine wave (Hz)
 * @param velocity_x    Linear velocity along the X-axis (m/s)
 * @return Eigen::Affine3d The desired pose at time t
 */
inline Eigen::Affine3d getDesiredSineTrajectory(
    double t, 
    const Eigen::Affine3d& initial_pose, 
    double amplitude = 0.1, 
    double frequency = 0.5, 
    double velocity_x = 0.0) 
{
    Eigen::Affine3d desired_pose = Eigen::Affine3d::Identity();

    // 1. Translation (위치 계산)
    double x_t = initial_pose.translation().x() + (velocity_x * t);
    double y_t = initial_pose.translation().y() + (amplitude * std::sin(2.0 * M_PI * frequency * t));
    double z_t = initial_pose.translation().z(); // Z축은 초기 위치 유지

    desired_pose.translation() << x_t, y_t, z_t;

    // 2. Rotation (자세 유지)
    desired_pose.linear() = initial_pose.linear();

    return desired_pose;
}

/**
 * @brief Generates a desired joint space trajectory using sine waves for all joints.
 * @param t             Current time (seconds)
 * @param initial_q     The starting joint positions
 * @param amplitudes    Amplitudes of the sine waves for each joint (radians)
 * @param frequencies   Frequencies of the sine waves for each joint (Hz)
 * @param q_desired     Output reference for desired joint positions
 * @param dq_desired    Output reference for desired joint velocities
 * @param ddq_desired   Output reference for desired joint accelerations
 */
inline void getDesiredJointSineTrajectory(
    double t, 
    const Vector7d& initial_q, 
    const Vector7d& amplitudes, 
    const Vector7d& frequencies, 
    Vector7d& q_desired, 
    Vector7d& dq_desired,
    Vector7d& ddq_desired) 
{
    q_desired = initial_q;
    dq_desired = Vector7d::Zero();
    ddq_desired = Vector7d::Zero();

    for(int i = 0; i < 7; ++i) {
        if(amplitudes(i) != 0.0) {
            double omega = 2.0 * M_PI * frequencies(i);
            q_desired(i) += amplitudes(i) * std::sin(omega * t);
            dq_desired(i) = amplitudes(i) * omega * std::cos(omega * t);
            ddq_desired(i) = -amplitudes(i) * omega * omega * std::sin(omega * t); // 가속도(위치의 두 번 미분)
        }
    }
}

/**
 * @brief Exponential Moving Average (1st-order Low-Pass Filter) for Eigen types
 */
template <typename Derived>
class EigenLowPassFilter {
private:
    Derived prev_val_;
    double alpha_;
    bool is_initialized_;

public:
    // alpha 값은 0.0 ~ 1.0 사이 (작을수록 필터링이 강하게 걸리지만, 지연(Delay)이 커짐)
    explicit EigenLowPassFilter(double alpha = 0.1) : alpha_(alpha), is_initialized_(false) {}

    Derived filter(const Derived& new_value) {
        if (!is_initialized_) {
            prev_val_ = new_value;
            is_initialized_ = true;
            return prev_val_;
        }
        // y_k = alpha * x_k + (1 - alpha) * y_{k-1}
        prev_val_ = alpha_ * new_value + (1.0 - alpha_) * prev_val_;
        return prev_val_;
    }

    void reset() { is_initialized_ = false; }
    
    void setAlpha(double alpha) { 
        if(alpha >= 0.0 && alpha <= 1.0) alpha_ = alpha; 
    }

    // 차단 주파수(Cutoff Frequency, Hz)와 제어 주기(dt, 초)로 alpha 값 설정
    void setCutoffFrequency(double cutoff_freq, double dt) {
        double rc = 1.0 / (2.0 * M_PI * cutoff_freq);
        alpha_ = dt / (rc + dt);
    }
};

//=================================================================================================

//===================================== CONVERSION =====================================
Affine3d PoseToAffine3d(const geometry_msgs::msg::Pose &msg)
{
    Affine3d res;
    Vector3d position;
    position << msg.position.x, msg.position.y, msg.position.z;
    Quaterniond quat(msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z);
    res.translation() = position;
    res.linear() = quat.toRotationMatrix();
    return res;
}

geometry_msgs::msg::Pose Affine3dToPose(const Affine3d &mat)
{
    geometry_msgs::msg::Pose res;
    res.position.x = mat.translation().x();
    res.position.y = mat.translation().y();
    res.position.z = mat.translation().z();
    Quaterniond quat(mat.linear());
    res.orientation.w = quat.w();
    res.orientation.x = quat.x();
    res.orientation.y = quat.y();
    res.orientation.z = quat.z();
    return res;
}

Affine3d CalculateIncrementAffine3d(const Affine3d &before, const Affine3d &after)
{
    Affine3d increment;
    increment.translation() = after.translation() - before.translation();
    increment.linear() = (after.linear() * (before.linear().transpose() * after.linear()).log() * after.linear().transpose()).exp(); 
    return increment;
}

Vector6d WrenchToVector6d(const geometry_msgs::msg::Wrench &msg)
{
    Vector6d res;
    res << msg.force.x, msg.force.y, msg.force.z, msg.torque.x, msg.torque.y, msg.torque.z;
    return res;
}

geometry_msgs::msg::Wrench Vector6dToWrench(const Vector6d &vec)
{
    geometry_msgs::msg::Wrench res;
    res.force.x = vec(0); res.force.y = vec(1); res.force.z = vec(2);
    res.torque.x = vec(3); res.torque.y = vec(4); res.torque.z = vec(5);
    return res;
}

geometry_msgs::msg::Twist Vector6dToTwist(const Vector6d &vec)
{
    geometry_msgs::msg::Twist res;
    res.linear.x = vec(0); res.linear.y = vec(1); res.linear.z = vec(2);
    res.angular.x = vec(3); res.angular.y = vec(4); res.angular.z = vec(5);
    return res;
}

Vector6d TwistToVector6d(const geometry_msgs::msg::Twist msg)
{
    Vector6d res;
    res << msg.linear.x, msg.linear.y, msg.linear.z, msg.angular.x, msg.angular.y, msg.angular.z;
    return res;
}

geometry_msgs::msg::Vector3 Vector3dToVector3(const Vector3d &vec)
{
    geometry_msgs::msg::Vector3 res;
    res.x = vec(0); res.y = vec(1); res.z = vec(2);
    return res;
} 
//===============================================================================

#endif