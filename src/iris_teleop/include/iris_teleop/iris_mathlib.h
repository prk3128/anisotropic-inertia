/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		IRiS_mathlib.h
 \author	Joong-Ku Lee
 \date		JAN 30, 2024
 *********************************************************************/

#ifndef IRIS_MATHLIB_H
#define IRIS_MATHLIB_H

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

#include "iris_teleop/msg/energy_state.hpp"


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
    increment.translation() = after.translation() - before.translation(); // IN FIXED FRAME
    increment.linear() = (after.linear() * (before.linear().transpose() * after.linear()).log() * after.linear().transpose()).exp(); // CALCULATE ROTATION MATRIX INCREMENT IN FIXED FRAME. 
    // (before.linear().transpose() * after.linear()) REPRESENTS ROTATION MATRIX IN BODY FRAME. THEREFORE, SPECIAL CHANGE OF BASIS METHOD LIKE ABOVE IS REQUIRED. 
    // REFERENCE: PAGE 99 OF MODERN ROBOTICS. 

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
    res.force.x = vec(0);
    res.force.y = vec(1);
    res.force.z = vec(2);
    res.torque.x = vec(3);
    res.torque.y = vec(4);
    res.torque.z = vec(5);

    return res;
}

geometry_msgs::msg::Twist Vector6dToTwist(const Vector6d &vec)
{
    geometry_msgs::msg::Twist res;
    res.linear.x = vec(0);
    res.linear.y = vec(1);
    res.linear.z = vec(2);
    res.angular.x = vec(3);
    res.angular.y = vec(4);
    res.angular.z = vec(5);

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
    res.x = vec(0);
    res.y = vec(1);
    res.z = vec(2);

    return res;
} 

Vector6d EnergyStateToVector6d(const iris_teleop::msg::EnergyState msg)
{
    Vector6d res;
    res << msg.energy_translation.x, msg.energy_translation.y, msg.energy_translation.z, msg.energy_orientation.x, msg.energy_orientation.y, msg.energy_orientation.z;
    return res;
}

iris_teleop::msg::EnergyState Vector6dToEnergyState(const Vector6d &vec)
{
    iris_teleop::msg::EnergyState state;
    state.energy_translation.x = vec(0);
    state.energy_translation.y = vec(1);
    state.energy_translation.z = vec(2);
    state.energy_orientation.x = vec(3);
    state.energy_orientation.y = vec(4);
    state.energy_orientation.z = vec(5);

    return state;
}
//===============================================================================

#endif























