#include <cmath>
#include <iostream>

#include <franka/exception.h>
#include <franka/robot.h>

#include "examples_common.h"
#include <Eigen/Core>
#include <Eigen/Eigen>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <array>
#include <chrono>
#include <csignal>
#include <franka/control_types.h>
#include <franka/model.h>
#include <franka/rate_limiting.h>
#include <franka/robot.h>
#include <franka/robot_state.h>
#include <fstream>
#include <iostream>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <std_msgs/msg/bool.hpp>
#include <mutex>
#include <thread>
#include <iomanip>

#include "rclcpp/rclcpp.hpp"
#include "iris_mathlib.h"

using namespace std;
using namespace Eigen;

#define G 9.81

mutex mutex_ext_wrench;
Eigen::Vector3d ext_force{0, 0, 0}, ext_torque{0, 0, 0};

inline Eigen::Vector3d vector_to_eigen(const geometry_msgs::msg::Vector3 &in) 
{
    return {in.x, in.y, in.z};
}

bool ft_ready{false};
void callback_wrench(const geometry_msgs::msg::WrenchStamped::ConstPtr &msg) {
  lock_guard<mutex> lock(mutex_ext_wrench);
  ft_ready = true;
  ext_force = vector_to_eigen(msg->wrench.force);
  ext_torque = vector_to_eigen(msg->wrench.torque);
}

void shutdown_gracefully(int signal) 
{
  rclcpp::shutdown();
  this_thread::sleep_for(chrono::milliseconds(500));
  exit(signal);
}

int main(int argc, char **argv)
{
  signal(SIGINT, shutdown_gracefully);

  try
  {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("gravity_estimator");
    
    string robot_ip = get_safe_param<string>(node, "robot_ip", "172.16.0.41");
    string ft_data_topic = get_safe_param<string>(node, "ft_data_topic", "netft_data");
    string robot_place = get_safe_param<string>(node, "robot_place", "local");
    string robot_side = get_safe_param<string>(node, "robot_side", "left");
    string package_path = get_safe_param<string>(node, "package_path", "/home/joongku/ros2/bimanualteleop_ws/src/iris_humaninterface/iris_localrobot_driver");

    double WorldToBase_Roll = get_safe_param<double>(node, "WorldToBase_Roll", -0.831);
    double WorldToBase_Pitch = get_safe_param<double>(node, "WorldToBase_Pitch", 0.212);
    double WorldToBase_Yaw = get_safe_param<double>(node, "WorldToBase_Yaw", -0.155);
    const Vector3d original_g(0, 0, -9.81);
    Matrix3d R_WorldToBase;
    R_WorldToBase = AngleAxisd(WorldToBase_Yaw, Vector3d::UnitZ()) * AngleAxisd(WorldToBase_Pitch, Vector3d::UnitY()) * AngleAxisd(WorldToBase_Roll, Vector3d::UnitX());
    Affine3d T_WorldToBase(R_WorldToBase);

    auto ft_sub = node->create_subscription<geometry_msgs::msg::WrenchStamped>(ft_data_topic, rclcpp::SensorDataQoS(), callback_wrench);

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    std::thread executor_thread(std::bind(&rclcpp::executors::MultiThreadedExecutor::spin, &executor));

    auto move_franka = [&]{
      franka::Robot robot(robot_ip.c_str(), franka::RealtimeConfig::kIgnore);
      robot.automaticErrorRecovery();

      robot.setJointImpedance({{3000, 3000, 3000, 2500, 2500, 2000, 2000}});
      robot.setCartesianImpedance({{3000, 3000, 3000, 300, 300, 300}});

      robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                  {{500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0}},
                                  {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                  {{500.0, 500.0, 500.0, 500.0, 500.0, 500.0}});

      robot.setEE({{1, 0, 0, 0,
                    0, 1, 0, 0,
                    0, 0, 1, 0,
                    0, 0, 0, 1}});

      franka::Model model = robot.loadModel();

      std::vector<std::array<double, 7>> q_goal_vector;
      if(robot_side == "right")
      {
        if (robot_place == "local")
        {
            // == WHEN ROBOT IS IN TILTED BASE
            q_goal_vector.push_back({{0.6827474503718699, -0.19578549167478088, 1.0756963216625584, -1.3033826861331144, -0.15150956816803987, 1.1115481765270232, -0.20567170559200973}});
            q_goal_vector.push_back({{-0.7864538538367659, -0.9732003246859501, 0.8942113610345218, -1.890027364599868, -0.13192533723513283, 3.6, 0.012850423679080394}});
            q_goal_vector.push_back({{-0.7864538538367659, -0.9732003246859501, 0.8942113610345218, -1.890027364599868, -0.13192533723513283, 3.0, 0.012850423679080394}});
            q_goal_vector.push_back({{-0.7864538538367659, -0.9732003246859501, 0.8942113610345218, -1.890027364599868, -0.13192533723513283, 2.4, 0.012850423679080394}});
            q_goal_vector.push_back({{-0.7864538538367659, -0.9732003246859501, 0.8942113610345218, -1.890027364599868, -0.13192533723513283, 1.8, 0.012850423679080394}});
            q_goal_vector.push_back({{-0.7864538538367659, -0.9732003246859501, 0.8942113610345218, -1.890027364599868, -0.13192533723513283, 1.2, 0.012850423679080394}});
            q_goal_vector.push_back({{-0.7864538538367659, -0.9732003246859501, 0.8942113610345218, -1.890027364599868, -0.13192533723513283, 0.6, 0.012850423679080394}});
            q_goal_vector.push_back({{-0.7747594748630857, -0.7896482353522978, 0.9135203919076083, -1.727412142265372, 2.7, 1.6481779205690001, 0.27035208265946264}});
            q_goal_vector.push_back({{-0.7747594748630857, -0.7896482353522978, 0.9135203919076083, -1.727412142265372, 1.8, 1.6481779205690001, 0.27035208265946264}});
            q_goal_vector.push_back({{-0.7747594748630857, -0.7896482353522978, 0.9135203919076083, -1.727412142265372, 0.9, 1.6481779205690001, 0.27035208265946264}});
            q_goal_vector.push_back({{-0.7747594748630857, -0.7896482353522978, 0.9135203919076083, -1.727412142265372, 0.0, 1.6481779205690001, 0.27035208265946264}});
            q_goal_vector.push_back({{-0.7747594748630857, -0.7896482353522978, 0.9135203919076083, -1.727412142265372, -0.9, 1.6481779205690001, 0.27035208265946264}});
            q_goal_vector.push_back({{-0.7747594748630857, -0.7896482353522978, 0.9135203919076083, -1.727412142265372, -1.8, 1.6481779205690001, 0.27035208265946264}});
            q_goal_vector.push_back({{-0.7747594748630857, -0.7896482353522978, 0.9135203919076083, -1.727412142265372, -2.7, 1.6481779205690001, 0.27035208265946264}});
            q_goal_vector.push_back({{-0.5905703967245002, -0.5768694119454952, 0.8530325859074818, -1.6389185395817383, 0.179038085228867, 2.3746479644372798, 0.26952407440739784}});
            q_goal_vector.push_back({{-0.7079102775674116, -1.187508739772762, 0.5481180289750501, -1.8296646106954206, -0.3866167079838484, 2.055349918480937, -0.3544076128684812}});
            q_goal_vector.push_back({{-1.1193180473803443, -1.1737172372048361, 0.7356098319925227, -1.6026192577839322, -0.8084609195932151, 0.9878341045456537, -0.8961521132671909}});
        }
        else if (robot_place == "remote")
        {
            // == WHEN ROBOT IS IN FLAT BASE
            q_goal_vector.push_back({{0.018822042404953367, -0.20294321437633855, -0.028148480185997526, -1.7588073024899529, -0.053334423316849594, 1.664821518977483, -0.2118890734644006}});
            q_goal_vector.push_back({{0.052158160375914, -0.21613812058424522, -0.1462939853758562, -1.7576948452725814, 1.537712394057468, 1.4633329443091314, -0.21104480722339614}});
            q_goal_vector.push_back({{0.09660274892418833, -0.2192071445531957, -0.15644510779795723, -1.7499111321068042, 1.5156046231603058, 1.4642357821089276, -2.319651528982239}});
            q_goal_vector.push_back({{0.21684865969162045, -0.20214296706161766, -0.18103466309719216, -1.6514780444095007, 2.2257666900133986, 1.6420788025061288, -1.145358991399489}});
            q_goal_vector.push_back({{0.07160524942488054, -0.23353349721057642, 0.0072934208354752785, -1.7863915964230437, -2.272604143738746, 1.602685273692184, 0.3292162126065454}});
            q_goal_vector.push_back({{0.17207200292126695, -0.3066727801848559, -0.1255428745456311, -1.907029448815731, -1.5601216912670037, 1.59041225346569, -0.9328823264319862}});
            q_goal_vector.push_back({{0.296132945558481, -0.3660456300794545, -0.2901503787308968, -2.101840082115906, 0.04852286463482779, 2.8385641675980136, -0.01302872120129105}});
            q_goal_vector.push_back({{0.3720736625383843, -0.22969494370062718, -0.3809142075197942, -1.8379509983725812, -0.07442982469541104, 3.6243694408008356, -1.558143971749064}});
            q_goal_vector.push_back({{0.6737027526940907, -0.520665752235212, -0.47257650320116584, -2.086108931123164, 0.8226675700761253, 1.0088200050663767, 0.01284513322631222}});
            q_goal_vector.push_back({{-0.26899451451194556, -0.36793807853674154, 0.3482262871292495, -1.8893814732177185, -0.8432313393565543, 1.1510927589005895, -1.0132065454998778}});
            q_goal_vector.push_back({{-0.03143503798047702, -0.054301777752355826, -0.04726183122971271, -1.1393043974751795, -0.07566939653290643, 3.3838909632071066, -1.0081612065316474}});
        }

      }
      else if (robot_side == "left")
      { 

        if (robot_place == "local")
        {
            // == WHEN ROBOT IS IN TILTED BASE
            q_goal_vector.push_back({{-0.3475055712412067, -0.4239630611614608, -1.1241906579586498, -1.2514291560075792, -0.19363210762374108, 1.0339960502783458, -0.25609705109192255}});
            q_goal_vector.push_back({{0.9368429567521077, -0.9405107572166714, -1.1445647876534546, -1.6225410450035154, 0.011179506976571349, 3.6, -0.22196456157219152}});
            q_goal_vector.push_back({{0.9368429567521077, -0.9405107572166714, -1.1445647876534546, -1.6225410450035154, 0.011179506976571349, 3.0, -0.22196456157219152}});
            q_goal_vector.push_back({{0.9368429567521077, -0.9405107572166714, -1.1445647876534546, -1.6225410450035154, 0.011179506976571349, 2.4, -0.22196456157219152}});
            q_goal_vector.push_back({{0.9368429567521077, -0.9405107572166714, -1.1445647876534546, -1.6225410450035154, 0.011179506976571349, 1.8, -0.22196456157219152}});
            q_goal_vector.push_back({{0.9368429567521077, -0.9405107572166714, -1.1445647876534546, -1.6225410450035154, 0.011179506976571349, 1.2, -0.22196456157219152}});
            q_goal_vector.push_back({{0.9368429567521077, -0.9405107572166714, -1.1445647876534546, -1.6225410450035154, 0.011179506976571349, 0.6, -0.22196456157219152}});
            q_goal_vector.push_back({{1.1392523646916088, -0.875322271070982, -1.0129773548444112, -1.6638263815662502, 2.7, 1.6036313731786278, 0.1236296213559776}});
            q_goal_vector.push_back({{1.1392523646916088, -0.875322271070982, -1.0129773548444112, -1.6638263815662502, 1.8, 1.6036313731786278, 0.1236296213559776}});
            q_goal_vector.push_back({{1.1392523646916088, -0.875322271070982, -1.0129773548444112, -1.6638263815662502, 0.9, 1.6036313731786278, 0.1236296213559776}});
            q_goal_vector.push_back({{1.1392523646916088, -0.875322271070982, -1.0129773548444112, -1.6638263815662502, 0.0, 1.6036313731786278, 0.1236296213559776}});
            q_goal_vector.push_back({{1.1392523646916088, -0.875322271070982, -1.0129773548444112, -1.6638263815662502, -0.9, 1.6036313731786278, 0.1236296213559776}});
            q_goal_vector.push_back({{1.1392523646916088, -0.875322271070982, -1.0129773548444112, -1.6638263815662502, -1.8, 1.6036313731786278, 0.1236296213559776}});
            q_goal_vector.push_back({{1.1392523646916088, -0.875322271070982, -1.0129773548444112, -1.6638263815662502, -2.7, 1.6036313731786278, 0.1236296213559776}});
            q_goal_vector.push_back({{0.5564068389955916, -0.5864106548961839, -0.6947988724829688, -1.590813829137518, 1.0993216698235935, 2.0310072397391, -0.22074968186434774}});
            q_goal_vector.push_back({{0.5575300212073744, -0.7132955964076269, -0.6072476151766711, -1.7595022963392655, -0.24319971407779153, 2.234019190188944, 0.6125615584174092}});
            q_goal_vector.push_back({{0.7658646294108608, -0.7883431473496864, -0.5931853707567987, -1.6282025890617755, -0.40692078383101354, 1.0382071375191235, 0.5155205642442467}});
        }
        else if (robot_place == "remote")
        {
            // == WHEN ROBOT IS IN FLAT BASE
            q_goal_vector.push_back({{0.018822042404953367, -0.20294321437633855, -0.028148480185997526, -1.7588073024899529, -0.053334423316849594, 1.664821518977483, -0.2118890734644006}});
            q_goal_vector.push_back({{0.052158160375914, -0.21613812058424522, -0.1462939853758562, -1.7576948452725814, 1.537712394057468, 1.4633329443091314, -0.21104480722339614}});
            q_goal_vector.push_back({{0.09660274892418833, -0.2192071445531957, -0.15644510779795723, -1.7499111321068042, 1.5156046231603058, 1.4642357821089276, -2.319651528982239}});
            q_goal_vector.push_back({{0.21684865969162045, -0.20214296706161766, -0.18103466309719216, -1.6514780444095007, 2.2257666900133986, 1.6420788025061288, -1.145358991399489}});
            q_goal_vector.push_back({{0.07160524942488054, -0.23353349721057642, 0.0072934208354752785, -1.7863915964230437, -2.272604143738746, 1.602685273692184, 0.3292162126065454}});
            q_goal_vector.push_back({{0.17207200292126695, -0.3066727801848559, -0.1255428745456311, -1.907029448815731, -1.5601216912670037, 1.59041225346569, -0.9328823264319862}});
            q_goal_vector.push_back({{0.296132945558481, -0.3660456300794545, -0.2901503787308968, -2.101840082115906, 0.04852286463482779, 2.8385641675980136, -0.01302872120129105}});
            q_goal_vector.push_back({{0.3720736625383843, -0.22969494370062718, -0.3809142075197942, -1.8379509983725812, -0.07442982469541104, 3.6243694408008356, -1.558143971749064}});
            q_goal_vector.push_back({{0.6737027526940907, -0.520665752235212, -0.47257650320116584, -2.086108931123164, 0.8226675700761253, 1.0088200050663767, 0.01284513322631222}});
            q_goal_vector.push_back({{-0.26899451451194556, -0.36793807853674154, 0.3482262871292495, -1.8893814732177185, -0.8432313393565543, 1.1510927589005895, -1.0132065454998778}});
            q_goal_vector.push_back({{-0.03143503798047702, -0.054301777752355826, -0.04726183122971271, -1.1393043974751795, -0.07566939653290643, 3.3838909632071066, -1.0081612065316474}});
        }
      }
      else
      {
          throw 99;
      }

      

      this_thread::sleep_for(chrono::milliseconds(1000));
      if (!ft_ready)
      {
          throw 88;
      }
      

      std::vector<std::tuple<Eigen::Affine3d, Eigen::Vector3d, Eigen::Vector3d>> data;
      bool first_computation = true;
      VectorXd mg_first, g_first, com_first;
      Vector3d force_bias_first, torque_bias_first;
      double m_first;

      int pose_num = 0;

      for (auto &q_goal_arr : q_goal_vector) 
      {
          cout << "--------------------\nMoving to pose " << pose_num + 1 << "/ " << q_goal_vector.size() << endl;
          pose_num++;

          MotionGenerator motion_generator(0.2, q_goal_arr);
          robot.control(motion_generator);

          auto robot_state = robot.readOnce();

          std::cout << "Finished moving to desired joint configuration.\nWait... "<< std::endl;

          this_thread::sleep_for(chrono::milliseconds(200));
          Vector3d avg_force, avg_torque;
          Eigen::Matrix4d avg_pose;
          avg_force.setZero();
          avg_torque.setZero();
          avg_pose.setZero();

          {
              std::vector<Vector3d> forces, torques;
              std::vector<Eigen::Matrix4d> poses;

              const int num_readings = 1000;
              std::vector<franka::RobotState> robot_states;
              for (int i = 0; i < num_readings; ++i) 
              {
                  robot_state = robot.readOnce();
                  robot_states.push_back(robot_state);
                  Eigen::Affine3d pose(Eigen::Matrix4d::Map(robot_state.O_T_EE.data())); // Extract rotation and translation
                  Vector3d force{0, 0, 0}, torque{0, 0, 0};
                  {
                      lock_guard<mutex> lock(mutex_ext_wrench);
                      force = ext_force;
                      torque = ext_torque;
                  }
                  forces.push_back(force);
                  torques.push_back(torque);
                  poses.push_back(pose.matrix());
                  this_thread::sleep_for(chrono::milliseconds(1));
              }

              for (int i = 0; i < num_readings; ++i) 
              {
                  avg_pose += poses[i];
              }
              avg_pose /= num_readings;
              for (int i = 0; i < forces.size(); ++i) 
              {
                  avg_force += forces[i];
                  avg_torque += torques[i];
              }
              avg_force /= forces.size();
              avg_torque /= torques.size();

              avg_pose.topLeftCorner(3, 3).normalize();
              avg_pose(3, 3) = 1.0;

              avg_pose = T_WorldToBase.matrix() * avg_pose;

              double force_error{0}, torque_error{0}, position_error{0};
              for (auto i = 0; i < num_readings; ++i) 
              {
                  force_error += (forces[i] - avg_force).norm();
                  torque_error += (torques[i] - avg_torque).norm();
                  position_error += (poses[i].topRightCorner(3, 1) - avg_pose.topRightCorner(3, 1)).norm();
              }
              force_error = sqrt(force_error) / num_readings;
              torque_error = sqrt(torque_error) / num_readings;
              position_error = sqrt(position_error) / num_readings;
              cout << "Avg pose: \n" << avg_pose << " " << force_error << endl;
              cout << "Avg force: \n" << avg_force.transpose() << " " << torque_error << endl;
              cout << "Avg torque: \n" << avg_torque.transpose() << " " << position_error << endl;
          }

          robot_state = robot.readOnce();
          cout << "Finished reading the robot state" << endl;

          data.emplace_back(Affine3d{avg_pose}, avg_force, avg_torque);

          if (data.size() > 3) 
          {
              // Perform estimation here
              size_t num_data_items = data.size();
              MatrixXd rotations = MatrixXd::Zero(num_data_items * 3, 3);
              MatrixXd rotations_inverse = MatrixXd::Zero(num_data_items * 3, 3);
              MatrixXd translations = MatrixXd::Zero(num_data_items * 3, 1);
              MatrixXd forces = MatrixXd::Zero(num_data_items * 3, 1);
              MatrixXd forces_skew = MatrixXd::Zero(num_data_items * 3, 3);
              MatrixXd torques = MatrixXd::Zero(num_data_items * 3, 1);

              // populate the matrices
              size_t row = 0;
              for (const auto &item : data) 
              {
                  Vector3d force, torque, translation;
                  Matrix3d rotation, rotation_inverse;
                  rotation = get<0>(item).rotation();
                  rotation_inverse = rotation.inverse();
                  translation = get<0>(item).translation();
                  force = get<1>(item);
                  torque = get<2>(item);
                  rotations.block(row, 0, 3, 3) = rotation;
                  rotations_inverse.block(row, 0, 3, 3) = rotation_inverse;
                  translations.block(row, 0, 3, 1) = translation;
                  forces.block(row, 0, 3, 1) = force;
                  forces_skew.block(row, 0, 3, 3) = skew(force);
                  torques.block(row, 0, 3, 1) = torque;

                  row += 3;
              }

              MatrixXd A1, b1;
              A1 = MatrixXd::Zero(num_data_items * 3, 6);
              b1 = MatrixXd::Zero(num_data_items * 3, 1);
              // populate the matrices
              row = 0;
              for (const auto &item : data) 
              {
                  Vector3d force, torque, translation;
                  Matrix3d rotation, rotation_inverse;
                  rotation = get<0>(item).rotation();
                  rotation_inverse = rotation.inverse();
                  force = get<1>(item);

                  A1.block(row, 0, 3, 3) = Matrix3d::Identity();
                  A1.block(row, 3, 3, 3) = rotation_inverse; // TODO: or transpose???
                  b1.block(row, 0, 3, 1) = force;

                  row += 3;
              }

              VectorXd x1;
              x1 = A1.fullPivHouseholderQr().solve(b1);
              VectorXd mg, g, com;
              Vector3d force_bias, torque_bias;
              double m;
              force_bias = Vector3d{x1(0), x1(1), x1(2)};

              MatrixXd A2, b2;
              A2 = MatrixXd::Zero(num_data_items * 3, 6);
              b2 = MatrixXd::Zero(num_data_items * 3, 1);
              // populate the matrices
              row = 0;
              for (const auto &item : data) 
              {
                  Vector3d force, torque, translation;
                  Matrix3d rotation, rotation_inverse;
                  rotation = get<0>(item).rotation();
                  rotation_inverse = rotation.inverse();
                  translation = get<0>(item).translation();
                  force = get<1>(item);
                  torque = get<2>(item);

                  A2.block(row, 0, 3, 3) = Matrix3d::Identity();
                  A2.block(row, 3, 3, 3) = -skew(force - force_bias);
                  b2.block(row, 0, 3, 1) = torque;

                  row += 3;
              }

              VectorXd x2;
              x2 = A2.fullPivHouseholderQr().solve(b2);

              torque_bias = Vector3d{x2(0), x2(1), x2(2)};
              mg = Vector3d{x1(3), x1(4), x1(5)};
              com = Vector3d{x2(3), x2(4), x2(5)};
              m = mg.norm() / G;
              g = mg / m;

              cout << "---" << endl;
              cout << "Results: " << endl;
              // Solve the least squares problems

              cout << "const Vector3d &gravity_earth = {" << g.x() << ", " << g.y() << ", " << g.z() << "}," << endl;
              cout << "const double &m_load = " << m << ", " << endl;
              cout << "const Vector3d &force_offset= {" << force_bias.x() << ", " << force_bias.y() << ", " << force_bias.z() << "}," << endl;
              cout << "const Vector3d &torque_offset = {" << torque_bias.x() << ", " << torque_bias.y() << ", " << torque_bias.z() << "}," << endl;
              cout << "const Vector3d &EE_x_Cload = {" << com.x() << ", " << com.y() << ", " << com.z() << "}" << endl;

              if (first_computation) 
              {
                  first_computation = false;
                  g_first = g;
                  m_first = m;
                  force_bias_first = force_bias;
                  torque_bias_first = torque_bias;
                  com_first = com;
              } 
              else 
              {
                  cout << "---" << endl;
                  cout << "gravity estimation error = " << (g - g_first).norm() << endl;
                  cout << "m estimation error = " << abs(m - m_first) << endl;
                  cout << "force_bias estimation error = "
                      << (force_bias - force_bias_first).norm() << endl;
                  cout << "torque_bias estimation error = "
                      << (torque_bias - torque_bias_first).norm() << endl;
                  cout << "com estimation error = " << (com - com_first).norm() << endl;

                  g_first = g;
                  m_first = m;
                  force_bias_first = force_bias;
                  torque_bias_first = torque_bias;
                  com_first = com;
              }
          }
          this_thread::sleep_for(chrono::milliseconds(100));
      }

      cout << "Total computation" << endl;
      size_t num_data_items = data.size();
      MatrixXd rotations = MatrixXd::Zero(num_data_items * 3, 3);
      MatrixXd rotations_inverse = MatrixXd::Zero(num_data_items * 3, 3);
      MatrixXd translations = MatrixXd::Zero(num_data_items * 3, 1);
      MatrixXd forces = MatrixXd::Zero(num_data_items * 3, 1);
      MatrixXd forces_skew = MatrixXd::Zero(num_data_items * 3, 3);
      MatrixXd torques = MatrixXd::Zero(num_data_items * 3, 1);

      // populate the matrices
      size_t row = 0;
      for (const auto &item : data) 
      {
          Vector3d force, torque, translation;
          Matrix3d rotation, rotation_inverse;
          rotation = get<0>(item).rotation();
          rotation_inverse = rotation.inverse();
          translation = get<0>(item).translation();
          force = get<1>(item);
          torque = get<2>(item);
          rotations.block(row, 0, 3, 3) = rotation;
          rotations_inverse.block(row, 0, 3, 3) = rotation_inverse;
          translations.block(row, 0, 3, 1) = translation;
          forces.block(row, 0, 3, 1) = force;
          forces_skew.block(row, 0, 3, 3) = skew(force);
          torques.block(row, 0, 3, 1) = torque;

          row += 3;
      }

      // cout << "---" << endl;
      // cout << "Rotations: " << endl;
      // cout << rotations << endl;
      // cout << "Inverse rotations: " << endl;
      // cout << rotations_inverse << endl;
      // cout << "Translations: " << endl;
      // cout << translations << endl;
      // cout << "Forces: " << endl;
      // cout << forces << endl;
      // cout << "torques: " << endl;
      // cout << torques << endl;

      MatrixXd A1, b1;
      A1 = MatrixXd::Zero(num_data_items * 3, 6);
      b1 = MatrixXd::Zero(num_data_items * 3, 1);
      // populate the matrices
      row = 0;
      for (const auto &item : data) 
      {
          Vector3d force, torque, translation;
          Matrix3d rotation, rotation_inverse;
          rotation = get<0>(item).rotation();
          rotation_inverse = rotation.inverse();
          force = get<1>(item);

          A1.block(row, 0, 3, 3) = Matrix3d::Identity();
          A1.block(row, 3, 3, 3) = rotation_inverse; // TODO: or transpose???
          b1.block(row, 0, 3, 1) = force;

          row += 3;
      }

      // cout << "---" << endl;
      // cout << "A1: " << endl;
      // cout << A1 << endl;
      // cout << "b1: " << endl;
      // cout << b1 << endl;

      VectorXd x1;
      x1 = A1.fullPivHouseholderQr().solve(b1);
      VectorXd mg, g, com;
      Vector3d force_bias, torque_bias;
      force_bias = Vector3d{x1(0), x1(1), x1(2)};

      MatrixXd A2, b2;
      A2 = MatrixXd::Zero(num_data_items * 3, 6);
      b2 = MatrixXd::Zero(num_data_items * 3, 1);
      // populate the matrices
      row = 0;
      for (const auto &item : data) 
      {
          Vector3d force, torque, translation;
          Matrix3d rotation, rotation_inverse;
          rotation = get<0>(item).rotation();
          rotation_inverse = rotation.inverse();
          translation = get<0>(item).translation();
          force = get<1>(item);
          torque = get<2>(item);

          A2.block(row, 0, 3, 3) = Matrix3d::Identity();
          A2.block(row, 3, 3, 3) = -skew(force - force_bias);
          b2.block(row, 0, 3, 1) = torque;

          row += 3;
      }

      VectorXd x2;
      x2 = A2.fullPivHouseholderQr().solve(b2);

      torque_bias = Vector3d{x2(0), x2(1), x2(2)};
      mg = Vector3d{x1(3), x1(4), x1(5)};
      com = Vector3d{x2(3), x2(4), x2(5)};
      double m = mg.norm() / G;
      g = mg / m;

      // cout << "A2: " << endl;
      // cout << A2 << endl;
      // cout << "b2: " << endl;
      // cout << b2 << endl;

      // cout << "---" << endl;
      // cout << "Results: " << endl;
      // // Solve the least squares problems

      // cout << "\tmg = " << mg.transpose() << endl;
      // cout << "\tg = " << g.transpose() << endl;
      // cout << "\tm = " << m << endl;
      // cout << "\tf_b = " << force_bias.transpose() << endl;
      // cout << "\tt_b = " << torque_bias.transpose() << endl;
      // cout << "\tcom = " << com.transpose() << endl;

      cout<<robot_side<<":"<<endl;
      cout<<"<param name=\"gravity_earth_x\" type=\"double\" value=\" " << g.x() << "\"/>" <<endl;
      cout<<"<param name=\"gravity_earth_y\" type=\"double\" value=\" " << g.y() << "\"/>" <<endl;
      cout<<"<param name=\"gravity_earth_z\" type=\"double\" value=\" " << g.z() << "\"/>" <<endl;
      cout<<"<param name=\"m_load\" type=\"double\" value=\" " << m << "\"/>" <<endl;
      cout<<"<param name=\"force_offset_x\" type=\"double\" value=\" " << force_bias.x() << "\"/>" <<endl;
      cout<<"<param name=\"force_offset_y\" type=\"double\" value=\" " << force_bias.y() << "\"/>" <<endl;
      cout<<"<param name=\"force_offset_z\" type=\"double\" value=\" " << force_bias.z() << "\"/>" <<endl;
      cout<<"<param name=\"torque_offset_x\" type=\"double\" value=\" " << torque_bias.x() << "\"/>" <<endl;
      cout<<"<param name=\"torque_offset_y\" type=\"double\" value=\" " << torque_bias.y() << "\"/>" <<endl;
      cout<<"<param name=\"torque_offset_z\" type=\"double\" value=\" " << torque_bias.z() << "\"/>" <<endl;
      cout<<"<param name=\"EE_x_Cload_x\" type=\"double\" value=\" " << com.x() << "\"/>" <<endl;
      cout<<"<param name=\"EE_x_Cload_y\" type=\"double\" value=\" " << com.y() << "\"/>" <<endl;
      cout<<"<param name=\"EE_x_Cload_z\" type=\"double\" value=\" " << com.z() << "\"/>" <<endl;

      ofstream param_yaml(package_path + "/config/" + robot_place + "_" + robot_side +"_gravity_params.yaml");
      if(param_yaml.is_open())
      {
          param_yaml << "/**:" <<"\n";
          param_yaml << "  ros__parameters:" <<"\n";
          param_yaml << "    gravity_earth_x: " << g.x() << "\n";
          param_yaml << "    gravity_earth_y: " << g.y() << "\n";
          param_yaml << "    gravity_earth_z: " << g.z() << "\n";
          param_yaml << "    m_load: " << m << "\n";
          param_yaml << "    force_offset_x: " << force_bias.x() << "\n";
          param_yaml << "    force_offset_y: " << force_bias.y() << "\n";
          param_yaml << "    force_offset_z: " << force_bias.z() << "\n";
          param_yaml << "    torque_offset_x: " << torque_bias.x() << "\n";
          param_yaml << "    torque_offset_y: " << torque_bias.y() << "\n";
          param_yaml << "    torque_offset_z: " << torque_bias.z() << "\n";
          param_yaml << "    EE_x_Cload_x: " << com.x() << "\n";
          param_yaml << "    EE_x_Cload_y: " << com.y() << "\n";
          param_yaml << "    EE_x_Cload_z: " << com.z() << "\n";
      }
      param_yaml.close();

      // cout << "const Vector3d &gravity_earth = {" << g.x() << ", " << g.y() << ", " << g.z() << "}," << endl;
      // cout << "const double &m_load = " << m << ", " << endl;
      // cout << "const Vector3d &force_offset= {" << force_bias.x() << ", " << force_bias.y() << ", " << force_bias.z() << "}," << endl;
      // cout << "const Vector3d &torque_offset = {" << torque_bias.x() << ", " << torque_bias.y() << ", " << torque_bias.z() << "}," << endl;
      // cout << "const Vector3d &EE_x_Cload = {" << com.x() << ", " << com.y() << ", " << com.z() << "}" << endl;

      // - FINALLY, MOVE TO STARTING POSITION
      if(robot_side == "right")
      {
          std::array<double, 7> q_start{0.018822042404953367, -0.20294321437633855, -0.028148480185997526, -1.7588073024899529, -0.053334423316849594, 1.664821518977483, -0.2118890734644006};
          MotionGenerator motion_generator(0.3, q_start);
          robot.control(motion_generator);
      }
      else if (robot_side == "left")
      {
          std::array<double, 7> q_start{0.018822042404953367, -0.20294321437633855, -0.028148480185997526, -1.7588073024899529, -0.053334423316849594, 1.664821518977483, -0.2118890734644006};
          MotionGenerator motion_generator(0.3, q_start);
          robot.control(motion_generator);
      }
      shutdown_gracefully(1);
    };
    std::thread franka_thread(move_franka);
    

    executor_thread.join();
    franka_thread.join();
  }
  catch (const franka::Exception &e) 
  {
      std::cout << e.what() << std::endl;
      return -1;
  } catch (const int &e)
  {
      if (e == 99)
      {
          cout<<"PLEASE SPECIFY WHICH SIDE OF THE ROBOT TO COMPENSATE GRAVITY"<<endl;
          cout<<"PUT PARAMETER ON LAUNCH FILE!!!"<<endl;
      }
      else if (e == 88)
      {
          cout<<"FT SENSOR IS NOT CONNECTED!!!"<<endl;
          cout<<"PLEASE CONNECT FT SENSOR OR CHECK TOPIC NAME"<<endl;
      }
  }

  return 0;

}