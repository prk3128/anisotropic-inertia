#include <chrono>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <iris_teleop/msg/teleop_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <kdl/tree.hpp>
#include <kdl/chain.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainiksolvervel_wdls.hpp> // WDLS 솔버 헤더
#include <kdl_parser/kdl_parser.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>

using namespace Eigen;
using namespace std;
using namespace std::chrono_literals;

class ExcavatorTeleopNode : public rclcpp::Node
{
public:
  ExcavatorTeleopNode() : Node("excavator_teleop_node")
  {    
    joint_pub_ = this->create_publisher<sensor_msgs::msg::JointState>("/excavator/joint_states", 10);
    
    teleop_sub_ = this->create_subscription<iris_teleop::msg::TeleopState>(
        "Teleop_Local", 10, std::bind(&ExcavatorTeleopNode::teleopCallback, this, std::placeholders::_1));

    jac_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/excavator/jacobian", 10);

    initKDL();

    timer_ = this->create_wall_timer(5ms, std::bind(&ExcavatorTeleopNode::publishState, this));
  }

private:
  KDL::Chain kdl_chain_;
  std::shared_ptr<KDL::ChainFkSolverPos_recursive> fk_solver_;
  std::shared_ptr<KDL::ChainIkSolverVel_wdls> ik_solver_vel_; 
  std::shared_ptr<KDL::ChainJntToJacSolver> jac_solver_;
  
  KDL::JntArray q_current_;
  std::vector<std::string> joint_names_ = {
      "base_chassis_joint", 
      "chassis_boom_joint", 
      "boom_stick_joint", 
      "stick_bucket_joint"
  };

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  rclcpp::Subscription<iris_teleop::msg::TeleopState>::SharedPtr teleop_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr jac_pub_; 
  rclcpp::TimerBase::SharedPtr timer_;

  // 위치 및 자세 증분 제어를 위한 상태 변수
  bool is_first_msg_ = true;
  Vector3d p_master_prev_;
  Vector3d p_excavator_target_;
  
  Eigen::Quaterniond q_master_prev_;
  Eigen::Quaterniond q_excavator_target_;
  
  // 스케일링 및 가중치 파라미터
  double scale_factor_pos_ = 10.0; 
  double weight_pos_ = 1.0;  // 위치 에러 추종 우선순위
  double weight_ori_ = 1.0;  // 자세 에러 추종 우선순위 (너무 크면 위치 추종이 깨질 수 있음)
  double damping_lambda_ = 0.01; // 특이점 회피를 위한 Damping factor

  void initKDL()
  {
    KDL::Tree kdl_tree;
    std::string path = ament_index_cpp::get_package_share_directory("iris_localrobot_driver");
    std::string urdf_filename = path + "/robots/excavator/urdf/MathScavator9000_flat.SLDASM.urdf"; 

    if (!kdl_parser::treeFromFile(urdf_filename, kdl_tree)) {
      RCLCPP_ERROR(this->get_logger(), "Failed to parse URDF file");
      return;
    }

    if (!kdl_tree.getChain("world", "stick_bucket_link", kdl_chain_)) {
      RCLCPP_ERROR(this->get_logger(), "Failed to extract chain from world to stick_bucket_link");
      return;
    }

    fk_solver_ = std::make_shared<KDL::ChainFkSolverPos_recursive>(kdl_chain_);
    ik_solver_vel_ = std::make_shared<KDL::ChainIkSolverVel_wdls>(kdl_chain_);
    jac_solver_ = std::make_shared<KDL::ChainJntToJacSolver>(kdl_chain_);

    // 작업 공간(Task Space) 가중치 행렬 설정
    Eigen::MatrixXd W_ts = Eigen::MatrixXd::Identity(6, 6);
    W_ts(0, 0) = weight_pos_; // X
    W_ts(1, 1) = weight_pos_; // Y
    W_ts(2, 2) = weight_pos_; // Z
    W_ts(3, 3) = weight_ori_; // Roll
    W_ts(4, 4) = weight_ori_; // Pitch
    W_ts(5, 5) = weight_ori_; // Yaw
    
    ik_solver_vel_->setWeightTS(W_ts);
    ik_solver_vel_->setLambda(damping_lambda_);

    q_current_.resize(kdl_chain_.getNrOfJoints());
    KDL::SetToZero(q_current_);
  }

  void teleopCallback(const iris_teleop::msg::TeleopState::ConstPtr& msg)
  {
    Vector3d p_master_current(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
    Eigen::Quaterniond q_master_current(msg->pose.orientation.w, msg->pose.orientation.x, msg->pose.orientation.y, msg->pose.orientation.z);
    q_master_current.normalize();

    // 첫 메시지 수신 시 초기화
    if (is_first_msg_) {
      p_master_prev_ = p_master_current;
      q_master_prev_ = q_master_current;
      
      KDL::Frame frame_initial;
      fk_solver_->JntToCart(q_current_, frame_initial);
      p_excavator_target_ = Vector3d(frame_initial.p.x(), frame_initial.p.y(), frame_initial.p.z());
      
      double x, y, z, w;
      frame_initial.M.GetQuaternion(x, y, z, w);
      q_excavator_target_ = Eigen::Quaterniond(w, x, y, z);
      
      is_first_msg_ = false;
      return;
    }

    // 1. 위치 증분(Position Increment) 계산 및 누적
    Vector3d delta_p_master = p_master_current - p_master_prev_;
    p_master_prev_ = p_master_current;
    p_excavator_target_ += scale_factor_pos_ * delta_p_master;

    // 2. 자세 증분(Orientation Increment) 계산 및 누적
    Eigen::Quaterniond delta_q_master = q_master_current * q_master_prev_.inverse();
    delta_q_master.normalize();
    q_master_prev_ = q_master_current;
    
    q_excavator_target_ = delta_q_master * q_excavator_target_;
    q_excavator_target_.normalize();

    // 3. 현재 굴삭기의 End-Effector 포즈 계산 (FK)
    KDL::Frame frame_current;
    fk_solver_->JntToCart(q_current_, frame_current);
    Vector3d p_excavator_current(frame_current.p.x(), frame_current.p.y(), frame_current.p.z());
    
    double cx, cy, cz, cw;
    frame_current.M.GetQuaternion(cx, cy, cz, cw);
    Eigen::Quaterniond q_excavator_current(cw, cx, cy, cz);

    // 4. 에러 벡터 계산
    Vector3d error_p = p_excavator_target_ - p_excavator_current;
    
    Eigen::Quaterniond q_error = q_excavator_target_ * q_excavator_current.inverse();
    q_error.normalize();
    Eigen::AngleAxisd aa_error(q_error);
    Vector3d error_ori = aa_error.axis() * aa_error.angle();

    // 5. KDL Twist 생성 (에러를 속도 입력처럼 사용)
    KDL::Twist twist_error;
    twist_error.vel = KDL::Vector(error_p.x(), error_p.y(), error_p.z());
    twist_error.rot = KDL::Vector(error_ori.x(), error_ori.y(), error_ori.z());

    // 6. KDL 내장 WDLS 솔버를 이용한 역기구학 풀이
    KDL::JntArray delta_q(kdl_chain_.getNrOfJoints());
    int result = ik_solver_vel_->CartToJnt(q_current_, twist_error, delta_q);

    if (result >= 0) {
      // 7. 조인트 업데이트
      double gain = 0.5; // IK 수렴 속도 조절용 P-gain
      for (unsigned int i = 0; i < kdl_chain_.getNrOfJoints(); ++i) {
        q_current_(i) += gain * delta_q(i);
      }
    } else {
      RCLCPP_WARN(this->get_logger(), "WDLS Solver failed to find a solution!");
    }
  }

  void publishState()
  {
    // 1. Joint State 퍼블리시 (기존 코드)
    sensor_msgs::msg::JointState joint_msg;
    joint_msg.header.stamp = this->now();
    joint_msg.name = joint_names_;
    joint_msg.position.resize(kdl_chain_.getNrOfJoints());
    for (unsigned int i = 0; i < kdl_chain_.getNrOfJoints(); ++i) {
      joint_msg.position[i] = q_current_(i);
    }
    joint_pub_->publish(joint_msg);

    // 2. [추가] Jacobian 퍼블리시
    KDL::Jacobian jacobian_kdl(kdl_chain_.getNrOfJoints());
    jac_solver_->JntToJac(q_current_, jacobian_kdl);

    std_msgs::msg::Float64MultiArray jac_msg;
    // 6 x N 자코비안 행렬을 1차원 배열로 펼치기 (Row-major)
    for (unsigned int i = 0; i < 6; ++i) {
      for (unsigned int j = 0; j < kdl_chain_.getNrOfJoints(); ++j) {
        jac_msg.data.push_back(jacobian_kdl(i, j));
      }
    }
    
    // (선택) Layout 정보를 담아주면 받는 쪽에서 파싱하기 좋습니다.
    jac_msg.layout.dim.resize(2);
    jac_msg.layout.dim[0].label = "rows";
    jac_msg.layout.dim[0].size = 6;
    jac_msg.layout.dim[0].stride = 6 * kdl_chain_.getNrOfJoints();
    jac_msg.layout.dim[1].label = "cols";
    jac_msg.layout.dim[1].size = kdl_chain_.getNrOfJoints();
    jac_msg.layout.dim[1].stride = kdl_chain_.getNrOfJoints();

    jac_pub_->publish(jac_msg);
  }
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ExcavatorTeleopNode>());
  rclcpp::shutdown();
  return 0;
}