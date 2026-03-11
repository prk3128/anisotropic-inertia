#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "sensor_msgs/msg/joint_state.hpp" // Include for JointState message

#include <vector>
#include <string>
#include <cmath> // For M_PI

// Define a common prefix for frame IDs
const std::string FRAME_ID_PREFIX = "rohand_";

// Robot Hand Joint Configuration (in degrees)
// Corresponds to: ['thumb', 'index', 'middle', 'ring', 'little', 'thumb_rotation']
const std::vector<double> MIN_JOINT_ANGLES = {-12.69, 91.00, 89.58, 89.47, 88.05, 0.00};
const std::vector<double> MAX_JOINT_ANGLES = {36.76, 180.91, 178.52, 179.04, 177.33, 90.00};

const int NUM_QUANTIZATION_STEPS = 10; // Divide the 0-1 input range into 20 steps

class SenseGloveToRobotHandNode : public rclcpp::Node
{
public:
    SenseGloveToRobotHandNode() : Node("senseglove_to_robot_hand_node")
    {
        left_glove_data_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>("/SG_left/finger_flexions", 10, std::bind(&SenseGloveToRobotHandNode::left_glove_data_callback, this, std::placeholders::_1));
        right_glove_data_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>("/SG_right/finger_flexions", 10, std::bind(&SenseGloveToRobotHandNode::right_glove_data_callback, this, std::placeholders::_1));

        rohand_data_sub_ = this->create_subscription<sensor_msgs::msg::JointState>("/rohand/current_joint_states", 10, std::bind(&SenseGloveToRobotHandNode::rohand_data_callback, this, std::placeholders::_1));

        joint_states_publisher_ = this->create_publisher<sensor_msgs::msg::JointState>("/rohand/target_joint_states",10);
        left_glove_feedback_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("SG_left/finger_feedback", 10);
        right_glove_feedback_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("SG_right/finger_feedback", 10);

        // Initialize joint names for the robot hand
        robot_joint_names_ = {"thumb", "index", "middle", "ring", "little", "thumb_rotation"};

        RCLCPP_INFO(this->get_logger(), "SenseGlove to Robot Hand Node initialized.");
    }

private:
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr left_glove_data_sub_, right_glove_data_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr rohand_data_sub_;

    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_states_publisher_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr left_glove_feedback_pub_, right_glove_feedback_pub_;

    std::vector<std::string> robot_joint_names_;

    double scale_value_to_robot_range(double normalized_sg_value, double robot_min, double robot_max)
    {
        // Clamp normalized_sg_value to 0-1 for safety
        normalized_sg_value = std::max(0.0, std::min(1.0, normalized_sg_value));
        return robot_min + normalized_sg_value * (robot_max - robot_min);
    }

    double quantize_normalized_value(double normalized_input, int num_steps) {
        if (num_steps <= 0) return normalized_input; // Avoid division by zero or invalid steps

        normalized_input = std::max(0.0, std::min(1.0, normalized_input));
        double step_size_norm = 1.0 / static_cast<double>(num_steps);

        return std::floor(normalized_input / step_size_norm) * step_size_norm;
    }

    void right_glove_data_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (msg->data.size() < 6) // Total expected elements: 5 (flexions) + 1 (thumb abduction)
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "Received SenseGlove data array has unexpected size: %zu. Expected at least 51 for combined data.", msg->data.size());
            return;
        }

        std::vector<double> senseglove_flexions_normalized_raw(5);
        for (int i = 0; i < 5; ++i) {
            senseglove_flexions_normalized_raw[i] = msg->data[i];
        }
        double senseglove_thumb_abduction_normalized_raw = msg->data[5];


        // Create JointState message
        sensor_msgs::msg::JointState joint_states;
        joint_states.header.stamp = this->get_clock()->now();
        joint_states.header.frame_id = "rohand_3"; 
        joint_states.name = robot_joint_names_;

        // Populate joint positions
        std::vector<double> robot_angles(6);

        for (int i = 0; i < 5; ++i) {
            double quantized_sg_flexion = quantize_normalized_value(senseglove_flexions_normalized_raw[i], NUM_QUANTIZATION_STEPS);

            robot_angles[i] = scale_value_to_robot_range(
                quantized_sg_flexion,
                MAX_JOINT_ANGLES[i],      
                MIN_JOINT_ANGLES[i]       
            );
        }

        double quantized_sg_thumb_abduction = quantize_normalized_value(senseglove_thumb_abduction_normalized_raw, NUM_QUANTIZATION_STEPS);
        robot_angles[5] = scale_value_to_robot_range(
            quantized_sg_thumb_abduction,
            MIN_JOINT_ANGLES[5],            
            MAX_JOINT_ANGLES[5]             
        );

        joint_states.position = robot_angles;
        joint_states.velocity = {65535.0, 65535.0, 65535.0, 65535.0, 65535.0, 65535.0}; // Fixed velocity
        joint_states.effort = {}; // Empty effort

        joint_states_publisher_->publish(joint_states);
    }

    void left_glove_data_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (msg->data.size() < 6) // Total expected elements: 5 (flexions) + 1 (thumb abduction)
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "Received SenseGlove data array has unexpected size: %zu. Expected at least 51 for combined data.", msg->data.size());
            return;
        }

        std::vector<double> senseglove_flexions_normalized_raw(5);
        for (int i = 0; i < 5; ++i) {
            senseglove_flexions_normalized_raw[i] = msg->data[i];
        }
        double senseglove_thumb_abduction_normalized_raw = msg->data[5];


        // Create JointState message
        sensor_msgs::msg::JointState joint_states;
        joint_states.header.stamp = this->get_clock()->now();
        joint_states.header.frame_id = "rohand_2"; 
        joint_states.name = robot_joint_names_;

        // Populate joint positions
        std::vector<double> robot_angles(6);

        for (int i = 0; i < 5; ++i) {
            double quantized_sg_flexion = quantize_normalized_value(senseglove_flexions_normalized_raw[i], NUM_QUANTIZATION_STEPS);

            robot_angles[i] = scale_value_to_robot_range(
                quantized_sg_flexion,
                MAX_JOINT_ANGLES[i],      
                MIN_JOINT_ANGLES[i]       
            );
        }

        double quantized_sg_thumb_abduction = quantize_normalized_value(senseglove_thumb_abduction_normalized_raw, NUM_QUANTIZATION_STEPS);
        robot_angles[5] = scale_value_to_robot_range(
            quantized_sg_thumb_abduction,
            MIN_JOINT_ANGLES[5],            
            MAX_JOINT_ANGLES[5]             
        );

        joint_states.position = robot_angles;
        joint_states.velocity = {65535.0, 65535.0, 65535.0, 65535.0, 65535.0, 65535.0}; // Fixed velocity
        joint_states.effort = {}; // Empty effort

        joint_states_publisher_->publish(joint_states);
    }

    void rohand_data_callback(const sensor_msgs::msg::JointState::SharedPtr msg)
    {
        auto effort_msg = std::make_unique<std_msgs::msg::Float64MultiArray>();

        if (!msg->effort.empty())
        {
            effort_msg->data = msg->effort;

            if (msg->header.frame_id == "rohand_2") // LEFT
            {
                left_glove_feedback_pub_->publish(std::move(effort_msg));
            }
            else if (msg->header.frame_id == "rohand_3") // RIGHT
            {
                right_glove_feedback_pub_->publish(std::move(effort_msg));
            }
        }
        else
        {
            RCLCPP_WARN(this->get_logger(), "Received JointState message with empty effort array from frame_id: %s", msg->header.frame_id.c_str());
        }
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<SenseGloveToRobotHandNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}