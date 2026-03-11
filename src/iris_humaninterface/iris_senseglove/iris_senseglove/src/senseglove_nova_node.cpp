#include <iostream>
#include <thread>

#include <SGConnect.hpp>
#include <Debugger.hpp>
#include <SenseCom.hpp>
#include <Library.hpp>
#include <HandLayer.hpp>
#include <HandPose.hpp>
#include <Quat.hpp>
#include <Vect3D.hpp>
#include <HapticGlove.hpp>
#include <Tracking.hpp>
#include <StringUtils.hpp>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64.hpp"
#include "std_msgs/msg/float64_multi_array.hpp" // NEW: Include for Float64MultiArray

using namespace SGCore;
using namespace SGCore::Kinematics;

const std::vector<double> MIN_FLEXIONS = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
const std::vector<double> MAX_FLEXIONS = {0.733, 0.928, 0.928, 0.928, 0.928, 1.1};

const double ROHAND_FEEDBACK_LOWER_THRESHOLD(200.0), ROHAND_FEEDBACK_UPPER_THRESHOLD(1000.0);

class SenseGloveNode : public rclcpp::Node
{
public:
    SenseGloveNode() : Node("senseglove_nova_node") 
    {
        right_hand_data_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/SG_right/finger_flexions", 10);
        left_hand_data_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("/SG_left/finger_flexions", 10);

        right_hand_average_pub_ = this->create_publisher<std_msgs::msg::Float64>("/SG_right/averageflexion", 10);
        left_hand_average_pub_ = this->create_publisher<std_msgs::msg::Float64>("/SG_left/averageflexion", 10);

        left_glove_feedback_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>("/SG_left/finger_feedback", 10, std::bind(&SenseGloveNode::left_glove_feedback_callback, this, std::placeholders::_1));
        right_glove_feedback_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>("/SG_right/finger_feedback", 10, std::bind(&SenseGloveNode::right_glove_feedback_callback, this, std::placeholders::_1));

        if (!check_senseglove_connection()) {
            RCLCPP_ERROR(this->get_logger(), "Failed to initialize SenseGlove.");
            rclcpp::shutdown();
        }
        
        if (got_left_)
        {
            start_calibration(false);
        }
        if (got_right_)
        {
            start_calibration(true);
        }

        left_timer_ = this->create_wall_timer(std::chrono::milliseconds(33), std::bind(&SenseGloveNode::left_timer_callback, this));
        right_timer_ = this->create_wall_timer(std::chrono::milliseconds(33), std::bind(&SenseGloveNode::right_timer_callback, this));
        haptics_timer_ = this->create_wall_timer(std::chrono::milliseconds(1000), std::bind(&SenseGloveNode::haptics_timer_callback, this));
        RCLCPP_INFO(this->get_logger(), "SenseGlove ROS2 Node initialized");
    }

private:
    void start_calibration(bool rightHand)
    {
        std::string hand = rightHand ? "right hand" : "left hand";
        SGCore::EHapticGloveCalibrationState calState = HandLayer::GetCalibrationState(rightHand);
        SGCore::HandPose handPose;

        if (calState == EHapticGloveCalibrationState::Unknown) {
            RCLCPP_WARN(this->get_logger(), "The Calibration State of the %s is not known. Cannot retrieve a proper HandPose yet.", hand.c_str());
        }

        if (calState == EHapticGloveCalibrationState::MoveFingers)
        {
            int32_t timeout = 20;             // every 20ms, since the Nova doesn't update more than 60Hz anyway.
            int32_t sanityTimeout = 20 * 1000; // 10 s timeout.
            int32_t sanityTimer = 0;

            int32_t moveTimer = 0;
            int32_t moveTimeout = 1 * 1000;    // 1 s after you start moving (once AllSensorsMoved is detected)

            RCLCPP_INFO(this->get_logger(), "Calibration on the %s is yet to be completed. If it's a Nova Glove, calibration will automatically happen as you call a GetHandPose() / GetSensorData() function.", hand.c_str());
            RCLCPP_INFO(this->get_logger(), "Let's try it now: Move each of the sensors on your %s within the next %.1f seconds. Pay special attention to your thumb sensor(s)", hand.c_str(), sanityTimeout / 1000.0f);

            do {
                if (!rclcpp::ok()) return; // Allow ROS to shut down if requested

                std::this_thread::sleep_for(std::chrono::milliseconds(timeout));
                HandLayer::GetHandPose(rightHand, handPose); // Continuously try to get pose for calibration
                sanityTimer += timeout;
                calState = HandLayer::GetCalibrationState(rightHand);
                if (calState == EHapticGloveCalibrationState::AllSensorsMoved) {
                    moveTimer += timeout;
                }
            } while (sanityTimer < sanityTimeout && moveTimer < moveTimeout && rclcpp::ok());

            if (calState == EHapticGloveCalibrationState::MoveFingers) {
                RCLCPP_WARN(this->get_logger(), "You haven't moved all sensors yet for the %s, so some of the angles might be a bit off. Continuing anyway...", hand.c_str());
            } else {
                RCLCPP_INFO(this->get_logger(), "You've moved enough of your fingers on the %s! Pose should be more accurate now.", hand.c_str());
            }
        } else {
            RCLCPP_INFO(this->get_logger(), "The %s is already calibrated, or no calibration is needed for this device type.", hand.c_str());
        }
    }

    double remap_to_01(double value, double input_min, double input_max) {
        if (input_max == input_min) { // Avoid division by zero
            return 0.0;
        }
        // Clamp the input value to its specified range
        double clamped_value = std::max(input_min, std::min(input_max, value));
        // Normalize to 0-1
        return (clamped_value - input_min) / (input_max - input_min);
    }

    void publish_glove_data(bool rightHand)
    {
        SGCore::HandPose handPose;
        std::string hand_str = rightHand ? "right hand" : "left hand";

        if (HandLayer::GetHandPose(rightHand, handPose)) {
            auto combined_data_msg = std::make_unique<std_msgs::msg::Float64MultiArray>();
            combined_data_msg->data.reserve(6); 

            // 1. Add Normalized Finger Flexions (5 values) - Re-normalized from custom min/max
            std::vector<float> raw_flexions = handPose.GetNormalizedFlexion();
            for (size_t i = 0; i < raw_flexions.size(); ++i) {
                if (i < 5) { // Fingers 0-4
                    double normalized_flexion = remap_to_01(
                        static_cast<double>(raw_flexions[i]),
                        MIN_FLEXIONS[i],
                        MAX_FLEXIONS[i]
                    );
                    combined_data_msg->data.push_back(normalized_flexion);
                } else {
                    combined_data_msg->data.push_back(static_cast<double>(raw_flexions[i])); // Fallback for safety if raw_flexions > 5
                }
            }

            // NEW: Calculate and publish average flexion of 5 fingers
            if (!combined_data_msg->data.empty()) {
                double sum_flexions = std::accumulate(combined_data_msg->data.begin(), combined_data_msg->data.end(), 0.0);
                double average_flexion = sum_flexions / combined_data_msg->data.size();

                auto average_msg = std::make_unique<std_msgs::msg::Float64>();
                average_msg->data = average_flexion;

                if (rightHand) {
                    right_hand_average_pub_->publish(std::move(average_msg));
                } else {
                    left_hand_average_pub_->publish(std::move(average_msg));
                }
            }

            // 2. Add Thumb Abduction (1 value) - Re-normalized from custom min/max
            std::vector<std::vector<Kinematics::Vect3D>> handangles = handPose.GetHandAngles();
            double raw_thumb_abduction = 0.0;
            if (!handangles.empty() && handangles.size() > 0 && !handangles[0].empty() && handangles[0].size() > 0) {
                raw_thumb_abduction = abs(handangles[0][0].GetZ()); // Assuming thumb is finger 0, first joint, Z component for abduction
            } else {
                 RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                    "Thumb joint data missing for %s. Publishing 0.0 for abduction.", hand_str.c_str());
            }
            double normalized_thumb_abduction = remap_to_01(
                raw_thumb_abduction,
                MIN_FLEXIONS[5],
                MAX_FLEXIONS[5]
            );
            combined_data_msg->data.push_back(normalized_thumb_abduction);

            if (rightHand) {
                right_hand_data_pub_->publish(std::move(combined_data_msg));
            } else {
                left_hand_data_pub_->publish(std::move(combined_data_msg));
            }
            

        } else {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "Could not grab a %s pose. Sensor data might be corrupted, or glove is disconnected.", hand_str.c_str());
        }
    }

    void left_timer_callback() 
    {
        if (got_left_) {
            publish_glove_data(false);
        }
    }

    void right_timer_callback()
    {
        if (got_right_)
        {
            publish_glove_data(true);
        }
    }

    bool check_senseglove_connection()
    {
        if (!SGCore::SenseCom::ScanningActive()) {
            if (!SGCore::SenseCom::StartupSenseCom()) {
                RCLCPP_ERROR(this->get_logger(), "Failed to start SenseCom.");
                return false;
            }
            RCLCPP_INFO(this->get_logger(), "Successfully started SenseCom.");
        }

        int32_t gloveAmount = HandLayer::GlovesConnected();//GlovesConnected gives you the amount of gloves connected to your system.

        std::cout << ("There are " + std::to_string( gloveAmount ) + " Haptic Gloves connected to your system.") << std::endl;
        if (HandLayer::DeviceConnected(true)) {
            std::cout << ("The right hand is a " + SGDevice::ToString( HandLayer::GetDeviceType(true) )) << std::endl;
            got_right_ = true;
        } else {
            std::cout << ("There is no right hand connected.") << std::endl;
        }

        if (HandLayer::DeviceConnected(false)) {
            std::cout << ("The left hand is a " + SGDevice::ToString( HandLayer::GetDeviceType(false) )) << std::endl;
            got_left_ = true;
        } else {
            std::cout << ("There is no left hand connected.") << std::endl;
        }

        return got_left_ || got_right_;
    }

    void left_glove_feedback_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (msg->data.empty())
        {
            return;
        }

        std::vector<float> feedback_levels_float;
        feedback_levels_float.reserve(5);

        std::transform(msg->data.begin(), msg->data.begin()+5,
                       std::back_inserter(feedback_levels_float),
                       [](double d) {
                           float scaled_value;

                           if (d < ROHAND_FEEDBACK_LOWER_THRESHOLD) {
                               scaled_value = 0.0f;
                           } else if (d >= ROHAND_FEEDBACK_LOWER_THRESHOLD && d <= ROHAND_FEEDBACK_UPPER_THRESHOLD) {
                               scaled_value = static_cast<float>((d - ROHAND_FEEDBACK_LOWER_THRESHOLD) / (ROHAND_FEEDBACK_UPPER_THRESHOLD - ROHAND_FEEDBACK_LOWER_THRESHOLD));

                               if (scaled_value < 0.0f) scaled_value = 0.0f;
                               if (scaled_value > 1.0f) scaled_value = 1.0f;
                           } else { 
                               scaled_value = 1.0f;
                           }
                           return scaled_value;
                       });

        feedback_levels_left_ = feedback_levels_float;
        bool success = HandLayer::QueueCommand_ForceFeedbackLevels(false, feedback_levels_float, true);
    }

    void right_glove_feedback_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (msg->data.empty())
        {
            return;
        }

        std::vector<float> feedback_levels_float;
        feedback_levels_float.reserve(5);

        std::transform(msg->data.begin(), msg->data.begin()+5,
                       std::back_inserter(feedback_levels_float),
                       [](double d) {
                           float scaled_value;

                           if (d < ROHAND_FEEDBACK_LOWER_THRESHOLD) {
                               scaled_value = 0.0f;
                           } else if (d >= ROHAND_FEEDBACK_LOWER_THRESHOLD && d <= ROHAND_FEEDBACK_UPPER_THRESHOLD) {
                               scaled_value = static_cast<float>((d - ROHAND_FEEDBACK_LOWER_THRESHOLD) / (ROHAND_FEEDBACK_UPPER_THRESHOLD - ROHAND_FEEDBACK_LOWER_THRESHOLD));

                               if (scaled_value < 0.0f) scaled_value = 0.0f;
                               if (scaled_value > 1.0f) scaled_value = 1.0f;
                           } else { 
                               scaled_value = 1.0f;
                           }
                           return scaled_value;
                       });

        feedback_levels_right_ = feedback_levels_float;
        bool success = HandLayer::QueueCommand_ForceFeedbackLevels(true, feedback_levels_float, true);
    }

    void haptics_timer_callback()
    {

        // std::vector<float> f1 = {0.1, 0.1, 0.1, 0.1, 0.1};

        // bool success_left = HandLayer::QueueCommand_ForceFeedbackLevels(false, f1, true);
        // bool success_right = HandLayer::QueueCommand_ForceFeedbackLevels(true, f1, true);

        // bool success_left = HandLayer::QueueCommand_ForceFeedbackLevels(false, feedback_levels_left_, false);
        // bool success_right = HandLayer::QueueCommand_ForceFeedbackLevels(true, feedback_levels_right_, false);

        // bool success_haptics_left = HandLayer::SendHaptics(false);
        // bool success_haptics_right = HandLayer::SendHaptics(true);
    }

    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr left_hand_data_pub_, right_hand_data_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr left_hand_average_pub_, right_hand_average_pub_;
    rclcpp::TimerBase::SharedPtr left_timer_, right_timer_, haptics_timer_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr left_glove_feedback_sub_, right_glove_feedback_sub_;
    bool got_left_ = false, got_right_ = false;
    std::vector<float> feedback_levels_left_, feedback_levels_right_;
};


int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<SenseGloveNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}