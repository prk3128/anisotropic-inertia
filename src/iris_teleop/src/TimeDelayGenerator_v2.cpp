/*********************************************************************
 Interactive Robotic Systems Lab
 Korea Advanced Institute of Science and Technology
 Prof. JeeHwan Ryu
 *********************************************************************
 \remarks		...
 \file		TimeDelayGenerator.cpp
 \author	Joong-Ku Lee
 \date		Aug 7, 2025
 *********************************************************************/

#include "rclcpp/rclcpp.hpp"
#include "iris_teleop/msg/teleop_state.hpp"
#include <queue>
#include <memory>

using namespace std;

struct DelayedMessage {
    iris_teleop::msg::TeleopState message;
    rclcpp::Time delivery_time;
    
    DelayedMessage(const iris_teleop::msg::TeleopState& msg, rclcpp::Time del_time) 
        : message(msg), delivery_time(del_time) {}
};

// Custom comparator for priority queue (earliest delivery first)
struct MessageComparator {
    bool operator()(const DelayedMessage& a, const DelayedMessage& b) {
        return a.delivery_time > b.delivery_time;
    }
};

class TimeDelayGenerator : public rclcpp::Node
{
private:
    // Publishers for delayed outputs
    rclcpp::Publisher<iris_teleop::msg::TeleopState>::SharedPtr pub_local_delayed_;
    rclcpp::Publisher<iris_teleop::msg::TeleopState>::SharedPtr pub_remote_delayed_;
    
    // Subscribers for inputs
    rclcpp::Subscription<iris_teleop::msg::TeleopState>::SharedPtr sub_local_;
    rclcpp::Subscription<iris_teleop::msg::TeleopState>::SharedPtr sub_remote_;
    
    // Timer for processing delayed messages
    rclcpp::TimerBase::SharedPtr delivery_timer_;
    
    // Priority queues for delayed messages (ordered by delivery time)
    priority_queue<DelayedMessage, vector<DelayedMessage>, MessageComparator> local_delay_queue_;
    priority_queue<DelayedMessage, vector<DelayedMessage>, MessageComparator> remote_delay_queue_;
    
    // Configuration
    double time_delay_;  // Delay in seconds
    double timer_frequency_;  // How often to check for deliverable messages (Hz)
    
    // Topic names
    string topic_localtoremote_;
    string topic_remotetolocal_;
    string topic_localtoremote_delayed_;
    string topic_remotetolocal_delayed_;

public:
    TimeDelayGenerator() : Node("time_delay_generator")
    {
        // Parameters
        this->declare_parameter("time_delay", 0.1);
        this->declare_parameter("timer_frequency", 10000.0);  // 1kHz for precise timing
        this->declare_parameter("topic_localtoremote", "/Teleop_LocalToRemote");
        this->declare_parameter("topic_remotetolocal", "/Teleop_RemoteToLocal");
        this->declare_parameter("topic_localtoremote_delayed", "/Teleop_LocalToRemote_Delayed");
        this->declare_parameter("topic_remotetolocal_delayed", "/Teleop_RemoteToLocal_Delayed");
        
        time_delay_ = this->get_parameter("time_delay").as_double();
        timer_frequency_ = this->get_parameter("timer_frequency").as_double();
        topic_localtoremote_ = this->get_parameter("topic_localtoremote").as_string();
        topic_remotetolocal_ = this->get_parameter("topic_remotetolocal").as_string();
        topic_localtoremote_delayed_ = this->get_parameter("topic_localtoremote_delayed").as_string();
        topic_remotetolocal_delayed_ = this->get_parameter("topic_remotetolocal_delayed").as_string();
        
        // Validation
        if (time_delay_ < 0.0) {
            RCLCPP_WARN(this->get_logger(), "Negative time delay not allowed, setting to 0.0");
            time_delay_ = 0.0;
        }
        
        RCLCPP_INFO(this->get_logger(), "Initializing Time Delay Generator:");
        RCLCPP_INFO(this->get_logger(), "  Time delay: %.3f seconds", time_delay_);
        RCLCPP_INFO(this->get_logger(), "  Timer frequency: %.1f Hz", timer_frequency_);
                
        pub_local_delayed_ = this->create_publisher<iris_teleop::msg::TeleopState>(
            topic_localtoremote_delayed_, rclcpp::SensorDataQoS());
        pub_remote_delayed_ = this->create_publisher<iris_teleop::msg::TeleopState>(
            topic_remotetolocal_delayed_, rclcpp::SensorDataQoS());
        
        // Create subscribers
        sub_local_ = this->create_subscription<iris_teleop::msg::TeleopState>(
            topic_localtoremote_, rclcpp::SensorDataQoS(),
            bind(&TimeDelayGenerator::callback_local, this, placeholders::_1));
        sub_remote_ = this->create_subscription<iris_teleop::msg::TeleopState>(
            topic_remotetolocal_, rclcpp::SensorDataQoS(),
            bind(&TimeDelayGenerator::callback_remote, this, placeholders::_1));
        
        // Create high-frequency timer for message delivery
        auto timer_period = chrono::duration<double>(1.0 / timer_frequency_);
        delivery_timer_ = this->create_wall_timer(
            timer_period, bind(&TimeDelayGenerator::process_delayed_messages, this));
        
        RCLCPP_INFO(this->get_logger(), "Time Delay Generator initialized successfully");
    }

private:
    void callback_local(const iris_teleop::msg::TeleopState::SharedPtr msg)
    {
        // If no delay, forward immediately
        if (time_delay_ <= 0.0) {
            pub_local_delayed_->publish(*msg);
            return;
        }
        
        // Calculate precise delivery time
        rclcpp::Time now = this->get_clock()->now();
        rclcpp::Time delivery_time = now + rclcpp::Duration::from_seconds(time_delay_);
        
        // Schedule message for future delivery
        local_delay_queue_.emplace(*msg, delivery_time);
        
        RCLCPP_DEBUG(this->get_logger(), 
            "Scheduled local message for delivery in %.3f seconds (queue size: %zu)", 
            time_delay_, local_delay_queue_.size());
    }
    
    void callback_remote(const iris_teleop::msg::TeleopState::SharedPtr msg)
    {
        // If no delay, forward immediately
        if (time_delay_ <= 0.0) {
            pub_remote_delayed_->publish(*msg);
            return;
        }
        
        // Calculate precise delivery time
        rclcpp::Time now = this->get_clock()->now();
        rclcpp::Time delivery_time = now + rclcpp::Duration::from_seconds(time_delay_);
        
        // Schedule message for future delivery
        remote_delay_queue_.emplace(*msg, delivery_time);
        
        RCLCPP_DEBUG(this->get_logger(), 
            "Scheduled remote message for delivery in %.3f seconds (queue size: %zu)", 
            time_delay_, remote_delay_queue_.size());
    }
    
    void process_delayed_messages()
    {
        rclcpp::Time now = this->get_clock()->now();
        
        // Process local-to-remote delayed messages
        while (!local_delay_queue_.empty() && 
               local_delay_queue_.top().delivery_time <= now) {
            
            const DelayedMessage& delayed_msg = local_delay_queue_.top();
            
            // Calculate actual delay for monitoring
            double actual_delay = (now - rclcpp::Time(delayed_msg.message.header.stamp)).seconds();
            
            // Publish the delayed message
            pub_local_delayed_->publish(delayed_msg.message);
            
            RCLCPP_DEBUG(this->get_logger(), 
                "Delivered local message with %.3f second delay", actual_delay);
            
            local_delay_queue_.pop();
        }
        
        // Process remote-to-local delayed messages
        while (!remote_delay_queue_.empty() && 
               remote_delay_queue_.top().delivery_time <= now) {
            
            const DelayedMessage& delayed_msg = remote_delay_queue_.top();
            
            // Calculate actual delay for monitoring
            double actual_delay = (now - rclcpp::Time(delayed_msg.message.header.stamp)).seconds();
            
            // Publish the delayed message
            pub_remote_delayed_->publish(delayed_msg.message);
            
            RCLCPP_DEBUG(this->get_logger(), 
                "Delivered remote message with %.3f second delay", actual_delay);
            
            remote_delay_queue_.pop();
        }
        
        // Memory protection: warn if queues get too large
        size_t total_queue_size = local_delay_queue_.size() + remote_delay_queue_.size();
        if (total_queue_size > 1000) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "Large queue size detected: %zu messages. Consider checking message rates.", 
                total_queue_size);
        }
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    
    auto node = make_shared<TimeDelayGenerator>();
    
    RCLCPP_INFO(node->get_logger(), "Starting Time Delay Generator...");
    
    try {
        rclcpp::spin(node);
    } catch (const exception& e) {
        RCLCPP_ERROR(node->get_logger(), "Error during execution: %s", e.what());
    }
    
    RCLCPP_INFO(node->get_logger(), "Shutting down Time Delay Generator");
    rclcpp::shutdown();
    return 0;
}





