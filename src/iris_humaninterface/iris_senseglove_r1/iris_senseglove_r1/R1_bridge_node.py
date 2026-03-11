import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import socket
import json
import statistics
import math  # floor 함수 사용을 위해 추가
from collections import deque

UDP_IP = "127.0.0.1"
RECV_PORT = 5005
SEND_PORT = 5006

class SenseGloveToRohandBridge(Node):
    def __init__(self):
        super().__init__('sg_to_rohand_bridge')
        
        # --- UDP Socket Setup ---
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((UDP_IP, RECV_PORT))
        self.sock.setblocking(False)

        # --- Robot Hand Configuration ---
        # C++ 코드와 동일한 설정
        self.MIN_JOINT_ANGLES = [-12.69, 91.00, 89.58, 89.47, 88.05, 0.00]
        self.MAX_JOINT_ANGLES = [36.76, 180.91, 178.52, 179.04, 177.33, 90.00]
        self.ROBOT_JOINT_NAMES = ["thumb", "index", "middle", "ring", "little", "thumb_rotation"]
        
        self.SG_MIN = 0.0
        self.SG_MAX = 10000.0
        self.EFFORT_TO_FORCE_GAIN = 3.0 

        # --- [Quantization 설정] ---
        # C++ 코드의 NUM_QUANTIZATION_STEPS = 10 과 동일
        # 0~1 사이를 10단계로 쪼갭니다 (0.0, 0.1, 0.2 ... 1.0)
        self.QUANTIZATION_STEPS = 10

        # --- Median Filter Setup ---
        # 튀는 노이즈(Spike) 제거용으로 유지 (LPF는 제거하고 Quantization으로 대체)
        self.WINDOW_SIZE = 30
        self.filter_buffers = {
            0: [deque(maxlen=self.WINDOW_SIZE) for _ in range(6)],
            1: [deque(maxlen=self.WINDOW_SIZE) for _ in range(6)]
        }

        # --- ROS 2 Publishers & Subscribers ---
        self.joint_pub = self.create_publisher(JointState, '/rohand/target_joint_states', 10)
        self.rohand_sub = self.create_subscription(JointState, '/rohand/current_joint_states', self.rohand_callback, 10)

        self.timer = self.create_timer(0.001, self.read_udp_data)
        self.get_logger().info(f"Bridge Started with Quantization Steps: {self.QUANTIZATION_STEPS}")

    # C++의 scale_value_to_robot_range 와 동일한 역할
    # 입력이 이미 0.0~1.0 사이의 정규화된 값이라고 가정
    def scale_from_normalized(self, normalized_val, robot_min, robot_max):
        # Clamp 0.0 ~ 1.0
        val = max(0.0, min(1.0, normalized_val))
        return robot_min + val * (robot_max - robot_min)

    # C++의 quantize_normalized_value 와 동일한 로직
    def quantize_value(self, normalized_input):
        if self.QUANTIZATION_STEPS <= 0:
            return normalized_input
            
        # Clamp 0.0 ~ 1.0
        val = max(0.0, min(1.0, normalized_input))
        
        step_size = 1.0 / self.QUANTIZATION_STEPS
        
        # floor를 사용하여 계단식 값 생성
        return math.floor(val / step_size) * step_size

    def read_udp_data(self):
        try:
            while True:
                data, _ = self.sock.recvfrom(4096)
                sensor_dict = json.loads(data.decode('utf-8'))
                
                hand_idx = sensor_dict.get("hand_idx", 0)
                flexion = sensor_dict.get("flexion", [])
                abduction = sensor_dict.get("abduction", [])

                if len(flexion) < 5 or len(abduction) < 1:
                    continue

                raw_values = flexion[:5] + [abduction[0]]
                
                # --- 1. Median Filter (노이즈 제거) ---
                filtered_values = []
                for i, val in enumerate(raw_values):
                    self.filter_buffers[hand_idx][i].append(val)
                    median_val = statistics.median(self.filter_buffers[hand_idx][i])
                    filtered_values.append(median_val)

                # --- ROS 메시지 준비 ---
                msg = JointState()
                msg.header.stamp = self.get_clock().now().to_msg()
                
                if hand_idx == 0:
                    msg.header.frame_id = "rohand_2" 
                elif hand_idx == 1:
                    msg.header.frame_id = "rohand_3" 
                else:
                    continue

                msg.name = self.ROBOT_JOINT_NAMES
                robot_angles = []

                # --- 2. Normalization -> Quantization -> Mapping ---
                
                # (1) Flexion Joints (Index 0~4)
                for i in range(5):
                    # A. Normalize (0 ~ 10000 -> 0.0 ~ 1.0)
                    norm_val = (filtered_values[i] - self.SG_MIN) / (self.SG_MAX - self.SG_MIN)
                    
                    # B. Quantize (C++ 로직 적용)
                    quantized_val = self.quantize_value(norm_val)
                    
                    # C. Map to Robot Range (Flexion은 MAX -> MIN 순서 주의)
                    angle = self.scale_from_normalized(
                        quantized_val, 
                        self.MAX_JOINT_ANGLES[i], # min param 자리에 MAX
                        self.MIN_JOINT_ANGLES[i]  # max param 자리에 MIN
                    )
                    robot_angles.append(angle)

                # (2) Thumb Abduction (Index 5)
                # A. Normalize
                norm_abd = (filtered_values[5] - self.SG_MIN) / (self.SG_MAX - self.SG_MIN)
                
                # B. Quantize
                quantized_abd = self.quantize_value(norm_abd)
                
                # C. Map (Abduction은 MIN -> MAX 순서)
                angle_abd = self.scale_from_normalized(
                    quantized_abd,
                    self.MIN_JOINT_ANGLES[5],
                    self.MAX_JOINT_ANGLES[5]
                )
                robot_angles.append(angle_abd)

                msg.position = robot_angles
                msg.velocity = [65535.0] * 6  

                self.joint_pub.publish(msg)

        except BlockingIOError:
            pass 
        except Exception:
            pass 

    def rohand_callback(self, msg):
        if not msg.effort:
            return

        hand_idx = -1
        if msg.header.frame_id == "rohand_2":
            hand_idx = 0
        elif msg.header.frame_id == "rohand_3":
            hand_idx = 1
        else:
            return

        sg_forces = []
        force_count = min(len(msg.effort), 4)
        
        for i in range(force_count):
            force_val = abs(msg.effort[i]) * self.EFFORT_TO_FORCE_GAIN
            clamped_force = max(0, min(int(force_val), 4000))
            sg_forces.append(clamped_force)

        while len(sg_forces) < 4:
            sg_forces.append(0)

        payload = json.dumps({"hand_idx": hand_idx, "forces": sg_forces}).encode('utf-8')
        try:
            self.sock.sendto(payload, (UDP_IP, SEND_PORT))
        except Exception:
            pass

def main(args=None):
    rclpy.init(args=args)
    node = SenseGloveToRohandBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Bridge...")
    finally:
        node.sock.close()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()