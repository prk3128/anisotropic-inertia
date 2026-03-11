# Basic message type for teleoperation
uint8 STATE_STOP = 0
uint8 STATE_RUNNING = 1
uint8 STATE_COLLISION = 3
uint8 STATE_ERROR = 2

std_msgs/Header header
uint8 state
std_msgs/Bool clutch1
std_msgs/Bool clutch2
std_msgs/Bool clutch3

float64[7] q
float64[7] dq
float64[7] tau

geometry_msgs/Pose pose
geometry_msgs/Pose increment
geometry_msgs/Twist twist
geometry_msgs/Wrench wrench

TDPAState tdpa

