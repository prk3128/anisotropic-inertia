#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
import sys
import numpy as np
from collections import deque
import threading

# Qt imports
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                            QWidget, QLabel, QPushButton, QGridLayout)
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QFont
import pyqtgraph as pg

# ROS2 message imports
from iris_teleop.msg import TeleopState


class TDPAAxisComparisonData:
    """Class to store and manage TDPA axis comparison visualization data"""
    def __init__(self, max_points=10000):
        self.max_points = max_points
        self.reset()
    
    def reset(self):
        """Reset all data arrays"""
        self.local_time_stamps = deque(maxlen=self.max_points)
        self.remote_time_stamps = deque(maxlen=self.max_points)
        
        # Local Desired Data: e_s_in_z, e_m_out_z, f_original, f_modified
        self.local_e_s_in_z = deque(maxlen=self.max_points)
        self.local_e_m_out_z = deque(maxlen=self.max_points)
        self.local_f_original_x = deque(maxlen=self.max_points)
        self.local_f_original_y = deque(maxlen=self.max_points)
        self.local_f_original_z = deque(maxlen=self.max_points)
        self.local_f_modified_x = deque(maxlen=self.max_points)
        self.local_f_modified_y = deque(maxlen=self.max_points)
        self.local_f_modified_z = deque(maxlen=self.max_points)
        
        # Remote Desired Data: e_m_in_z, e_s_out_z, v_original, v_modified
        self.remote_e_m_in_z = deque(maxlen=self.max_points)
        self.remote_e_s_out_z = deque(maxlen=self.max_points)
        self.remote_v_original_x = deque(maxlen=self.max_points)
        self.remote_v_original_y = deque(maxlen=self.max_points)
        self.remote_v_original_z = deque(maxlen=self.max_points)
        self.remote_v_modified_x = deque(maxlen=self.max_points)
        self.remote_v_modified_y = deque(maxlen=self.max_points)
        self.remote_v_modified_z = deque(maxlen=self.max_points)
    
    def add_local_data_point(self, msg, start_time_sec):
        """Add new data point from Local Desired TeleopState message: e_s_in_z, e_m_out_z, f_original, f_modified"""
        try:
            tdpa = msg.tdpa
            
            # Use ROS timestamp from header and make it relative to node start time
            ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
            relative_time = ros_timestamp_sec - start_time_sec
            
            # Get Z components from Vector3 for energy
            e_s_in_z = float(tdpa.e_s_in.energy_translation.z)
            e_m_out_z = -float(tdpa.e_m_out.energy_translation.z)
            
            # Get force components (x, y, z) from f_original and f_modified
            f_original_x = float(tdpa.f_original.force.x)
            f_original_y = float(tdpa.f_original.force.y)
            f_original_z = float(tdpa.f_original.force.z)
            
            f_modified_x = float(tdpa.f_modified.force.x)
            f_modified_y = float(tdpa.f_modified.force.y)
            f_modified_z = float(tdpa.f_modified.force.z)
            
            # Add all data atomically to maintain synchronization
            self.local_time_stamps.append(float(relative_time))
            self.local_e_s_in_z.append(e_s_in_z)
            self.local_e_m_out_z.append(e_m_out_z)
            self.local_f_original_x.append(f_original_x)
            self.local_f_original_y.append(f_original_y)
            self.local_f_original_z.append(f_original_z)
            self.local_f_modified_x.append(f_modified_x)
            self.local_f_modified_y.append(f_modified_y)
            self.local_f_modified_z.append(f_modified_z)
            
        except Exception as e:
            print(f"Error adding local data point: {e}")
    
    def add_remote_data_point(self, msg, start_time_sec):
        """Add new data point from Remote Desired TeleopState message: e_m_in_z, e_s_out_z, v_original, v_modified"""
        try:
            tdpa = msg.tdpa
            
            # Use ROS timestamp from header and make it relative to node start time
            ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
            relative_time = ros_timestamp_sec - start_time_sec
            
            # Get Z components from Vector3 for energy
            e_m_in_z = float(tdpa.e_m_in.energy_translation.z)
            e_s_out_z = -float(tdpa.e_s_out.energy_translation.z)
            
            # Get velocity components (x, y, z) from v_original and v_modified
            v_original_x = float(tdpa.v_original.linear.x)
            v_original_y = float(tdpa.v_original.linear.y)
            v_original_z = float(tdpa.v_original.linear.z)
            
            v_modified_x = float(tdpa.v_modified.linear.x)
            v_modified_y = float(tdpa.v_modified.linear.y)
            v_modified_z = float(tdpa.v_modified.linear.z)
            
            # Add all data atomically to maintain synchronization
            self.remote_time_stamps.append(float(relative_time))
            self.remote_e_m_in_z.append(e_m_in_z)
            self.remote_e_s_out_z.append(e_s_out_z)
            self.remote_v_original_x.append(v_original_x)
            self.remote_v_original_y.append(v_original_y)
            self.remote_v_original_z.append(v_original_z)
            self.remote_v_modified_x.append(v_modified_x)
            self.remote_v_modified_y.append(v_modified_y)
            self.remote_v_modified_z.append(v_modified_z)
            
        except Exception as e:
            print(f"Error adding remote data point: {e}")


class TDPAAxisComparisonNode(Node):
    """ROS2 Node for subscribing to Teleop_LocalDesired and Teleop_RemoteDesired messages"""
    def __init__(self, tdpa_data):
        super().__init__('tdpa_axis_comparison_node')
        
        self.tdpa_data = tdpa_data
        self.start_time = self.get_clock().now()
        self.start_time_sec = self.start_time.nanoseconds * 1e-9
        
        # QoS profile for reliable communication
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Create subscriptions for both topics
        self.subscription_local_desired = self.create_subscription(
            TeleopState,
            "/rightarm/Teleop_LocalDesired",
            self.teleop_callback_local_desired,
            qos
        )
        
        self.subscription_remote_desired = self.create_subscription(
            TeleopState,
            "/rightarm/Teleop_RemoteDesired", 
            self.teleop_callback_remote_desired,
            qos
        )
        
        self.get_logger().info('TDPA Axis Comparison Visualizer Node started')
        self.get_logger().info('Subscribing to:')
        self.get_logger().info('  - Teleop_LocalDesired (e_s_in_z vs e_m_out_z, f_original vs f_modified)')
        self.get_logger().info('  - Teleop_RemoteDesired (e_m_in_z vs e_s_out_z, v_original vs v_modified)')
    
    def teleop_callback_local_desired(self, msg):
        """Callback function for Local Desired TeleopState messages"""
        self.tdpa_data.add_local_data_point(msg, self.start_time_sec)
    
    def teleop_callback_remote_desired(self, msg):
        """Callback function for Remote Desired TeleopState messages"""
        self.tdpa_data.add_remote_data_point(msg, self.start_time_sec)


class TDPAAxisComparisonWidget(QMainWindow):
    """Main Qt widget for TDPA axis comparison visualization"""
    
    def __init__(self, tdpa_data, ros_node):
        super().__init__()
        
        self.tdpa_data = tdpa_data
        self.ros_node = ros_node
        
        self.setWindowTitle("TDPA Enhanced Visualizer - Energy Z-axis, Force & Velocity")
        self.setGeometry(100, 100, 1600, 1200)
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Info label
        info_label = QLabel("TDPA Enhanced Visualization: Energy Z-axis + Force/Velocity")
        info_label.setFont(QFont("Arial", 14, QFont.Bold))
        
        # Reset button
        reset_button = QPushButton("Reset Data")
        reset_button.clicked.connect(self.reset_data)
        reset_button.setStyleSheet("QPushButton { background-color: #ff6b6b; color: white; font-weight: bold; padding: 10px; }")
        
        control_layout.addWidget(info_label)
        control_layout.addStretch()
        control_layout.addWidget(reset_button)
        
        layout.addLayout(control_layout)
        
        # Create plots in 3x2 grid layout
        plots_layout = QGridLayout()
        
        # Local plots (Row 0-1): Energy Z-axis and Force comparisons
        self.local_energy_z_plot = self.create_comparison_plot("Local Z-Axis: E_s_in vs E_m_out", "Energy (J)")
        self.local_force_x_plot = self.create_comparison_plot("Local Force X: F_original vs F_modified", "Force (N)")
        self.local_force_y_plot = self.create_comparison_plot("Local Force Y: F_original vs F_modified", "Force (N)")
        self.local_force_z_plot = self.create_comparison_plot("Local Force Z: F_original vs F_modified", "Force (N)")
        
        # Remote plots (Row 2): Energy Z-axis and Velocity comparisons  
        self.remote_energy_z_plot = self.create_comparison_plot("Remote Z-Axis: E_m_in vs E_s_out", "Energy (J)")
        self.remote_velocity_x_plot = self.create_comparison_plot("Remote Velocity X: V_original vs V_modified", "Velocity (m/s)")
        self.remote_velocity_y_plot = self.create_comparison_plot("Remote Velocity Y: V_original vs V_modified", "Velocity (m/s)")
        self.remote_velocity_z_plot = self.create_comparison_plot("Remote Velocity Z: V_original vs V_modified", "Velocity (m/s)")
        
        # Layout plots in 3x2 grid
        # Row 0: Local energy Z and force X
        plots_layout.addWidget(self.local_energy_z_plot, 0, 0)
        plots_layout.addWidget(self.local_force_x_plot, 0, 1)
        
        # Row 1: Local force Y and Z
        plots_layout.addWidget(self.local_force_y_plot, 1, 0)
        plots_layout.addWidget(self.local_force_z_plot, 1, 1)
        
        # Row 2: Remote energy Z and velocity X
        plots_layout.addWidget(self.remote_energy_z_plot, 2, 0)
        plots_layout.addWidget(self.remote_velocity_x_plot, 2, 1)
        
        # Row 3: Remote velocity Y and Z
        plots_layout.addWidget(self.remote_velocity_y_plot, 3, 0)
        plots_layout.addWidget(self.remote_velocity_z_plot, 3, 1)
        
        layout.addLayout(plots_layout)
        
        # Timer for updating plots
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plots)
        self.timer.start(50)  # Update every 50ms
    
    def create_comparison_plot(self, title, y_label):
        """Create a comparison plot widget with legend"""
        plot_widget = pg.PlotWidget(title=title)
        plot_widget.setLabel('left', y_label)
        plot_widget.setLabel('bottom', 'Time (s)')
        plot_widget.setBackground('w')
        plot_widget.showGrid(x=True, y=True)
        plot_widget.addLegend()
        plot_widget.getPlotItem().getViewBox().setMouseEnabled(x=True, y=True)
        return plot_widget
    
    def safe_plot_data(self, plot_widget, times_data, energy_data, color, name):
        """Safely plot data after converting to numpy array and checking for valid values"""
        try:
            if len(times_data) == 0 or len(energy_data) == 0:
                return
                
            # Convert to numpy arrays
            times_array = np.array(times_data, dtype=float)
            energy_array = np.array(energy_data, dtype=float)
            
            # Ensure both arrays have the same length
            min_length = min(len(times_array), len(energy_array))
            if min_length <= 1:
                return
                
            # Truncate to same length
            times_array = times_array[:min_length]
            energy_array = energy_array[:min_length]
            
            # Remove invalid values
            valid_mask = np.isfinite(times_array) & np.isfinite(energy_array)
            if not np.any(valid_mask):
                return
                
            valid_times = times_array[valid_mask]
            valid_energy = energy_array[valid_mask]
            
            if len(valid_times) > 1:
                pen = pg.mkPen(color=color, width=2)
                plot_widget.plot(valid_times, valid_energy, pen=pen, name=name)
                    
        except Exception as e:
            print(f"Error plotting data: {e}")
    
    def update_plots(self):
        """Update all plots with latest data"""
        try:
            # Update local plots
            if len(self.tdpa_data.local_time_stamps) > 1:
                local_times = list(self.tdpa_data.local_time_stamps)
                
                # Get local energy Z-axis data
                local_e_s_in_z = list(self.tdpa_data.local_e_s_in_z)
                local_e_m_out_z = list(self.tdpa_data.local_e_m_out_z)
                
                # Get local force data
                local_f_original_x = list(self.tdpa_data.local_f_original_x)
                local_f_original_y = list(self.tdpa_data.local_f_original_y)
                local_f_original_z = list(self.tdpa_data.local_f_original_z)
                local_f_modified_x = list(self.tdpa_data.local_f_modified_x)
                local_f_modified_y = list(self.tdpa_data.local_f_modified_y)
                local_f_modified_z = list(self.tdpa_data.local_f_modified_z)
                
                # Energy Z-axis comparison
                self.local_energy_z_plot.clear()
                self.safe_plot_data(self.local_energy_z_plot, local_times, local_e_s_in_z, 'blue', 'E_s_in_Z')
                self.safe_plot_data(self.local_energy_z_plot, local_times, local_e_m_out_z, 'red', 'E_m_out_Z')
                
                # Force X comparison
                self.local_force_x_plot.clear()
                self.safe_plot_data(self.local_force_x_plot, local_times, local_f_original_x, 'green', 'F_original_X')
                self.safe_plot_data(self.local_force_x_plot, local_times, local_f_modified_x, 'orange', 'F_modified_X')
                
                # Force Y comparison
                self.local_force_y_plot.clear()
                self.safe_plot_data(self.local_force_y_plot, local_times, local_f_original_y, 'green', 'F_original_Y')
                self.safe_plot_data(self.local_force_y_plot, local_times, local_f_modified_y, 'orange', 'F_modified_Y')
                
                # Force Z comparison
                self.local_force_z_plot.clear()
                self.safe_plot_data(self.local_force_z_plot, local_times, local_f_original_z, 'green', 'F_original_Z')
                self.safe_plot_data(self.local_force_z_plot, local_times, local_f_modified_z, 'orange', 'F_modified_Z')
            
            # Update remote plots
            if len(self.tdpa_data.remote_time_stamps) > 1:
                remote_times = list(self.tdpa_data.remote_time_stamps)
                
                # Get remote energy Z-axis data
                remote_e_m_in_z = list(self.tdpa_data.remote_e_m_in_z)
                remote_e_s_out_z = list(self.tdpa_data.remote_e_s_out_z)
                
                # Get remote velocity data
                remote_v_original_x = list(self.tdpa_data.remote_v_original_x)
                remote_v_original_y = list(self.tdpa_data.remote_v_original_y)
                remote_v_original_z = list(self.tdpa_data.remote_v_original_z)
                remote_v_modified_x = list(self.tdpa_data.remote_v_modified_x)
                remote_v_modified_y = list(self.tdpa_data.remote_v_modified_y)
                remote_v_modified_z = list(self.tdpa_data.remote_v_modified_z)
                
                # Energy Z-axis comparison
                self.remote_energy_z_plot.clear()
                self.safe_plot_data(self.remote_energy_z_plot, remote_times, remote_e_m_in_z, 'red', 'E_m_in_Z')
                self.safe_plot_data(self.remote_energy_z_plot, remote_times, remote_e_s_out_z, 'blue', 'E_s_out_Z')
                
                # Velocity X comparison
                self.remote_velocity_x_plot.clear()
                self.safe_plot_data(self.remote_velocity_x_plot, remote_times, remote_v_original_x, 'purple', 'V_original_X')
                self.safe_plot_data(self.remote_velocity_x_plot, remote_times, remote_v_modified_x, 'cyan', 'V_modified_X')
                
                # Velocity Y comparison
                self.remote_velocity_y_plot.clear()
                self.safe_plot_data(self.remote_velocity_y_plot, remote_times, remote_v_original_y, 'purple', 'V_original_Y')
                self.safe_plot_data(self.remote_velocity_y_plot, remote_times, remote_v_modified_y, 'cyan', 'V_modified_Y')
                
                # Velocity Z comparison
                self.remote_velocity_z_plot.clear()
                self.safe_plot_data(self.remote_velocity_z_plot, remote_times, remote_v_original_z, 'purple', 'V_original_Z')
                self.safe_plot_data(self.remote_velocity_z_plot, remote_times, remote_v_modified_z, 'cyan', 'V_modified_Z')
                
        except Exception as e:
            print(f"Error updating plots: {e}")
    
    def reset_data(self):
        """Reset all data"""
        self.tdpa_data.reset()
        self.ros_node.get_logger().info('Data reset')


def main():
    # Initialize ROS2
    rclpy.init()
    
    # Create Qt application
    app = QApplication(sys.argv)
    
    # Create data storage
    tdpa_data = TDPAAxisComparisonData()
    
    # Create ROS2 node
    ros_node = TDPAAxisComparisonNode(tdpa_data)
    
    # Create Qt widget
    widget = TDPAAxisComparisonWidget(tdpa_data, ros_node)
    widget.show()
    
    # Run ROS2 node in separate thread
    import threading
    ros_thread = threading.Thread(target=lambda: rclpy.spin(ros_node))
    ros_thread.daemon = True
    ros_thread.start()
    
    # Run Qt application
    try:
        sys.exit(app.exec_())
    finally:
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
