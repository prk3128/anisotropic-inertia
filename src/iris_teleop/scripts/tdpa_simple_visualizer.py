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


class TDPASimpleVisualizerData:
    """Class to store and manage TDPA simple visualization data"""
    def __init__(self, max_points=10000):
        self.max_points = max_points
        self.reset()
    
    def reset(self):
        """Reset all data arrays"""
        self.local_time_stamps = deque(maxlen=self.max_points)
        self.remote_time_stamps = deque(maxlen=self.max_points)
        
        # Local Desired Data: e_s_in, e_m_out
        self.local_e_s_in = deque(maxlen=self.max_points)
        self.local_e_m_out = deque(maxlen=self.max_points)
        
        # Remote Desired Data: e_m_in, e_s_out
        self.remote_e_m_in = deque(maxlen=self.max_points)
        self.remote_e_s_out = deque(maxlen=self.max_points)
    
    def add_local_data_point(self, msg, start_time_sec):
        """Add new data point from Local Desired TeleopState message: e_s_in, e_m_out"""
        try:
            tdpa = msg.tdpa
            
            # Use ROS timestamp from header and make it relative to node start time
            ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
            relative_time = ros_timestamp_sec - start_time_sec
            
            # Calculate energy magnitudes from Vector3 (x, y, z components)
            e_s_in_mag = (tdpa.e_s_in.energy_translation.x**2 + 
                          tdpa.e_s_in.energy_translation.y**2 + 
                          tdpa.e_s_in.energy_translation.z**2)**0.5
            e_m_out_mag = (tdpa.e_m_out.energy_translation.x**2 + 
                           tdpa.e_m_out.energy_translation.y**2 + 
                           tdpa.e_m_out.energy_translation.z**2)**0.5
            
            # Add all data atomically to maintain synchronization
            self.local_time_stamps.append(float(relative_time))
            self.local_e_s_in.append(float(e_s_in_mag))
            self.local_e_m_out.append(float(e_m_out_mag))
            
        except Exception as e:
            print(f"Error adding local data point: {e}")
    
    def add_remote_data_point(self, msg, start_time_sec):
        """Add new data point from Remote Desired TeleopState message: e_m_in, e_s_out"""
        try:
            tdpa = msg.tdpa
            
            # Use ROS timestamp from header and make it relative to node start time
            ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
            relative_time = ros_timestamp_sec - start_time_sec
            
            # Calculate energy magnitudes from Vector3 (x, y, z components)
            e_m_in_mag = (tdpa.e_m_in.energy_translation.x**2 + 
                          tdpa.e_m_in.energy_translation.y**2 + 
                          tdpa.e_m_in.energy_translation.z**2)**0.5
            e_s_out_mag = (tdpa.e_s_out.energy_translation.x**2 + 
                           tdpa.e_s_out.energy_translation.y**2 + 
                           tdpa.e_s_out.energy_translation.z**2)**0.5
            
            # Add all data atomically to maintain synchronization
            self.remote_time_stamps.append(float(relative_time))
            self.remote_e_m_in.append(float(e_m_in_mag))
            self.remote_e_s_out.append(float(e_s_out_mag))
            
        except Exception as e:
            print(f"Error adding remote data point: {e}")


class TDPASimpleVisualizerNode(Node):
    """ROS2 Node for subscribing to Teleop_LocalDesired and Teleop_RemoteDesired messages"""
    def __init__(self, tdpa_data):
        super().__init__('tdpa_simple_visualizer_node')
        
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
        
        self.get_logger().info('TDPA Simple Visualizer Node started')
        self.get_logger().info('Subscribing to:')
        self.get_logger().info('  - Teleop_LocalDesired (e_s_in, e_m_out)')
        self.get_logger().info('  - Teleop_RemoteDesired (e_m_in, e_s_out)')
    
    def teleop_callback_local_desired(self, msg):
        """Callback function for Local Desired TeleopState messages"""
        self.tdpa_data.add_local_data_point(msg, self.start_time_sec)
    
    def teleop_callback_remote_desired(self, msg):
        """Callback function for Remote Desired TeleopState messages"""
        self.tdpa_data.add_remote_data_point(msg, self.start_time_sec)


class TDPASimpleVisualizerWidget(QMainWindow):
    """Main Qt widget for TDPA simple visualization"""
    
    def __init__(self, tdpa_data, ros_node):
        super().__init__()
        
        self.tdpa_data = tdpa_data
        self.ros_node = ros_node
        
        self.setWindowTitle("TDPA Simple Visualizer - Energy Data")
        self.setGeometry(100, 100, 1400, 800)
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Info label
        info_label = QLabel("TDPA Energy Visualization")
        info_label.setFont(QFont("Arial", 14, QFont.Bold))
        
        # Reset button
        reset_button = QPushButton("Reset Data")
        reset_button.clicked.connect(self.reset_data)
        reset_button.setStyleSheet("QPushButton { background-color: #ff6b6b; color: white; font-weight: bold; padding: 10px; }")
        
        control_layout.addWidget(info_label)
        control_layout.addStretch()
        control_layout.addWidget(reset_button)
        
        layout.addLayout(control_layout)
        
        # Create plots in 2x2 grid
        plots_layout = QGridLayout()
        
        # Local plots
        self.local_e_s_in_plot = self.create_plot_widget("Local E_s_in", "Energy (J)", "blue")
        self.local_e_m_out_plot = self.create_plot_widget("Local E_m_out", "Energy (J)", "red")
        self.local_comparison_plot = self.create_comparison_plot_widget("Local Energy Comparison", "Energy (J)")
        
        # Remote plots
        self.remote_e_m_in_plot = self.create_plot_widget("Remote E_m_in", "Energy (J)", "green")
        self.remote_e_s_out_plot = self.create_plot_widget("Remote E_s_out", "Energy (J)", "orange")
        self.remote_comparison_plot = self.create_comparison_plot_widget("Remote Energy Comparison", "Energy (J)")
        
        # Layout plots in 2x3 grid
        plots_layout.addWidget(self.local_e_s_in_plot, 0, 0)
        plots_layout.addWidget(self.local_e_m_out_plot, 0, 1)
        plots_layout.addWidget(self.local_comparison_plot, 0, 2)
        
        plots_layout.addWidget(self.remote_e_m_in_plot, 1, 0)
        plots_layout.addWidget(self.remote_e_s_out_plot, 1, 1)
        plots_layout.addWidget(self.remote_comparison_plot, 1, 2)
        
        layout.addLayout(plots_layout)
        
        # Timer for updating plots
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plots)
        self.timer.start(50)  # Update every 50ms
    
    def create_plot_widget(self, title, y_label, color):
        """Create a configured plot widget"""
        plot_widget = pg.PlotWidget(title=title)
        plot_widget.setLabel('left', y_label)
        plot_widget.setLabel('bottom', 'Time (s)')
        plot_widget.setBackground('w')
        plot_widget.showGrid(x=True, y=True)
        plot_widget.getPlotItem().getViewBox().setMouseEnabled(x=True, y=True)
        return plot_widget
    
    def create_comparison_plot_widget(self, title, y_label):
        """Create a comparison plot widget with legend"""
        plot_widget = pg.PlotWidget(title=title)
        plot_widget.setLabel('left', y_label)
        plot_widget.setLabel('bottom', 'Time (s)')
        plot_widget.setBackground('w')
        plot_widget.showGrid(x=True, y=True)
        plot_widget.addLegend()
        plot_widget.getPlotItem().getViewBox().setMouseEnabled(x=True, y=True)
        return plot_widget
    
    def safe_plot_data(self, plot_widget, times_data, energy_data, color, name=None):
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
                if name:
                    plot_widget.plot(valid_times, valid_energy, pen=pen, name=name)
                else:
                    plot_widget.plot(valid_times, valid_energy, pen=pen)
                    
        except Exception as e:
            print(f"Error plotting data: {e}")
    
    def update_plots(self):
        """Update all plots with latest data"""
        try:
            # Update local plots
            if len(self.tdpa_data.local_time_stamps) > 1:
                local_times = list(self.tdpa_data.local_time_stamps)
                local_e_s_in = list(self.tdpa_data.local_e_s_in)
                local_e_m_out = list(self.tdpa_data.local_e_m_out)
                
                # Individual plots
                self.local_e_s_in_plot.clear()
                self.safe_plot_data(self.local_e_s_in_plot, local_times, local_e_s_in, 'blue')
                
                self.local_e_m_out_plot.clear()
                self.safe_plot_data(self.local_e_m_out_plot, local_times, local_e_m_out, 'red')
                
                # Comparison plot
                self.local_comparison_plot.clear()
                self.safe_plot_data(self.local_comparison_plot, local_times, local_e_s_in, 'blue', 'E_s_in')
                self.safe_plot_data(self.local_comparison_plot, local_times, local_e_m_out, 'red', 'E_m_out')
            
            # Update remote plots
            if len(self.tdpa_data.remote_time_stamps) > 1:
                remote_times = list(self.tdpa_data.remote_time_stamps)
                remote_e_m_in = list(self.tdpa_data.remote_e_m_in)
                remote_e_s_out = list(self.tdpa_data.remote_e_s_out)
                
                # Individual plots
                self.remote_e_m_in_plot.clear()
                self.safe_plot_data(self.remote_e_m_in_plot, remote_times, remote_e_m_in, 'green')
                
                self.remote_e_s_out_plot.clear()
                self.safe_plot_data(self.remote_e_s_out_plot, remote_times, remote_e_s_out, 'orange')
                
                # Comparison plot
                self.remote_comparison_plot.clear()
                self.safe_plot_data(self.remote_comparison_plot, remote_times, remote_e_m_in, 'green', 'E_m_in')
                self.safe_plot_data(self.remote_comparison_plot, remote_times, remote_e_s_out, 'orange', 'E_s_out')
                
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
    tdpa_data = TDPASimpleVisualizerData()
    
    # Create ROS2 node
    ros_node = TDPASimpleVisualizerNode(tdpa_data)
    
    # Create Qt widget
    widget = TDPASimpleVisualizerWidget(tdpa_data, ros_node)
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
