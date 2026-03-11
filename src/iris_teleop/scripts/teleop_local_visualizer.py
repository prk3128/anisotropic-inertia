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


class TeleopLocalVisualizerData:
    """Class to store and manage TeleopLocalDesired visualization data"""
    def __init__(self, max_points=10000):
        self.max_points = max_points
        self.reset()
    
    def reset(self):
        """Reset all data arrays"""
        self.time_stamps = deque(maxlen=self.max_points)
        
        # Energy data: e_s_out vs e_m_in (Z components)
        self.e_s_out_z = deque(maxlen=self.max_points)
        self.e_m_in_z = deque(maxlen=self.max_points)
        
        # Force data: f_original vs fh (Z components)
        self.f_original_z = deque(maxlen=self.max_points)
        self.fh_z = deque(maxlen=self.max_points)
        
        # Force comparison: f_original vs f_modified (Z components)
        self.f_modified_z = deque(maxlen=self.max_points)
    
    def add_data_point(self, msg, start_time_sec):
        """Add new data point from TeleopLocalDesired message"""
        try:
            tdpa = msg.tdpa
            
            # Use ROS timestamp from header and make it relative to node start time
            ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
            relative_time = ros_timestamp_sec - start_time_sec
            
            # Get Z components from Vector3 for energy
            e_s_out_z = -float(tdpa.e_s_out.energy_translation.z)
            e_m_in_z = float(tdpa.e_m_in.energy_translation.z)
            
            # Get Z components from forces
            f_original_z = float(tdpa.f_original.force.z)
            fh_z = float(tdpa.fh.force.z)
            f_modified_z = float(tdpa.f_modified.force.z)
            
            # Add all data atomically to maintain synchronization
            self.time_stamps.append(float(relative_time))
            self.e_s_out_z.append(e_s_out_z)
            self.e_m_in_z.append(e_m_in_z)
            self.f_original_z.append(f_original_z)
            self.fh_z.append(fh_z)
            self.f_modified_z.append(f_modified_z)
            
        except Exception as e:
            print(f"Error adding data point: {e}")


class TeleopLocalVisualizerNode(Node):
    """ROS2 Node for subscribing to TeleopLocalDesired messages"""
    def __init__(self, data_storage):
        super().__init__('teleop_local_visualizer_node')
        
        self.data_storage = data_storage
        self.start_time = self.get_clock().now()
        self.start_time_sec = self.start_time.nanoseconds * 1e-9
        
        # QoS profile for reliable communication
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Create subscription for TeleopLocalDesired topic
        self.subscription = self.create_subscription(
            TeleopState,
            "/rightarm/Teleop_LocalDesired",
            self.teleop_callback,
            qos
        )
        
        self.get_logger().info('Teleop Local Visualizer Node started')
        self.get_logger().info('Subscribing to: /rightarm/Teleop_LocalDesired')
        self.get_logger().info('Plotting: e_s_out vs e_m_in, f_original vs fh, f_original vs f_modified')
    
    def teleop_callback(self, msg):
        """Callback function for TeleopLocalDesired messages"""
        self.data_storage.add_data_point(msg, self.start_time_sec)


class TeleopLocalVisualizerWidget(QMainWindow):
    """Main Qt widget for TeleopLocalDesired visualization"""
    
    def __init__(self, data_storage, ros_node):
        super().__init__()
        
        self.data_storage = data_storage
        self.ros_node = ros_node
        
        self.setWindowTitle("Teleop Local Desired Visualizer - Z-axis Components")
        self.setGeometry(100, 100, 1800, 600)
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Info label
        info_label = QLabel("TeleopLocalDesired Visualization: Energy & Force Z-axis Components")
        info_label.setFont(QFont("Arial", 14, QFont.Bold))
        
        # Reset button
        reset_button = QPushButton("Reset Data")
        reset_button.clicked.connect(self.reset_data)
        reset_button.setStyleSheet("QPushButton { background-color: #ff6b6b; color: white; font-weight: bold; padding: 10px; }")
        
        control_layout.addWidget(info_label)
        control_layout.addStretch()
        control_layout.addWidget(reset_button)
        
        layout.addLayout(control_layout)
        
        # Create plots in 1x3 horizontal layout
        plots_layout = QHBoxLayout()
        
        # Plot 1: e_s_out vs e_m_in
        self.energy_plot = self.create_comparison_plot("Energy Z-axis: E_s_out vs E_m_in", "Energy (J)")
        
        # Plot 2: f_original vs fh
        self.force_fh_plot = self.create_comparison_plot("Force Z-axis: F_original vs FH", "Force (N)")
        
        # Plot 3: f_original vs f_modified
        self.force_modified_plot = self.create_comparison_plot("Force Z-axis: F_original vs F_modified", "Force (N)")
        
        # Add plots to horizontal layout
        plots_layout.addWidget(self.energy_plot)
        plots_layout.addWidget(self.force_fh_plot)
        plots_layout.addWidget(self.force_modified_plot)
        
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
    
    def safe_plot_data(self, plot_widget, times_data, data1, data2, color1, color2, name1, name2):
        """Safely plot two data series after converting to numpy array and checking for valid values"""
        try:
            if len(times_data) == 0 or len(data1) == 0 or len(data2) == 0:
                return
                
            # Convert to numpy arrays
            times_array = np.array(times_data, dtype=float)
            data1_array = np.array(data1, dtype=float)
            data2_array = np.array(data2, dtype=float)
            
            # Ensure all arrays have the same length
            min_length = min(len(times_array), len(data1_array), len(data2_array))
            if min_length <= 1:
                return
                
            # Truncate to same length
            times_array = times_array[:min_length]
            data1_array = data1_array[:min_length]
            data2_array = data2_array[:min_length]
            
            # Remove invalid values
            valid_mask = np.isfinite(times_array) & np.isfinite(data1_array) & np.isfinite(data2_array)
            if not np.any(valid_mask):
                return
                
            valid_times = times_array[valid_mask]
            valid_data1 = data1_array[valid_mask]
            valid_data2 = data2_array[valid_mask]
            
            if len(valid_times) > 1:
                pen1 = pg.mkPen(color=color1, width=2)
                pen2 = pg.mkPen(color=color2, width=2)
                plot_widget.plot(valid_times, valid_data1, pen=pen1, name=name1)
                plot_widget.plot(valid_times, valid_data2, pen=pen2, name=name2)
                    
        except Exception as e:
            print(f"Error plotting data: {e}")
    
    def update_plots(self):
        """Update all plots with latest data"""
        try:
            if len(self.data_storage.time_stamps) > 1:
                times = list(self.data_storage.time_stamps)
                
                # Get energy data
                e_s_out_z = list(self.data_storage.e_s_out_z)
                e_m_in_z = list(self.data_storage.e_m_in_z)
                
                # Get force data
                f_original_z = list(self.data_storage.f_original_z)
                fh_z = list(self.data_storage.fh_z)
                f_modified_z = list(self.data_storage.f_modified_z)
                
                # Update energy plot: e_s_out vs e_m_in
                self.energy_plot.clear()
                self.safe_plot_data(self.energy_plot, times, e_s_out_z, e_m_in_z, 
                                   'blue', 'red', 'E_s_out_Z', 'E_m_in_Z')
                
                # Update force vs fh plot: f_original vs fh
                self.force_fh_plot.clear()
                self.safe_plot_data(self.force_fh_plot, times, f_original_z, fh_z, 
                                   'green', 'orange', 'F_original_Z', 'FH_Z')
                
                # Update force comparison plot: f_original vs f_modified
                self.force_modified_plot.clear()
                self.safe_plot_data(self.force_modified_plot, times, f_original_z, f_modified_z, 
                                   'green', 'purple', 'F_original_Z', 'F_modified_Z')
                
        except Exception as e:
            print(f"Error updating plots: {e}")
    
    def reset_data(self):
        """Reset all data"""
        self.data_storage.reset()
        self.ros_node.get_logger().info('Data reset')


def main():
    # Initialize ROS2
    rclpy.init()
    
    # Create Qt application
    app = QApplication(sys.argv)
    
    # Create data storage
    data_storage = TeleopLocalVisualizerData()
    
    # Create ROS2 node
    ros_node = TeleopLocalVisualizerNode(data_storage)
    
    # Create Qt widget
    widget = TeleopLocalVisualizerWidget(data_storage, ros_node)
    widget.show()
    
    # Run ROS2 node in separate thread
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
