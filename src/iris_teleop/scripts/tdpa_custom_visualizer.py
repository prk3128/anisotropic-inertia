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
                            QWidget, QLabel, QPushButton, QGridLayout, QTabWidget)
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QFont
import pyqtgraph as pg

# ROS2 message imports
from iris_teleop.msg import TeleopState


class TDPACustomVisualizerData:
    """Class to store and manage TDPA custom visualization data"""
    def __init__(self, max_points=10000):
        self.max_points = max_points
        self.reset()
    
    def reset(self):
        """Reset all data arrays"""
        self.local_time_stamps = deque(maxlen=self.max_points)
        self.remote_time_stamps = deque(maxlen=self.max_points)
        
        # Local Desired Data: e_s_in, e_m_out, -fe, vm
        self.local_e_s_in = deque(maxlen=self.max_points)
        self.local_e_m_out = deque(maxlen=self.max_points)
        self.local_minus_fe_x = deque(maxlen=self.max_points)
        self.local_minus_fe_y = deque(maxlen=self.max_points)
        self.local_minus_fe_z = deque(maxlen=self.max_points)
        self.local_vm_x = deque(maxlen=self.max_points)
        self.local_vm_y = deque(maxlen=self.max_points)
        self.local_vm_z = deque(maxlen=self.max_points)
        
        # Remote Desired Data: e_m_in, e_s_out, fh, vm
        self.remote_e_m_in = deque(maxlen=self.max_points)
        self.remote_e_s_out = deque(maxlen=self.max_points)
        self.remote_fh_x = deque(maxlen=self.max_points)
        self.remote_fh_y = deque(maxlen=self.max_points)
        self.remote_fh_z = deque(maxlen=self.max_points)
        self.remote_vm_x = deque(maxlen=self.max_points)
        self.remote_vm_y = deque(maxlen=self.max_points)
        self.remote_vm_z = deque(maxlen=self.max_points)
    
    def add_local_data_point(self, msg, start_time_sec):
        """Add new data point from Local Desired TeleopState message: e_s_in, e_m_out, -fe, vm"""
        try:
            tdpa = msg.tdpa
            
            # Use ROS timestamp from header and make it relative to node start time
            ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
            relative_time = ros_timestamp_sec - start_time_sec
            
            # Calculate all data points first
            e_s_in_mag = (tdpa.e_s_in.energy_translation.x**2 + 
                          tdpa.e_s_in.energy_translation.y**2 + 
                          tdpa.e_s_in.energy_translation.z**2)**0.5
            e_m_out_mag = (tdpa.e_m_out.energy_translation.x**2 + 
                           tdpa.e_m_out.energy_translation.y**2 + 
                           tdpa.e_m_out.energy_translation.z**2)**0.5
            
            minus_fe_x = float(-tdpa.fe.force.x)
            minus_fe_y = float(-tdpa.fe.force.y)
            minus_fe_z = float(-tdpa.fe.force.z)
            
            vm_x = float(tdpa.vm.linear.x)
            vm_y = float(tdpa.vm.linear.y)
            vm_z = float(tdpa.vm.linear.z)
            
            # Add all data atomically to maintain synchronization
            self.local_time_stamps.append(relative_time)
            self.local_e_s_in.append(float(e_s_in_mag))
            self.local_e_m_out.append(float(e_m_out_mag))
            self.local_minus_fe_x.append(minus_fe_x)
            self.local_minus_fe_y.append(minus_fe_y)
            self.local_minus_fe_z.append(minus_fe_z)
            self.local_vm_x.append(vm_x)
            self.local_vm_y.append(vm_y)
            self.local_vm_z.append(vm_z)
        except Exception as e:
            print(f"Error adding local data point: {e}")
    
    def add_remote_data_point(self, msg, start_time_sec):
        """Add new data point from Remote Desired TeleopState message: e_m_in, e_s_out, fh, vm"""
        try:
            tdpa = msg.tdpa
            
            # Use ROS timestamp from header and make it relative to node start time
            ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
            relative_time = ros_timestamp_sec - start_time_sec
            
            # Calculate all data points first
            e_m_in_mag = (tdpa.e_m_in.energy_translation.x**2 + 
                          tdpa.e_m_in.energy_translation.y**2 + 
                          tdpa.e_m_in.energy_translation.z**2)**0.5
            e_s_out_mag = (tdpa.e_s_out.energy_translation.x**2 + 
                           tdpa.e_s_out.energy_translation.y**2 + 
                           tdpa.e_s_out.energy_translation.z**2)**0.5
            
            fh_x = float(tdpa.fh.force.x)
            fh_y = float(tdpa.fh.force.y)
            fh_z = float(tdpa.fh.force.z)
            
            vm_x = float(tdpa.vm.linear.x)
            vm_y = float(tdpa.vm.linear.y)
            vm_z = float(tdpa.vm.linear.z)
            
            # Add all data atomically to maintain synchronization
            self.remote_time_stamps.append(relative_time)
            self.remote_e_m_in.append(float(e_m_in_mag))
            self.remote_e_s_out.append(float(e_s_out_mag))
            self.remote_fh_x.append(fh_x)
            self.remote_fh_y.append(fh_y)
            self.remote_fh_z.append(fh_z)
            self.remote_vm_x.append(vm_x)
            self.remote_vm_y.append(vm_y)
            self.remote_vm_z.append(vm_z)
        except Exception as e:
            print(f"Error adding remote data point: {e}")


class TDPACustomVisualizerNode(Node):
    """ROS2 Node for subscribing to Teleop_LocalDesired and Teleop_RemoteDesired messages"""
    def __init__(self, tdpa_data):
        super().__init__('tdpa_custom_visualizer_node')
        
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
        
        self.get_logger().info('TDPA Custom Visualizer Node started')
        self.get_logger().info('Subscribing to:')
        self.get_logger().info('  - Teleop_LocalDesired (e_s_in, e_m_out, -fe, vm)')
        self.get_logger().info('  - Teleop_RemoteDesired (e_m_in, e_s_out, fh, vm)')
    
    def teleop_callback_local_desired(self, msg):
        """Callback function for Local Desired TeleopState messages"""
        self.tdpa_data.add_local_data_point(msg, self.start_time_sec)
    
    def teleop_callback_remote_desired(self, msg):
        """Callback function for Remote Desired TeleopState messages"""
        self.tdpa_data.add_remote_data_point(msg, self.start_time_sec)


class TDPACustomVisualizerWidget(QMainWindow):
    """Main Qt widget for TDPA custom visualization"""
    
    def __init__(self, tdpa_data, ros_node):
        super().__init__()
        
        self.tdpa_data = tdpa_data
        self.ros_node = ros_node
        
        self.setWindowTitle("TDPA Custom Visualizer - Local/Remote Desired Data")
        self.setGeometry(100, 100, 1800, 1000)
        
        # Create central widget with tabs
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Info label
        info_label = QLabel("TDPA Custom Data Visualization")
        info_label.setFont(QFont("Arial", 12, QFont.Bold))
        
        # Reset button
        reset_button = QPushButton("Reset Data")
        reset_button.clicked.connect(self.reset_data)
        reset_button.setStyleSheet("QPushButton { background-color: #ff6b6b; color: white; font-weight: bold; padding: 8px; }")
        
        control_layout.addWidget(info_label)
        control_layout.addStretch()
        control_layout.addWidget(reset_button)
        
        layout.addLayout(control_layout)
        
        # Create tab widget
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        # Create tabs
        self.create_local_tab()
        self.create_remote_tab()
        self.create_comparison_tab()
        
        # Timer for updating plots
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plots)
        self.timer.start(1)  # Update every 100ms
    
    def create_local_tab(self):
        """Create Local Desired data tab"""
        local_widget = QWidget()
        local_layout = QGridLayout(local_widget)
        
        # Local Energy plots
        self.local_e_s_in_plot = self.create_plot_widget("E_s_in (Local)", "Energy (J)", "blue")
        self.local_e_m_out_plot = self.create_plot_widget("E_m_out (Local)", "Energy (J)", "red")
        
        # Local -FE plots
        self.local_minus_fe_x_plot = self.create_plot_widget("-FE X (Local)", "Force (N)", "green")
        self.local_minus_fe_y_plot = self.create_plot_widget("-FE Y (Local)", "Force (N)", "orange")
        self.local_minus_fe_z_plot = self.create_plot_widget("-FE Z (Local)", "Force (N)", "purple")
        
        # Local VM plots
        self.local_vm_x_plot = self.create_plot_widget("VM X (Local)", "Velocity (m/s)", "cyan")
        self.local_vm_y_plot = self.create_plot_widget("VM Y (Local)", "Velocity (m/s)", "magenta")
        self.local_vm_z_plot = self.create_plot_widget("VM Z (Local)", "Velocity (m/s)", "yellow")
        
        # Layout the plots in a 3x3 grid
        local_layout.addWidget(self.local_e_s_in_plot, 0, 0)
        local_layout.addWidget(self.local_e_m_out_plot, 0, 1)
        local_layout.addWidget(QLabel(), 0, 2)  # Empty space
        
        local_layout.addWidget(self.local_minus_fe_x_plot, 1, 0)
        local_layout.addWidget(self.local_minus_fe_y_plot, 1, 1)
        local_layout.addWidget(self.local_minus_fe_z_plot, 1, 2)
        
        local_layout.addWidget(self.local_vm_x_plot, 2, 0)
        local_layout.addWidget(self.local_vm_y_plot, 2, 1)
        local_layout.addWidget(self.local_vm_z_plot, 2, 2)
        
        self.tabs.addTab(local_widget, "Local Desired (e_s_in, e_m_out, -fe, vm)")
    
    def create_remote_tab(self):
        """Create Remote Desired data tab"""
        remote_widget = QWidget()
        remote_layout = QGridLayout(remote_widget)
        
        # Remote Energy plots
        self.remote_e_m_in_plot = self.create_plot_widget("E_m_in (Remote)", "Energy (J)", "blue")
        self.remote_e_s_out_plot = self.create_plot_widget("E_s_out (Remote)", "Energy (J)", "red")
        
        # Remote FH plots
        self.remote_fh_x_plot = self.create_plot_widget("FH X (Remote)", "Force (N)", "green")
        self.remote_fh_y_plot = self.create_plot_widget("FH Y (Remote)", "Force (N)", "orange")
        self.remote_fh_z_plot = self.create_plot_widget("FH Z (Remote)", "Force (N)", "purple")
        
        # Remote VM plots
        self.remote_vm_x_plot = self.create_plot_widget("VM X (Remote)", "Velocity (m/s)", "cyan")
        self.remote_vm_y_plot = self.create_plot_widget("VM Y (Remote)", "Velocity (m/s)", "magenta")
        self.remote_vm_z_plot = self.create_plot_widget("VM Z (Remote)", "Velocity (m/s)", "yellow")
        
        # Layout the plots in a 3x3 grid
        remote_layout.addWidget(self.remote_e_m_in_plot, 0, 0)
        remote_layout.addWidget(self.remote_e_s_out_plot, 0, 1)
        remote_layout.addWidget(QLabel(), 0, 2)  # Empty space
        
        remote_layout.addWidget(self.remote_fh_x_plot, 1, 0)
        remote_layout.addWidget(self.remote_fh_y_plot, 1, 1)
        remote_layout.addWidget(self.remote_fh_z_plot, 1, 2)
        
        remote_layout.addWidget(self.remote_vm_x_plot, 2, 0)
        remote_layout.addWidget(self.remote_vm_y_plot, 2, 1)
        remote_layout.addWidget(self.remote_vm_z_plot, 2, 2)
        
        self.tabs.addTab(remote_widget, "Remote Desired (e_m_in, e_s_out, fh, vm)")
    
    def create_comparison_tab(self):
        """Create comparison tab for energy and VM data"""
        comparison_widget = QWidget()
        comparison_layout = QGridLayout(comparison_widget)
        
        # Energy comparison plots
        self.energy_comparison_plot = pg.PlotWidget(title="Energy Comparison")
        self.energy_comparison_plot.setLabel('left', 'Energy (J)')
        self.energy_comparison_plot.setLabel('bottom', 'Time (s)')
        self.energy_comparison_plot.setBackground('w')
        self.energy_comparison_plot.showGrid(x=True, y=True)
        self.energy_comparison_plot.addLegend()
        
        # VM comparison plots (3 subplots for X, Y, Z)
        self.vm_x_comparison_plot = pg.PlotWidget(title="VM X Comparison")
        self.vm_x_comparison_plot.setLabel('left', 'Velocity (m/s)')
        self.vm_x_comparison_plot.setLabel('bottom', 'Time (s)')
        self.vm_x_comparison_plot.setBackground('w')
        self.vm_x_comparison_plot.showGrid(x=True, y=True)
        self.vm_x_comparison_plot.addLegend()
        
        self.vm_y_comparison_plot = pg.PlotWidget(title="VM Y Comparison")
        self.vm_y_comparison_plot.setLabel('left', 'Velocity (m/s)')
        self.vm_y_comparison_plot.setLabel('bottom', 'Time (s)')
        self.vm_y_comparison_plot.setBackground('w')
        self.vm_y_comparison_plot.showGrid(x=True, y=True)
        self.vm_y_comparison_plot.addLegend()
        
        self.vm_z_comparison_plot = pg.PlotWidget(title="VM Z Comparison")
        self.vm_z_comparison_plot.setLabel('left', 'Velocity (m/s)')
        self.vm_z_comparison_plot.setLabel('bottom', 'Time (s)')
        self.vm_z_comparison_plot.setBackground('w')
        self.vm_z_comparison_plot.showGrid(x=True, y=True)
        self.vm_z_comparison_plot.addLegend()
        
        # Layout the comparison plots
        comparison_layout.addWidget(self.energy_comparison_plot, 0, 0, 1, 2)
        comparison_layout.addWidget(self.vm_x_comparison_plot, 1, 0)
        comparison_layout.addWidget(self.vm_y_comparison_plot, 1, 1)
        comparison_layout.addWidget(self.vm_z_comparison_plot, 2, 0, 1, 2)
        
        self.tabs.addTab(comparison_widget, "Comparison")
    
    def create_plot_widget(self, title, y_label, color):
        """Create a configured plot widget"""
        plot_widget = pg.PlotWidget(title=title)
        plot_widget.setLabel('left', y_label)
        plot_widget.setLabel('bottom', 'Time (s)')
        plot_widget.setBackground('w')
        plot_widget.showGrid(x=True, y=True)
        plot_widget.getPlotItem().getViewBox().setMouseEnabled(x=True, y=True)
        return plot_widget
    
    def update_plots(self):
        """Update all plots with latest data"""
        self.update_local_plots()
        self.update_remote_plots()
        self.update_comparison_plots()
    
    def safe_plot_data(self, plot_widget, times, data, color):
        """Safely plot data after converting to numpy array and checking for valid values"""
        try:
            # Convert to numpy array and filter out invalid values
            times_array = np.array(times, dtype=float)
            data_array = np.array(data, dtype=float)
            
            # Ensure both arrays have the same length
            min_length = min(len(times_array), len(data_array))
            if min_length > 0:
                # Truncate both arrays to the same length
                times_array = times_array[:min_length]
                data_array = data_array[:min_length]
                
                # Remove NaN and infinite values
                valid_mask = np.isfinite(times_array) & np.isfinite(data_array)
                if np.any(valid_mask):
                    valid_times = times_array[valid_mask]
                    valid_data = data_array[valid_mask]
                    if len(valid_times) > 0 and len(valid_data) > 0:
                        plot_widget.plot(valid_times, valid_data, 
                                       pen=pg.mkPen(color=color, width=2))
        except Exception as e:
            print(f"Error plotting data: {e}")

    def update_local_plots(self):
        """Update local plots"""
        if len(self.tdpa_data.local_time_stamps) > 1:
            # Make a safe copy of all data at once to avoid length mismatches
            times = list(self.tdpa_data.local_time_stamps)
            e_s_in_data = list(self.tdpa_data.local_e_s_in)
            e_m_out_data = list(self.tdpa_data.local_e_m_out)
            fe_x_data = list(self.tdpa_data.local_minus_fe_x)
            fe_y_data = list(self.tdpa_data.local_minus_fe_y)
            fe_z_data = list(self.tdpa_data.local_minus_fe_z)
            vm_x_data = list(self.tdpa_data.local_vm_x)
            vm_y_data = list(self.tdpa_data.local_vm_y)
            vm_z_data = list(self.tdpa_data.local_vm_z)
            
            # Energy plots
            self.local_e_s_in_plot.clear()
            self.safe_plot_data(self.local_e_s_in_plot, times, e_s_in_data, 'blue')
            
            self.local_e_m_out_plot.clear()
            self.safe_plot_data(self.local_e_m_out_plot, times, e_m_out_data, 'red')
            
            # -FE plots
            self.local_minus_fe_x_plot.clear()
            self.safe_plot_data(self.local_minus_fe_x_plot, times, fe_x_data, 'green')
            
            self.local_minus_fe_y_plot.clear()
            self.safe_plot_data(self.local_minus_fe_y_plot, times, fe_y_data, 'orange')
            
            self.local_minus_fe_z_plot.clear()
            self.safe_plot_data(self.local_minus_fe_z_plot, times, fe_z_data, 'purple')
            
            # VM plots
            self.local_vm_x_plot.clear()
            self.safe_plot_data(self.local_vm_x_plot, times, vm_x_data, 'cyan')
            
            self.local_vm_y_plot.clear()
            self.safe_plot_data(self.local_vm_y_plot, times, vm_y_data, 'magenta')
            
            self.local_vm_z_plot.clear()
            self.safe_plot_data(self.local_vm_z_plot, times, vm_z_data, 'yellow')
    
    def update_remote_plots(self):
        """Update remote plots"""
        if len(self.tdpa_data.remote_time_stamps) > 1:
            # Make a safe copy of all data at once to avoid length mismatches
            times = list(self.tdpa_data.remote_time_stamps)
            e_m_in_data = list(self.tdpa_data.remote_e_m_in)
            e_s_out_data = list(self.tdpa_data.remote_e_s_out)
            fh_x_data = list(self.tdpa_data.remote_fh_x)
            fh_y_data = list(self.tdpa_data.remote_fh_y)
            fh_z_data = list(self.tdpa_data.remote_fh_z)
            vm_x_data = list(self.tdpa_data.remote_vm_x)
            vm_y_data = list(self.tdpa_data.remote_vm_y)
            vm_z_data = list(self.tdpa_data.remote_vm_z)
            
            # Energy plots
            self.remote_e_m_in_plot.clear()
            self.safe_plot_data(self.remote_e_m_in_plot, times, e_m_in_data, 'blue')
            
            self.remote_e_s_out_plot.clear()
            self.safe_plot_data(self.remote_e_s_out_plot, times, e_s_out_data, 'red')
            
            # FH plots
            self.remote_fh_x_plot.clear()
            self.safe_plot_data(self.remote_fh_x_plot, times, fh_x_data, 'green')
            
            self.remote_fh_y_plot.clear()
            self.safe_plot_data(self.remote_fh_y_plot, times, fh_y_data, 'orange')
            
            self.remote_fh_z_plot.clear()
            self.safe_plot_data(self.remote_fh_z_plot, times, fh_z_data, 'purple')
            
            # VM plots
            self.remote_vm_x_plot.clear()
            self.safe_plot_data(self.remote_vm_x_plot, times, vm_x_data, 'cyan')
            
            self.remote_vm_y_plot.clear()
            self.safe_plot_data(self.remote_vm_y_plot, times, vm_y_data, 'magenta')
            
            self.remote_vm_z_plot.clear()
            self.safe_plot_data(self.remote_vm_z_plot, times, vm_z_data, 'yellow')
    
    def update_comparison_plots(self):
        """Update comparison plots"""
        # Energy comparison
        self.energy_comparison_plot.clear()
        
        if len(self.tdpa_data.local_time_stamps) > 1:
            local_times = list(self.tdpa_data.local_time_stamps)
            
            # Local energy data with safe plotting
            try:
                e_s_in_data = list(self.tdpa_data.local_e_s_in)
                if len(e_s_in_data) > 0:
                    times_array = np.array(local_times, dtype=float)
                    data_array = np.array(e_s_in_data, dtype=float)
                    valid_mask = np.isfinite(times_array) & np.isfinite(data_array)
                    if np.any(valid_mask):
                        self.energy_comparison_plot.plot(times_array[valid_mask], data_array[valid_mask], 
                                                        pen=pg.mkPen(color='blue', width=2), name='Local e_s_in')
                
                e_m_out_data = list(self.tdpa_data.local_e_m_out)
                if len(e_m_out_data) > 0:
                    times_array = np.array(local_times, dtype=float)
                    data_array = np.array(e_m_out_data, dtype=float)
                    valid_mask = np.isfinite(times_array) & np.isfinite(data_array)
                    if np.any(valid_mask):
                        self.energy_comparison_plot.plot(times_array[valid_mask], data_array[valid_mask], 
                                                        pen=pg.mkPen(color='red', width=2), name='Local e_m_out')
            except Exception as e:
                print(f"Error plotting local energy comparison: {e}")
        
        if len(self.tdpa_data.remote_time_stamps) > 1:
            remote_times = list(self.tdpa_data.remote_time_stamps)
            
            # Remote energy data with safe plotting
            try:
                e_m_in_data = list(self.tdpa_data.remote_e_m_in)
                if len(e_m_in_data) > 0:
                    times_array = np.array(remote_times, dtype=float)
                    data_array = np.array(e_m_in_data, dtype=float)
                    valid_mask = np.isfinite(times_array) & np.isfinite(data_array)
                    if np.any(valid_mask):
                        self.energy_comparison_plot.plot(times_array[valid_mask], data_array[valid_mask], 
                                                        pen=pg.mkPen(color='green', width=2, style=pg.QtCore.Qt.DashLine), 
                                                        name='Remote e_m_in')
                
                e_s_out_data = list(self.tdpa_data.remote_e_s_out)
                if len(e_s_out_data) > 0:
                    times_array = np.array(remote_times, dtype=float)
                    data_array = np.array(e_s_out_data, dtype=float)
                    valid_mask = np.isfinite(times_array) & np.isfinite(data_array)
                    if np.any(valid_mask):
                        self.energy_comparison_plot.plot(times_array[valid_mask], data_array[valid_mask], 
                                                        pen=pg.mkPen(color='orange', width=2, style=pg.QtCore.Qt.DashLine), 
                                                        name='Remote e_s_out')
            except Exception as e:
                print(f"Error plotting remote energy comparison: {e}")
        
        # VM comparison - use safe plotting for each axis
        vm_plots_data = [
            (self.vm_x_comparison_plot, self.tdpa_data.local_vm_x, self.tdpa_data.remote_vm_x, 'X'),
            (self.vm_y_comparison_plot, self.tdpa_data.local_vm_y, self.tdpa_data.remote_vm_y, 'Y'),
            (self.vm_z_comparison_plot, self.tdpa_data.local_vm_z, self.tdpa_data.remote_vm_z, 'Z')
        ]
        
        for plot, local_data, remote_data, axis in vm_plots_data:
            plot.clear()
            
            try:
                # Local VM data
                if len(self.tdpa_data.local_time_stamps) > 1:
                    local_times = list(self.tdpa_data.local_time_stamps)
                    local_vm_data = list(local_data)
                    if len(local_vm_data) > 0:
                        times_array = np.array(local_times, dtype=float)
                        data_array = np.array(local_vm_data, dtype=float)
                        valid_mask = np.isfinite(times_array) & np.isfinite(data_array)
                        if np.any(valid_mask):
                            plot.plot(times_array[valid_mask], data_array[valid_mask], 
                                     pen=pg.mkPen(color='blue', width=2), name=f'Local VM_{axis}')
                
                # Remote VM data
                if len(self.tdpa_data.remote_time_stamps) > 1:
                    remote_times = list(self.tdpa_data.remote_time_stamps)
                    remote_vm_data = list(remote_data)
                    if len(remote_vm_data) > 0:
                        times_array = np.array(remote_times, dtype=float)
                        data_array = np.array(remote_vm_data, dtype=float)
                        valid_mask = np.isfinite(times_array) & np.isfinite(data_array)
                        if np.any(valid_mask):
                            plot.plot(times_array[valid_mask], data_array[valid_mask], 
                                     pen=pg.mkPen(color='red', width=2, style=pg.QtCore.Qt.DashLine), 
                                     name=f'Remote VM_{axis}')
            except Exception as e:
                print(f"Error plotting VM {axis} comparison: {e}")
    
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
    tdpa_data = TDPACustomVisualizerData()
    
    # Create ROS2 node
    ros_node = TDPACustomVisualizerNode(tdpa_data)
    
    # Create Qt widget
    widget = TDPACustomVisualizerWidget(tdpa_data, ros_node)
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
