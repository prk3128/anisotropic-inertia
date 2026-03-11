#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSPresetProfiles
import sys
import numpy as np
from collections import deque
from datetime import datetime
import threading

# Qt imports
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QWidget, QLabel, QComboBox, QPushButton
from PyQt5.QtCore import QTimer, pyqtSignal, QObject
import pyqtgraph as pg

# ROS2 message imports
from iris_teleop.msg import TeleopState


class EnergyOnlyData:
    """Class to store and manage energy-only calculation data with positive/negative separation"""
    def __init__(self, max_points=100000):
        self.max_points = max_points
        self.reset()
    
    def reset(self):
        """Reset all data arrays"""
        self.time_stamps = deque(maxlen=self.max_points)
        
        # VM*FH Energy (Local to Remote)
        self.vm_fh_total_energy = deque(maxlen=self.max_points)
        self.vm_fh_positive_energy = deque(maxlen=self.max_points)
        self.vm_fh_negative_energy = deque(maxlen=self.max_points)
        
        # FE*VM Energy (Remote to Local) - changed from VS*FS and VS*FE
        self.fe_vm_total_energy = deque(maxlen=self.max_points)
        self.fe_vm_positive_energy = deque(maxlen=self.max_points)
        self.fe_vm_negative_energy = deque(maxlen=self.max_points)
        
        # Cumulative energy tracking
        self.vm_fh_total_cumulative = 0.0
        self.vm_fh_positive_cumulative = 0.0
        self.vm_fh_negative_cumulative = 0.0
        
        self.fe_vm_total_cumulative = 0.0
        self.fe_vm_positive_cumulative = 0.0
        self.fe_vm_negative_cumulative = 0.0
    
    def add_data_point_local_to_remote(self, msg, current_time):
        """Add new data point from Local to Remote TeleopState message"""
        tdpa = msg.tdpa
        
        # Use ROS timestamp from header and make it relative to node start time
        ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
        relative_time = ros_timestamp_sec - current_time
        
        # Calculate power (VM dot FH)
        vm_fh_power = (tdpa.vm.linear.x * tdpa.fh.force.x + 
                      tdpa.vm.linear.y * tdpa.fh.force.y + 
                      tdpa.vm.linear.z * tdpa.fh.force.z)
        
        dt = 0.001  # Default small time step
        energy_delta = vm_fh_power * dt
        
        # Update cumulative energies
        self.vm_fh_total_cumulative += energy_delta
        
        if energy_delta > 0:
            self.vm_fh_positive_cumulative += energy_delta
        else:
            self.vm_fh_negative_cumulative += energy_delta
        
        # Store data
        self.time_stamps.append(relative_time)
        self.vm_fh_total_energy.append(self.vm_fh_total_cumulative)
        self.vm_fh_positive_energy.append(self.vm_fh_positive_cumulative)
        self.vm_fh_negative_energy.append(self.vm_fh_negative_cumulative)
    
    def add_data_point_remote_to_local(self, msg, current_time):
        """Add new data point from Remote to Local TeleopState message - using FE*VM"""
        tdpa = msg.tdpa
        
        # Use ROS timestamp from header and make it relative to node start time
        ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
        relative_time = ros_timestamp_sec - current_time

        # Calculate power (FE dot VM) - Remote to Local uses VM from tdpa and FE from tdpa.fe
        fe_vm_power = (tdpa.fe.force.x * tdpa.vm.linear.x + 
                      tdpa.fe.force.y * tdpa.vm.linear.y + 
                      tdpa.fe.force.z * tdpa.vm.linear.z)
        
        dt = 0.001  # Default small time step
        fe_vm_energy_delta = fe_vm_power * dt
        
        # Update FE*VM cumulative energies
        self.fe_vm_total_cumulative += fe_vm_energy_delta
        if fe_vm_energy_delta > 0:
            self.fe_vm_positive_cumulative += fe_vm_energy_delta
        else:
            self.fe_vm_negative_cumulative += fe_vm_energy_delta
        
        # Store data - ensure timestamps are consistent
        if len(self.time_stamps) == 0 or self.time_stamps[-1] != relative_time:
            self.time_stamps.append(relative_time)
        
        # Store FE*VM energy data
        self.fe_vm_total_energy.append(self.fe_vm_total_cumulative)
        self.fe_vm_positive_energy.append(self.fe_vm_positive_cumulative)
        self.fe_vm_negative_energy.append(self.fe_vm_negative_cumulative)


class EnergyOnlyVisualizerNode(Node):
    """ROS2 Node for subscribing to TeleopState messages and calculating energy only"""
    def __init__(self, energy_data):
        super().__init__('energy_only_visualizer_node')
        
        self.energy_data = energy_data
        self.start_time = self.get_clock().now()
        self.start_time_sec = self.start_time.nanoseconds * 1e-9
        
        # QoS profile for reliable communication
        qos = QoSPresetProfiles.SENSOR_DATA.value
        
        # Create subscriptions for both topics
        self.subscription_local_to_remote = self.create_subscription(
            TeleopState,
            "/rightarm/Teleop_RemoteDesired",
            self.teleop_callback_local_to_remote,
            qos
        )
        
        self.subscription_remote_to_local = self.create_subscription(
            TeleopState,
            "/rightarm/Teleop_LocalDesired",
            self.teleop_callback_remote_to_local,
            qos
        )
        
        self.get_logger().info('Energy Only Visualizer Node started')
    
    def teleop_callback_local_to_remote(self, msg):
        """Callback function for Local to Remote TeleopState messages"""
        current_time_sec = self.start_time_sec
        self.energy_data.add_data_point_local_to_remote(msg, current_time_sec)
    
    def teleop_callback_remote_to_local(self, msg):
        """Callback function for Remote to Local TeleopState messages"""
        current_time_sec = self.start_time_sec
        self.energy_data.add_data_point_remote_to_local(msg, current_time_sec)


class EnergyOnlyVisualizerWidget(QMainWindow):
    """Main Qt widget for energy-only visualization with 3 columns: Total, Positive, Negative"""
    
    def __init__(self, energy_data, ros_node):
        super().__init__()
        
        self.energy_data = energy_data
        self.ros_node = ros_node
        
        self.setWindowTitle("Energy Only Visualizer - VM*FH (Local→Remote) | FE*VM (Remote→Local)")
        self.setGeometry(100, 100, 1500, 800)
        
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Info label
        info_label = QLabel("VM*FH Energy (Local→Remote) | FE*VM Energy (Remote→Local)")
        info_label.setStyleSheet("font-weight: bold; font-size: 16px;")
        
        # Reset button
        reset_button = QPushButton("Reset Data")
        reset_button.clicked.connect(self.reset_data)
        
        control_layout.addWidget(info_label)
        control_layout.addWidget(reset_button)
        control_layout.addStretch()
        
        layout.addLayout(control_layout)
        
        # Create plot widgets
        self.create_plots(layout)
        
        # Timer for updating plots
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plots)
        self.timer.start(100)  # Update every 100ms
    
    def create_plots(self, layout):
        """Create energy-only plots - 2 rows (VM*FH, FE*VM) x 3 columns (Total, Positive, Negative)"""
        
        # Column headers
        header_layout = QHBoxLayout()
        total_label = QLabel("Total Energy")
        positive_label = QLabel("Positive Energy Only")
        negative_label = QLabel("Negative Energy Only")
        
        total_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        positive_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        negative_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        
        header_layout.addWidget(total_label)
        header_layout.addWidget(positive_label)
        header_layout.addWidget(negative_label)
        layout.addLayout(header_layout)
        
        # Row 1: VM*FH Energy (Local to Remote)
        row1_layout = QHBoxLayout()
        
        # VM*FH Total Energy
        self.vm_fh_total_plot = pg.PlotWidget(title="VM*FH - Total Energy (Local→Remote)")
        self.vm_fh_total_plot.setLabel('left', 'Energy (J)')
        self.vm_fh_total_plot.setLabel('bottom', 'Time (s)')
        self.vm_fh_total_plot.setBackground('w')
        self.vm_fh_total_plot.showGrid(x=True, y=True)
        
        # VM*FH Positive Energy
        self.vm_fh_positive_plot = pg.PlotWidget(title="VM*FH - Positive Energy (Local→Remote)")
        self.vm_fh_positive_plot.setLabel('left', 'Energy (J)')
        self.vm_fh_positive_plot.setLabel('bottom', 'Time (s)')
        self.vm_fh_positive_plot.setBackground('w')
        self.vm_fh_positive_plot.showGrid(x=True, y=True)
        
        # VM*FH Negative Energy
        self.vm_fh_negative_plot = pg.PlotWidget(title="VM*FH - Negative Energy (Local→Remote)")
        self.vm_fh_negative_plot.setLabel('left', 'Energy (J)')
        self.vm_fh_negative_plot.setLabel('bottom', 'Time (s)')
        self.vm_fh_negative_plot.setBackground('w')
        self.vm_fh_negative_plot.showGrid(x=True, y=True)
        
        row1_layout.addWidget(self.vm_fh_total_plot)
        row1_layout.addWidget(self.vm_fh_positive_plot)
        row1_layout.addWidget(self.vm_fh_negative_plot)
        
        # Row 2: FE*VM Energy (Remote to Local)
        row2_layout = QHBoxLayout()
        
        # FE*VM Total Energy
        self.fe_vm_total_plot = pg.PlotWidget(title="FE*VM - Total Energy (Remote→Local)")
        self.fe_vm_total_plot.setLabel('left', 'Energy (J)')
        self.fe_vm_total_plot.setLabel('bottom', 'Time (s)')
        self.fe_vm_total_plot.setBackground('w')
        self.fe_vm_total_plot.showGrid(x=True, y=True)
        
        # FE*VM Positive Energy
        self.fe_vm_positive_plot = pg.PlotWidget(title="FE*VM - Positive Energy (Remote→Local)")
        self.fe_vm_positive_plot.setLabel('left', 'Energy (J)')
        self.fe_vm_positive_plot.setLabel('bottom', 'Time (s)')
        self.fe_vm_positive_plot.setBackground('w')
        self.fe_vm_positive_plot.showGrid(x=True, y=True)
        
        # FE*VM Negative Energy
        self.fe_vm_negative_plot = pg.PlotWidget(title="FE*VM - Negative Energy (Remote→Local)")
        self.fe_vm_negative_plot.setLabel('left', 'Energy (J)')
        self.fe_vm_negative_plot.setLabel('bottom', 'Time (s)')
        self.fe_vm_negative_plot.setBackground('w')
        self.fe_vm_negative_plot.showGrid(x=True, y=True)
        
        row2_layout.addWidget(self.fe_vm_total_plot)
        row2_layout.addWidget(self.fe_vm_positive_plot)
        row2_layout.addWidget(self.fe_vm_negative_plot)
        
        # Add all rows to main layout
        layout.addLayout(row1_layout)
        layout.addLayout(row2_layout)
        
        # Create a list of all plots for X-axis synchronization
        self.all_plots = [
            self.vm_fh_total_plot, self.vm_fh_positive_plot, self.vm_fh_negative_plot,
            self.fe_vm_total_plot, self.fe_vm_positive_plot, self.fe_vm_negative_plot
        ]
        
        # Synchronize X-axis across all plots
        for i, plot in enumerate(self.all_plots):
            if i > 0:  # Link all plots to the first plot's X-axis
                plot.setXLink(self.all_plots[0])
        
        # Initialize plot curves
        # VM*FH curves
        self.vm_fh_total_curve = self.vm_fh_total_plot.plot(pen='b', width=2)
        self.vm_fh_positive_curve = self.vm_fh_positive_plot.plot(pen='g', width=2)
        self.vm_fh_negative_curve = self.vm_fh_negative_plot.plot(pen='r', width=2)
        
        # FE*VM curves
        self.fe_vm_total_curve = self.fe_vm_total_plot.plot(pen='b', width=2)
        self.fe_vm_positive_curve = self.fe_vm_positive_plot.plot(pen='g', width=2)
        self.fe_vm_negative_curve = self.fe_vm_negative_plot.plot(pen='r', width=2)
    
    def update_plots(self):
        """Update plot data"""
        if len(self.energy_data.time_stamps) < 2:
            return
        
        try:
            # Convert deques to arrays
            data_length = len(self.energy_data.time_stamps)
            time_array = np.array(list(self.energy_data.time_stamps)[:data_length])
            
            if data_length < 1:
                return
            
            # Update VM*FH plots
            if len(self.energy_data.vm_fh_total_energy) > 0:
                vm_fh_length = min(data_length, len(self.energy_data.vm_fh_total_energy))
                vm_fh_time = time_array[:vm_fh_length]
                
                vm_fh_total = np.array(list(self.energy_data.vm_fh_total_energy)[:vm_fh_length])
                vm_fh_positive = np.array(list(self.energy_data.vm_fh_positive_energy)[:vm_fh_length])
                vm_fh_negative = np.array(list(self.energy_data.vm_fh_negative_energy)[:vm_fh_length])
                
                self.vm_fh_total_curve.setData(vm_fh_time, vm_fh_total)
                self.vm_fh_positive_curve.setData(vm_fh_time, vm_fh_positive)
                self.vm_fh_negative_curve.setData(vm_fh_time, vm_fh_negative)
            
            # Update FE*VM plots
            if len(self.energy_data.fe_vm_total_energy) > 0:
                fe_vm_length = min(data_length, len(self.energy_data.fe_vm_total_energy))
                fe_vm_time = time_array[:fe_vm_length]
                
                fe_vm_total = np.array(list(self.energy_data.fe_vm_total_energy)[:fe_vm_length])
                fe_vm_positive = np.array(list(self.energy_data.fe_vm_positive_energy)[:fe_vm_length])
                fe_vm_negative = np.array(list(self.energy_data.fe_vm_negative_energy)[:fe_vm_length])
                
                self.fe_vm_total_curve.setData(fe_vm_time, fe_vm_total)
                self.fe_vm_positive_curve.setData(fe_vm_time, fe_vm_positive)
                self.fe_vm_negative_curve.setData(fe_vm_time, fe_vm_negative)
            
        except Exception as e:
            # Silently skip update if there's a race condition
            pass
    
    def reset_data(self):
        """Reset all energy data"""
        self.energy_data.reset()
    
    def closeEvent(self, event):
        """Handle window close event"""
        self.timer.stop()
        event.accept()


class ROSSpinThread(threading.Thread):
    """Thread for spinning ROS2 node"""
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.daemon = True
    
    def run(self):
        rclpy.spin(self.node)


def main():
    # Initialize ROS2
    rclpy.init()
    
    # Initialize Qt Application
    app = QApplication(sys.argv)
    
    # Create energy data storage
    energy_data = EnergyOnlyData(max_points=100000)
    
    # Create ROS2 node
    ros_node = EnergyOnlyVisualizerNode(energy_data)
    
    # Create and start ROS spinning thread
    ros_thread = ROSSpinThread(ros_node)
    ros_thread.start()
    
    # Create and show Qt widget
    widget = EnergyOnlyVisualizerWidget(energy_data, ros_node)
    widget.show()
    
    try:
        # Run Qt application
        sys.exit(app.exec_())
    finally:
        # Cleanup
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
