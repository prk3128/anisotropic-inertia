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


class EnergyData:
    """Class to store and manage energy calculation data"""
    def __init__(self, max_points=100000):  # Increased to prevent data loss
        self.max_points = max_points
        self.reset()
    
    def reset(self):
        """Reset all data arrays"""
        self.time_stamps = deque(maxlen=self.max_points)
        
        # Local to Remote data (VM, FH, VM*FH energy)
        self.local_to_remote_vm = deque(maxlen=self.max_points)
        self.local_to_remote_fh = deque(maxlen=self.max_points)
        self.local_to_remote_energy = deque(maxlen=self.max_points)
        
        # Remote to Local data - VS*FS (VS, FS, VS*FS energy)
        self.remote_to_local_vs_fs_vs = deque(maxlen=self.max_points)
        self.remote_to_local_vs_fs_fs = deque(maxlen=self.max_points)
        self.remote_to_local_vs_fs_energy = deque(maxlen=self.max_points)
        
        # Remote to Local data - VS*FE (VS, FE, VS*FE energy)
        self.remote_to_local_vs_fe_vs = deque(maxlen=self.max_points)
        self.remote_to_local_vs_fe_fe = deque(maxlen=self.max_points)
        self.remote_to_local_vs_fe_energy = deque(maxlen=self.max_points)
        
        # Cumulative energy tracking
        self.energy_local_to_remote_cumulative = 0.0
        self.energy_remote_to_local_vs_fs_cumulative = 0.0
        self.energy_remote_to_local_vs_fe_cumulative = 0.0
        
        self.last_timestamp_local_to_remote = None
        self.last_timestamp_remote_to_local = None
    
    def add_data_point_local_to_remote(self, msg, current_time):
        """Add new data point from Local to Remote TeleopState message"""
        tdpa = msg.tdpa
        
        # Use ROS timestamp from header and make it relative to node start time
        ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
        relative_time = ros_timestamp_sec - current_time  # current_time is node start time
        
        # Calculate VM magnitude (linear velocity magnitude)
        vm_magnitude = np.sqrt(tdpa.vm.linear.x**2 + tdpa.vm.linear.y**2 + tdpa.vm.linear.z**2)
        
        # Calculate FH magnitude (force magnitude)
        fh_magnitude = np.sqrt(tdpa.fh.force.x**2 + tdpa.fh.force.y**2 + tdpa.fh.force.z**2)
        
        # Calculate power (VM dot FH)
        vm_fh_power = (tdpa.vm.linear.x * tdpa.fh.force.x + 
                      tdpa.vm.linear.y * tdpa.fh.force.y + 
                      tdpa.vm.linear.z * tdpa.fh.force.z)
        
        dt = 0.001  # Default small time step for first measurement
        
        # Update cumulative energy
        self.energy_local_to_remote_cumulative += vm_fh_power * dt
        
        # Store data with relative time
        self.time_stamps.append(relative_time)
        self.local_to_remote_vm.append(vm_magnitude)
        self.local_to_remote_fh.append(fh_magnitude)
        self.local_to_remote_energy.append(self.energy_local_to_remote_cumulative)
        
        self.last_timestamp_local_to_remote = ros_timestamp_sec
    
    def add_data_point_remote_to_local(self, msg, current_time):
        """Add new data point from Remote to Local TeleopState message"""
        tdpa = msg.tdpa
        
        # Use ROS timestamp from header and make it relative to node start time
        ros_timestamp_sec = tdpa.header.stamp.sec + tdpa.header.stamp.nanosec / 1e9
        relative_time = ros_timestamp_sec - current_time  # current_time is node start time

        # Calculate VS magnitude (linear velocity magnitude)
        vs_magnitude = np.sqrt(tdpa.vs.linear.x**2 + tdpa.vs.linear.y**2 + tdpa.vs.linear.z**2)
        
        # Calculate FS magnitude (force magnitude)
        fs_magnitude = np.sqrt(tdpa.fs.force.x**2 + tdpa.fs.force.y**2 + tdpa.fs.force.z**2)
        
        # Calculate FE magnitude (force magnitude)
        fe_magnitude = np.sqrt(tdpa.fe.force.x**2 + tdpa.fe.force.y**2 + tdpa.fe.force.z**2)
        
        # Calculate power (VS dot FS, VS dot FE)
        vs_fs_power = (tdpa.vs.linear.x * tdpa.fs.force.x + 
                      tdpa.vs.linear.y * tdpa.fs.force.y + 
                      tdpa.vs.linear.z * tdpa.fs.force.z)
        
        vs_fe_power = (tdpa.vs.linear.x * tdpa.fe.force.x + 
                      tdpa.vs.linear.y * tdpa.fe.force.y + 
                      tdpa.vs.linear.z * tdpa.fe.force.z)
        
        dt = 0.001  # Default small time step for first measurement
        
        # Update cumulative energy
        self.energy_remote_to_local_vs_fs_cumulative += vs_fs_power * dt
        self.energy_remote_to_local_vs_fe_cumulative += vs_fe_power * dt
        
        # Store data - use relative time consistently
        if len(self.time_stamps) == 0 or self.time_stamps[-1] != relative_time:
            self.time_stamps.append(relative_time)
            
        self.remote_to_local_vs_fs_vs.append(vs_magnitude)
        self.remote_to_local_vs_fs_fs.append(fs_magnitude)
        self.remote_to_local_vs_fs_energy.append(self.energy_remote_to_local_vs_fs_cumulative)
        
        self.remote_to_local_vs_fe_vs.append(vs_magnitude)
        self.remote_to_local_vs_fe_fe.append(fe_magnitude)
        self.remote_to_local_vs_fe_energy.append(self.energy_remote_to_local_vs_fe_cumulative)
        
        self.last_timestamp_remote_to_local = ros_timestamp_sec


class EnergyVisualizerNode(Node):
    """ROS2 Node for subscribing to TeleopState messages and calculating energy"""
    def __init__(self, energy_data):
        super().__init__('energy_visualizer_node')
        
        self.energy_data = energy_data
        self.start_time = self.get_clock().now()
        self.start_time_sec = self.start_time.nanoseconds * 1e-9  # Convert to seconds for X-axis
        
        # QoS profile for reliable communication
        qos = QoSPresetProfiles.SENSOR_DATA.value
        
        # Create subscriptions for both topics
        self.subscription_local_to_remote = self.create_subscription(
            TeleopState,
            "/rightarm/Teleop_LocalToRemote",
            self.teleop_callback_local_to_remote,
            qos
        )
        
        self.subscription_remote_to_local = self.create_subscription(
            TeleopState,
            "/rightarm/Teleop_RemoteToLocal",
            self.teleop_callback_remote_to_local,
            qos
        )
        
        self.get_logger().info('Energy Visualizer Node started with dual subscriptions')
    
    def teleop_callback_local_to_remote(self, msg):
        """Callback function for Local to Remote TeleopState messages"""
        # Use node start time as X-axis reference
        current_time_sec = self.start_time_sec
        
        # Add data point to energy data
        self.energy_data.add_data_point_local_to_remote(msg, current_time_sec)
    
    def teleop_callback_remote_to_local(self, msg):
        """Callback function for Remote to Local TeleopState messages"""
        # Use node start time as X-axis reference
        current_time_sec = self.start_time_sec
        
        # Add data point to energy data
        self.energy_data.add_data_point_remote_to_local(msg, current_time_sec)


class EnergyVisualizerWidget(QMainWindow):
    """Main Qt widget for energy visualization"""
    
    def __init__(self, energy_data, ros_node):
        super().__init__()
        
        self.energy_data = energy_data
        self.ros_node = ros_node
        
        self.setWindowTitle("Real-time Energy Visualizer")
        self.setGeometry(100, 100, 1400, 1200)
        
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Control panel
        control_layout = QHBoxLayout()
        
        # Info label
        info_label = QLabel("Dual Topic Subscription: LocalToRemote & RemoteToLocal")
        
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
        """Create pyqtgraph plot widgets - 3 rows with 3 plots each"""
        
        # Row 1: Local to Remote (VM, FH, VM*FH Energy)
        row1_layout = QHBoxLayout()
        
        # VM plot
        self.vm_plot = pg.PlotWidget(title="Local to Remote - VM Magnitude")
        self.vm_plot.setLabel('left', 'Velocity (m/s)')
        self.vm_plot.setLabel('bottom', 'Time (s)')
        self.vm_plot.setBackground('w')
        self.vm_plot.showGrid(x=True, y=True)
        
        # FH plot  
        self.fh_plot = pg.PlotWidget(title="Local to Remote - FH Magnitude")
        self.fh_plot.setLabel('left', 'Force (N)')
        self.fh_plot.setLabel('bottom', 'Time (s)')
        self.fh_plot.setBackground('w')
        self.fh_plot.showGrid(x=True, y=True)
        
        # VM*FH Energy plot
        self.vm_fh_energy_plot = pg.PlotWidget(title="Local to Remote - VM*FH Energy")
        self.vm_fh_energy_plot.setLabel('left', 'Energy (J)')
        self.vm_fh_energy_plot.setLabel('bottom', 'Time (s)')
        self.vm_fh_energy_plot.setBackground('w')
        self.vm_fh_energy_plot.showGrid(x=True, y=True)
        
        row1_layout.addWidget(self.vm_plot)
        row1_layout.addWidget(self.fh_plot)
        row1_layout.addWidget(self.vm_fh_energy_plot)
        
        # Row 2: Remote to Local - VS*FS (VS, FS, VS*FS Energy)
        row2_layout = QHBoxLayout()
        
        # VS plot (for FS)
        self.vs_fs_plot = pg.PlotWidget(title="Remote to Local - VS Magnitude (for FS)")
        self.vs_fs_plot.setLabel('left', 'Velocity (m/s)')
        self.vs_fs_plot.setLabel('bottom', 'Time (s)')
        self.vs_fs_plot.setBackground('w')
        self.vs_fs_plot.showGrid(x=True, y=True)
        
        # FS plot
        self.fs_plot = pg.PlotWidget(title="Remote to Local - FS Magnitude")
        self.fs_plot.setLabel('left', 'Force (N)')
        self.fs_plot.setLabel('bottom', 'Time (s)')
        self.fs_plot.setBackground('w')
        self.fs_plot.showGrid(x=True, y=True)
        
        # VS*FS Energy plot
        self.vs_fs_energy_plot = pg.PlotWidget(title="Remote to Local - VS*FS Energy")
        self.vs_fs_energy_plot.setLabel('left', 'Energy (J)')
        self.vs_fs_energy_plot.setLabel('bottom', 'Time (s)')
        self.vs_fs_energy_plot.setBackground('w')
        self.vs_fs_energy_plot.showGrid(x=True, y=True)
        
        row2_layout.addWidget(self.vs_fs_plot)
        row2_layout.addWidget(self.fs_plot)
        row2_layout.addWidget(self.vs_fs_energy_plot)
        
        # Row 3: Remote to Local - VS*FE (VS, FE, VS*FE Energy)
        row3_layout = QHBoxLayout()
        
        # VS plot (for FE)
        self.vs_fe_plot = pg.PlotWidget(title="Remote to Local - VS Magnitude (for FE)")
        self.vs_fe_plot.setLabel('left', 'Velocity (m/s)')
        self.vs_fe_plot.setLabel('bottom', 'Time (s)')
        self.vs_fe_plot.setBackground('w')
        self.vs_fe_plot.showGrid(x=True, y=True)
        
        # FE plot
        self.fe_plot = pg.PlotWidget(title="Remote to Local - FE Magnitude")
        self.fe_plot.setLabel('left', 'Force (N)')
        self.fe_plot.setLabel('bottom', 'Time (s)')
        self.fe_plot.setBackground('w')
        self.fe_plot.showGrid(x=True, y=True)
        
        # VS*FE Energy plot
        self.vs_fe_energy_plot = pg.PlotWidget(title="Remote to Local - VS*FE Energy")
        self.vs_fe_energy_plot.setLabel('left', 'Energy (J)')
        self.vs_fe_energy_plot.setLabel('bottom', 'Time (s)')
        self.vs_fe_energy_plot.setBackground('w')
        self.vs_fe_energy_plot.showGrid(x=True, y=True)
        
        row3_layout.addWidget(self.vs_fe_plot)
        row3_layout.addWidget(self.fe_plot)
        row3_layout.addWidget(self.vs_fe_energy_plot)
        
        # Add all rows to main layout
        layout.addLayout(row1_layout)
        layout.addLayout(row2_layout)
        layout.addLayout(row3_layout)
        
        # Create a list of all plots for X-axis synchronization
        self.all_plots = [
            self.vm_plot, self.fh_plot, self.vm_fh_energy_plot,
            self.vs_fs_plot, self.fs_plot, self.vs_fs_energy_plot,
            self.vs_fe_plot, self.fe_plot, self.vs_fe_energy_plot
        ]
        
        # Synchronize X-axis across all plots
        for i, plot in enumerate(self.all_plots):
            if i > 0:  # Link all plots to the first plot's X-axis
                plot.setXLink(self.all_plots[0])
        
        # Initialize plot curves
        self.vm_curve = self.vm_plot.plot(pen='r', width=2)
        self.fh_curve = self.fh_plot.plot(pen='g', width=2)
        self.vm_fh_energy_curve = self.vm_fh_energy_plot.plot(pen='b', width=2)
        
        self.vs_fs_curve = self.vs_fs_plot.plot(pen='r', width=2)
        self.fs_curve = self.fs_plot.plot(pen='g', width=2)
        self.vs_fs_energy_curve = self.vs_fs_energy_plot.plot(pen='b', width=2)
        
        self.vs_fe_curve = self.vs_fe_plot.plot(pen='r', width=2)
        self.fe_curve = self.fe_plot.plot(pen='orange', width=2)
        self.vs_fe_energy_curve = self.vs_fe_energy_plot.plot(pen='purple', width=2)
    
    def update_plots(self):
        """Update plot data"""
        if len(self.energy_data.time_stamps) < 2:
            return
        
        try:
            # Convert deques to arrays with consistent length for time
            data_length = len(self.energy_data.time_stamps)
            time_array = np.array(list(self.energy_data.time_stamps)[:data_length])
            
            if data_length < 1:
                return
            
            # Update Local to Remote plots
            if len(self.energy_data.local_to_remote_vm) > 0:
                local_data_length = min(data_length, len(self.energy_data.local_to_remote_vm))
                local_time = time_array[:local_data_length]
                
                vm_data = np.array(list(self.energy_data.local_to_remote_vm)[:local_data_length])
                fh_data = np.array(list(self.energy_data.local_to_remote_fh)[:local_data_length])
                vm_fh_energy = np.array(list(self.energy_data.local_to_remote_energy)[:local_data_length])
                
                self.vm_curve.setData(local_time, vm_data)
                self.fh_curve.setData(local_time, fh_data)
                self.vm_fh_energy_curve.setData(local_time, vm_fh_energy)
            
            # Update Remote to Local VS*FS plots
            if len(self.energy_data.remote_to_local_vs_fs_vs) > 0:
                remote_fs_data_length = min(data_length, len(self.energy_data.remote_to_local_vs_fs_vs))
                remote_fs_time = time_array[:remote_fs_data_length]
                
                vs_fs_data = np.array(list(self.energy_data.remote_to_local_vs_fs_vs)[:remote_fs_data_length])
                fs_data = np.array(list(self.energy_data.remote_to_local_vs_fs_fs)[:remote_fs_data_length])
                vs_fs_energy = np.array(list(self.energy_data.remote_to_local_vs_fs_energy)[:remote_fs_data_length])
                
                self.vs_fs_curve.setData(remote_fs_time, vs_fs_data)
                self.fs_curve.setData(remote_fs_time, fs_data)
                self.vs_fs_energy_curve.setData(remote_fs_time, vs_fs_energy)
            
            # Update Remote to Local VS*FE plots
            if len(self.energy_data.remote_to_local_vs_fe_vs) > 0:
                remote_fe_data_length = min(data_length, len(self.energy_data.remote_to_local_vs_fe_vs))
                remote_fe_time = time_array[:remote_fe_data_length]
                
                vs_fe_data = np.array(list(self.energy_data.remote_to_local_vs_fe_vs)[:remote_fe_data_length])
                fe_data = np.array(list(self.energy_data.remote_to_local_vs_fe_fe)[:remote_fe_data_length])
                vs_fe_energy = np.array(list(self.energy_data.remote_to_local_vs_fe_energy)[:remote_fe_data_length])
                
                self.vs_fe_curve.setData(remote_fe_time, vs_fe_data)
                self.fe_curve.setData(remote_fe_time, fe_data)
                self.vs_fe_energy_curve.setData(remote_fe_time, vs_fe_energy)
            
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
    energy_data = EnergyData(max_points=100000)  # Increased from 20000 to 100000 for longer time axis
    
    # Create ROS2 node
    ros_node = EnergyVisualizerNode(energy_data)
    
    # Create and start ROS spinning thread
    ros_thread = ROSSpinThread(ros_node)
    ros_thread.start()
    
    # Create and show Qt widget
    widget = EnergyVisualizerWidget(energy_data, ros_node)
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
