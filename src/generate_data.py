"""
Generate Synthetic CNC Machining Energy Consumption Dataset

This script creates a realistic dataset simulating CNC machine operations
with energy consumption patterns based on actual machining physics.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_cnc_dataset(n_samples=5000, random_seed=42):
    """
    Generate synthetic CNC machining data with realistic energy patterns.
    
    Energy consumption in CNC machining depends on:
    - Spindle speed (RPM)
    - Feed rate (mm/min)
    - Depth of cut (mm)
    - Material hardness
    - Tool wear level
    - Machine idle/cutting state
    
    Args:
        n_samples: Number of operation records to generate
        random_seed: Random seed for reproducibility
        
    Returns:
        DataFrame with CNC operation parameters and energy consumption
    """
    np.random.seed(random_seed)
    
    # Generate timestamps (operations over 2 months)
    start_date = datetime(2024, 1, 1, 8, 0, 0)
    timestamps = [start_date + timedelta(minutes=np.random.randint(0, 60*24*60)) 
                  for _ in range(n_samples)]
    timestamps.sort()
    
    # Machine parameters
    machine_ids = np.random.choice(['CNC_001', 'CNC_002', 'CNC_003'], n_samples)
    
    # Operational parameters
    spindle_speed = np.random.uniform(500, 8000, n_samples)  # RPM
    feed_rate = np.random.uniform(50, 1500, n_samples)  # mm/min
    depth_of_cut = np.random.uniform(0.5, 5.0, n_samples)  # mm
    
    # Material properties (affects cutting force and energy)
    materials = np.random.choice(['Aluminum', 'Steel', 'Stainless_Steel', 'Titanium'], 
                                 n_samples, p=[0.4, 0.3, 0.2, 0.1])
    material_hardness = {
        'Aluminum': 1.0,
        'Steel': 1.5,
        'Stainless_Steel': 2.0,
        'Titanium': 2.5
    }
    hardness_factor = np.array([material_hardness[m] for m in materials])
    
    # Tool condition (degrades over time, affects efficiency)
    tool_wear = np.random.uniform(0, 100, n_samples)  # 0-100% wear
    
    # Operation type
    operation_types = np.random.choice(['Cutting', 'Idle', 'Rapid_Movement'], 
                                       n_samples, p=[0.6, 0.25, 0.15])
    
    # Coolant usage (affects power consumption)
    coolant_flow = np.random.uniform(0, 10, n_samples)  # liters/min
    
    # Time of day for electricity pricing consideration
    hours = np.array([ts.hour for ts in timestamps])
    is_peak_hour = ((hours >= 9) & (hours <= 17)).astype(int)
    
    # Calculate energy consumption (kWh) based on physics-based model
    # Base power consumption
    base_power = 2.0  # kW for machine electronics and standby
    
    # Spindle power: proportional to speed and torque
    spindle_power = (spindle_speed / 1000) * 0.5
    
    # Cutting power: material removal rate × specific cutting energy
    material_removal_rate = feed_rate * depth_of_cut * spindle_speed / 1000
    cutting_power = material_removal_rate * hardness_factor * 0.001
    
    # Tool wear increases energy consumption (inefficiency)
    wear_penalty = 1 + (tool_wear / 100) * 0.3
    
    # Coolant pump power
    coolant_power = coolant_flow * 0.1
    
    # Total power based on operation type
    total_power = np.zeros(n_samples)
    
    for i in range(n_samples):
        if operation_types[i] == 'Cutting':
            total_power[i] = (base_power + spindle_power[i] + 
                            cutting_power[i] * wear_penalty[i] + coolant_power[i])
        elif operation_types[i] == 'Idle':
            total_power[i] = base_power * 0.3
        else:  # Rapid movement
            total_power[i] = base_power + spindle_power[i] * 0.5
    
    # Operation duration (minutes) - varies by operation type
    duration = np.zeros(n_samples)
    duration[operation_types == 'Cutting'] = np.random.uniform(5, 45, 
                                            (operation_types == 'Cutting').sum())
    duration[operation_types == 'Idle'] = np.random.uniform(1, 10, 
                                            (operation_types == 'Idle').sum())
    duration[operation_types == 'Rapid_Movement'] = np.random.uniform(0.5, 3, 
                                            (operation_types == 'Rapid_Movement').sum())
    
    # Energy consumption (kWh) = Power (kW) × Time (hours)
    energy_consumption = total_power * (duration / 60)
    
    # Add some realistic noise (sensor uncertainty, environmental factors)
    noise = np.random.normal(0, 0.05, n_samples)
    energy_consumption = np.maximum(0, energy_consumption * (1 + noise))
    
    # Ambient temperature affects cooling requirements
    ambient_temp = np.random.uniform(18, 28, n_samples)
    temp_factor = (ambient_temp - 20) * 0.01
    energy_consumption *= (1 + temp_factor)
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'machine_id': machine_ids,
        'operation_type': operation_types,
        'spindle_speed_rpm': spindle_speed,
        'feed_rate_mm_min': feed_rate,
        'depth_of_cut_mm': depth_of_cut,
        'material_type': materials,
        'material_hardness_factor': hardness_factor,
        'tool_wear_percent': tool_wear,
        'coolant_flow_lpm': coolant_flow,
        'ambient_temp_celsius': ambient_temp,
        'duration_minutes': duration,
        'is_peak_hour': is_peak_hour,
        'energy_consumption_kwh': energy_consumption
    })
    
    # Add derived features
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['material_removal_rate'] = (df['feed_rate_mm_min'] * 
                                   df['depth_of_cut_mm'] * 
                                   df['spindle_speed_rpm'] / 1000)
    
    return df


if __name__ == "__main__":
    import os
    # Generate dataset
    print("Generating CNC machining dataset...")
    df = generate_cnc_dataset(n_samples=5000)
    
    # Save to CSV
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    output_path = os.path.join(project_dir, 'data', 'cnc_energy_data.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nBasic statistics:")
    print(df.describe())
    print(f"\nSaved to: {output_path}")
