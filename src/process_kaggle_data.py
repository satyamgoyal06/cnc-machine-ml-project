"""
Process Kaggle CNC Mill Tool Wear Dataset for Energy Optimization
==================================================================
This script transforms the real-world CNC machining data from the
University of Michigan SMART Lab into a format suitable for energy
consumption prediction and schedule optimization.

Dataset: https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def load_experiment_data(data_dir):
    """Load all experiment CSV files and the train metadata."""
    
    # Load train.csv for experiment metadata
    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    
    experiments = []
    for i in range(1, 19):  # 18 experiments
        exp_file = os.path.join(data_dir, f'experiment_{i:02d}.csv')
        if os.path.exists(exp_file):
            exp_df = pd.read_csv(exp_file)
            exp_df['experiment_id'] = i
            # Get metadata for this experiment
            exp_meta = train_df[train_df['No'] == i].iloc[0] if len(train_df[train_df['No'] == i]) > 0 else None
            if exp_meta is not None:
                exp_df['material'] = exp_meta['material']
                exp_df['feedrate'] = exp_meta['feedrate']
                exp_df['clamp_pressure'] = exp_meta['clamp_pressure']
                exp_df['tool_condition'] = exp_meta['tool_condition']
            experiments.append(exp_df)
            print(f"Loaded experiment {i:02d}: {len(exp_df)} rows")
    
    return experiments, train_df

def calculate_energy_consumption(df):
    """
    Calculate energy consumption from power measurements.
    
    The dataset has power columns:
    - X1_OutputPower (kW) - X-axis motor
    - Y1_OutputPower (kW) - Y-axis motor  
    - S1_OutputPower (kW) - Spindle motor
    
    Energy (kWh) = Power (kW) × Time (hours)
    Sampling interval is 100ms = 0.1 seconds
    """
    
    # Get power columns (convert to absolute values as power can be negative in regenerative mode)
    power_cols = ['X1_OutputPower', 'Y1_OutputPower', 'S1_OutputPower']
    
    # Total power at each sample
    df['total_power_kw'] = 0
    for col in power_cols:
        if col in df.columns:
            df['total_power_kw'] += df[col].abs()
    
    # Time interval in hours (100ms sampling = 0.0000278 hours)
    time_interval_hours = 0.1 / 3600  # 100ms in hours
    
    # Energy at each sample (kWh)
    df['energy_kwh_sample'] = df['total_power_kw'] * time_interval_hours
    
    return df

def extract_operation_segments(df):
    """
    Extract individual machining operation segments from time series.
    
    The dataset has a 'Machining_Process' column with values like:
    - Starting, Prep, Layer 1 Up, Layer 1 Down, Layer 2 Up, etc.
    """
    
    # Group by machining process to create operation segments
    operations = []
    
    # Get unique processes
    if 'Machining_Process' not in df.columns:
        return []
    
    # Track process changes
    df['process_change'] = df['Machining_Process'] != df['Machining_Process'].shift()
    df['segment_id'] = df['process_change'].cumsum()
    
    for segment_id in df['segment_id'].unique():
        segment = df[df['segment_id'] == segment_id]
        
        if len(segment) < 5:  # Skip very short segments
            continue
            
        process_name = segment['Machining_Process'].iloc[0]
        
        # Calculate segment statistics
        operation = {
            'experiment_id': segment['experiment_id'].iloc[0],
            'process_name': process_name,
            'operation_type': classify_operation(process_name),
            'duration_samples': len(segment),
            'duration_minutes': len(segment) * 0.1 / 60,  # 100ms per sample
            
            # Power statistics
            'avg_power_kw': segment['total_power_kw'].mean(),
            'max_power_kw': segment['total_power_kw'].max(),
            'min_power_kw': segment['total_power_kw'].min(),
            
            # Energy consumption for this segment
            'energy_consumption_kwh': segment['energy_kwh_sample'].sum(),
            
            # Spindle data
            'avg_spindle_speed': segment['S1_ActualVelocity'].abs().mean() if 'S1_ActualVelocity' in segment.columns else 0,
            'avg_spindle_current': segment['S1_CurrentFeedback'].abs().mean() if 'S1_CurrentFeedback' in segment.columns else 0,
            'avg_spindle_power': segment['S1_OutputPower'].abs().mean() if 'S1_OutputPower' in segment.columns else 0,
            
            # Feed rate from metadata
            'feed_rate_mm_min': segment['feedrate'].iloc[0] * 60 if 'feedrate' in segment.columns else 0,  # Convert mm/s to mm/min
            
            # Material and tool info
            'material_type': segment['material'].iloc[0] if 'material' in segment.columns else 'wax',
            'tool_condition': segment['tool_condition'].iloc[0] if 'tool_condition' in segment.columns else 'unknown',
            
            # Axis movement stats
            'x_velocity_avg': segment['X1_ActualVelocity'].abs().mean() if 'X1_ActualVelocity' in segment.columns else 0,
            'y_velocity_avg': segment['Y1_ActualVelocity'].abs().mean() if 'Y1_ActualVelocity' in segment.columns else 0,
            'z_velocity_avg': segment['Z1_ActualVelocity'].abs().mean() if 'Z1_ActualVelocity' in segment.columns else 0,
        }
        
        operations.append(operation)
    
    return operations

def classify_operation(process_name):
    """Classify process name into operation type."""
    process_lower = str(process_name).lower()
    
    if 'layer' in process_lower:
        return 'Cutting'
    elif 'prep' in process_lower:
        return 'Rapid Movement'
    elif 'starting' in process_lower or 'end' in process_lower:
        return 'Idle'
    else:
        return 'Rapid Movement'

def create_energy_dataset(operations):
    """
    Transform operations into a dataset matching the original project format.
    
    Target columns:
    - timestamp, machine_id, operation_type
    - spindle_speed_rpm, feed_rate_mm_min, depth_of_cut_mm
    - material_type, tool_wear_percent, coolant_flow_lpm
    - ambient_temp_celsius, duration_minutes, energy_consumption_kwh
    """
    
    records = []
    
    # Starting timestamp
    base_time = datetime(2026, 1, 1, 8, 0, 0)
    current_time = base_time
    
    # Material hardness mapping (wax is soft, around 20 on Shore scale)
    material_hardness = {
        'wax': 0.2,  # Very soft material
    }
    
    # Assign to multiple machines for schedule optimization
    machines = ['CNC_001', 'CNC_002', 'CNC_003']
    
    for i, op in enumerate(operations):
        # Convert tool condition to wear percentage
        tool_wear = 10 if op['tool_condition'] == 'unworn' else 70
        
        # Estimate spindle speed from velocity data (scale up for RPM)
        spindle_speed_rpm = max(500, min(10000, op['avg_spindle_speed'] * 100))
        
        # Feed rate already in mm/min
        feed_rate = max(100, op['feed_rate_mm_min'])
        
        # Estimate depth of cut from operation type
        if op['operation_type'] == 'Cutting':
            depth_of_cut = 0.5 + random.uniform(0, 1.0)  # 0.5-1.5mm for wax
        else:
            depth_of_cut = 0.0
        
        # Assign machine
        machine_id = machines[op['experiment_id'] % 3]
        
        # Create hour of day and day of week for temporal features
        hour = current_time.hour
        day_of_week = current_time.weekday()
        is_peak = 1 if 9 <= hour <= 17 and day_of_week < 5 else 0
        
        record = {
            'timestamp': current_time.strftime('%Y-%m-%d %H:%M:%S'),
            'machine_id': machine_id,
            'operation_type': op['operation_type'],
            'spindle_speed_rpm': round(spindle_speed_rpm, 1),
            'feed_rate_mm_min': round(feed_rate, 1),
            'depth_of_cut_mm': round(depth_of_cut, 2),
            'material_type': 'Wax',  # Original dataset uses wax
            'material_hardness_factor': material_hardness.get(op['material_type'], 0.2),
            'tool_wear_percent': tool_wear,
            'coolant_flow_lpm': 2.0 if op['operation_type'] == 'Cutting' else 0.5,  # Lower for wax
            'ambient_temp_celsius': round(20 + random.uniform(-2, 5), 1),
            'duration_minutes': round(op['duration_minutes'], 2),
            'hour_of_day': hour,
            'day_of_week': day_of_week,
            'is_peak_hour': is_peak,
            'energy_consumption_kwh': max(0.001, round(op['energy_consumption_kwh'], 4)),
            
            # Additional features from real data
            'avg_power_kw': round(op['avg_power_kw'], 4),
            'max_power_kw': round(op['max_power_kw'], 4),
            'spindle_current_avg': round(op['avg_spindle_current'], 4),
            'experiment_id': op['experiment_id'],
            'process_name': op['process_name'],
        }
        
        records.append(record)
        
        # Advance time
        current_time += timedelta(minutes=op['duration_minutes'])
    
    return pd.DataFrame(records)

def add_engineered_features(df):
    """Add derived features matching the original project."""
    
    # Material removal rate (mm³/min) - key predictor
    df['material_removal_rate'] = (
        df['feed_rate_mm_min'] * 
        df['depth_of_cut_mm'] * 
        df['spindle_speed_rpm'] / 1000
    )
    
    # Power intensity
    df['power_intensity'] = (
        df['spindle_speed_rpm'] * 
        df['feed_rate_mm_min'] / 1000
    )
    
    # Wear-hardness interaction
    df['wear_hardness_interaction'] = (
        df['tool_wear_percent'] * 
        df['material_hardness_factor']
    )
    
    return df

def main():
    """Main processing pipeline."""
    
    print("=" * 60)
    print("Processing Kaggle CNC Mill Tool Wear Dataset")
    print("=" * 60)
    
    # Paths
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'kaggle_raw')
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    
    # Load all experiment data
    print("\n1. Loading experiment data...")
    experiments, train_meta = load_experiment_data(data_dir)
    print(f"   Loaded {len(experiments)} experiments")
    
    # Calculate energy for each experiment
    print("\n2. Calculating energy consumption...")
    all_operations = []
    for exp_df in experiments:
        exp_df = calculate_energy_consumption(exp_df)
        operations = extract_operation_segments(exp_df)
        all_operations.extend(operations)
    print(f"   Extracted {len(all_operations)} operation segments")
    
    # Create structured dataset
    print("\n3. Creating energy dataset...")
    energy_df = create_energy_dataset(all_operations)
    print(f"   Created dataset with {len(energy_df)} records")
    
    # Add engineered features
    print("\n4. Adding engineered features...")
    energy_df = add_engineered_features(energy_df)
    
    # Save to CSV
    output_file = os.path.join(output_dir, 'cnc_energy_data.csv')
    energy_df.to_csv(output_file, index=False)
    print(f"\n5. Saved processed data to: {output_file}")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"\nTotal records: {len(energy_df)}")
    print(f"\nColumns: {list(energy_df.columns)}")
    print(f"\nOperation Types:")
    print(energy_df['operation_type'].value_counts())
    print(f"\nEnergy Statistics:")
    print(f"  Total Energy: {energy_df['energy_consumption_kwh'].sum():.4f} kWh")
    print(f"  Mean Energy/Op: {energy_df['energy_consumption_kwh'].mean():.4f} kWh")
    print(f"  Max Energy/Op: {energy_df['energy_consumption_kwh'].max():.4f} kWh")
    print(f"\nDuration Statistics:")
    print(f"  Total Duration: {energy_df['duration_minutes'].sum():.2f} minutes")
    print(f"  Mean Duration/Op: {energy_df['duration_minutes'].mean():.2f} minutes")
    print(f"\nMachines: {energy_df['machine_id'].unique()}")
    print(f"Experiments: {energy_df['experiment_id'].unique()}")
    
    return energy_df

if __name__ == '__main__':
    df = main()
