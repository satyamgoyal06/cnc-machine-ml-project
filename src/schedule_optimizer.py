"""
Production Schedule Optimizer

This module uses the trained energy prediction model to optimize
CNC production schedules for minimal energy consumption while
meeting production targets.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import joblib
from scipy.optimize import differential_evolution
import warnings
warnings.filterwarnings('ignore')


class ProductionScheduleOptimizer:
    """
    Optimize CNC production schedules for energy efficiency.
    
    This class:
    - Loads trained energy prediction models
    - Defines production constraints and requirements
    - Optimizes job scheduling to minimize energy costs
    - Considers peak/off-peak electricity pricing
    """
    
    def __init__(self, model_path):
        """Load the trained energy prediction model."""
        print(f"Loading model from {model_path}...")
        model_package = joblib.load(model_path)
        
        self.model = model_package['model']
        self.scaler = model_package['scaler']
        self.label_encoders = model_package['label_encoders']
        self.feature_names = model_package['feature_names']
        
        print(f"Model loaded: {model_package['best_model_name']}")
        print(f"Model performance - R²: {model_package['metrics']['test_r2']:.4f}")
        
        # Electricity pricing (example rates in $/kWh)
        self.pricing = {
            'peak': 0.25,      # 9 AM - 5 PM
            'off_peak': 0.12,  # 5 PM - 9 AM
            'weekend': 0.10    # All day Saturday/Sunday
        }
    
    def create_job_library(self):
        """
        Create a library of typical CNC jobs.
        
        Each job has specific requirements:
        - Material type
        - Estimated duration
        - Required machine operations
        - Priority/deadline
        """
        # Jobs use Wax material to match real Kaggle CNC Mill dataset
        jobs = [
            {
                'job_id': 'J001',
                'part_name': 'Wax Block Type A',
                'material': 'Wax',  # Real material from Kaggle dataset
                'quantity': 50,
                'operations': [
                    {
                        'type': 'Cutting',
                        'spindle_speed': 3500,
                        'feed_rate': 360,  # 6 mm/s * 60 = 360 mm/min
                        'depth_of_cut': 1.0,
                        'duration': 10,
                        'coolant_flow': 2.0  # Lower for wax
                    }
                ],
                'deadline_hours': 48,
                'priority': 'high'
            },
            {
                'job_id': 'J002',
                'part_name': 'Wax Block Type B',
                'material': 'Wax',
                'quantity': 100,
                'operations': [
                    {
                        'type': 'Cutting',
                        'spindle_speed': 3000,
                        'feed_rate': 1200,  # 20 mm/s * 60 = 1200 mm/min
                        'depth_of_cut': 0.8,
                        'duration': 8,
                        'coolant_flow': 2.0
                    }
                ],
                'deadline_hours': 72,
                'priority': 'medium'
            },
            {
                'job_id': 'J003',
                'part_name': 'Wax Block Type C',
                'material': 'Wax',
                'quantity': 20,
                'operations': [
                    {
                        'type': 'Cutting',
                        'spindle_speed': 2500,
                        'feed_rate': 180,  # 3 mm/s * 60 = 180 mm/min
                        'depth_of_cut': 0.5,
                        'duration': 15,
                        'coolant_flow': 2.0
                    }
                ],
                'deadline_hours': 96,
                'priority': 'low'
            },
            {
                'job_id': 'J004',
                'part_name': 'Wax Block Type D',
                'material': 'Wax',
                'quantity': 75,
                'operations': [
                    {
                        'type': 'Cutting',
                        'spindle_speed': 3200,
                        'feed_rate': 720,  # 12 mm/s * 60 = 720 mm/min
                        'depth_of_cut': 0.7,
                        'duration': 12,
                        'coolant_flow': 2.0
                    }
                ],
                'deadline_hours': 60,
                'priority': 'high'
            },
            {
                'job_id': 'J005',
                'part_name': 'Wax Block Type E',
                'material': 'Wax',
                'quantity': 150,
                'operations': [
                    {
                        'type': 'Cutting',
                        'spindle_speed': 3500,
                        'feed_rate': 900,  # 15 mm/s * 60 = 900 mm/min
                        'depth_of_cut': 1.2,
                        'duration': 14,
                        'coolant_flow': 2.0
                    }
                ],
                'deadline_hours': 48,
                'priority': 'medium'
            }
        ]
        
        return jobs
    
    def predict_job_energy(self, job, machine_id='CNC_001', tool_wear=20, 
                          ambient_temp=22, schedule_time=None):
        """
        Predict energy consumption for a job.
        
        Args:
            job: Job dictionary with operation parameters
            machine_id: Which CNC machine to use
            tool_wear: Current tool wear percentage
            ambient_temp: Ambient temperature
            schedule_time: When the job is scheduled (datetime)
            
        Returns:
            Total energy consumption (kWh) and cost ($)
        """
        if schedule_time is None:
            schedule_time = datetime.now()
        
        total_energy = 0
        total_cost = 0
        
        for operation in job['operations']:
            # Get material properties (Wax matches Kaggle dataset)
            material_hardness = {
                'Wax': 0.2,  # Very soft material from real Kaggle dataset
                'Aluminum': 1.0,
                'Steel': 1.5,
                'Stainless_Steel': 2.0,
                'Titanium': 2.5
            }
            hardness = material_hardness.get(job['material'], 0.2)
            
            # Calculate material removal rate
            mrr = (operation['spindle_speed'] * operation['feed_rate'] * 
                   operation['depth_of_cut'] / 1000)
            
            # Create feature vector
            features = {
                'spindle_speed_rpm': operation['spindle_speed'],
                'feed_rate_mm_min': operation['feed_rate'],
                'depth_of_cut_mm': operation['depth_of_cut'],
                'material_hardness_factor': hardness,
                'tool_wear_percent': tool_wear,
                'coolant_flow_lpm': operation['coolant_flow'],
                'ambient_temp_celsius': ambient_temp,
                'duration_minutes': operation['duration'],
                'is_peak_hour': 1 if 9 <= schedule_time.hour < 17 else 0,
                'hour_of_day': schedule_time.hour,
                'day_of_week': schedule_time.weekday(),
                'material_removal_rate': mrr,
                'operation_type_encoded': self.label_encoders['operation_type'].transform([operation['type']])[0],
                'material_type_encoded': self.label_encoders['material_type'].transform([job['material']])[0],
                'machine_id_encoded': self.label_encoders['machine_id'].transform([machine_id])[0],
                'power_intensity': operation['spindle_speed'] * operation['feed_rate'] / 1000,
                'wear_hardness_interaction': tool_wear * hardness
            }
            
            # Create feature array in correct order
            feature_array = np.array([[features[name] for name in self.feature_names]])
            
            # Scale features
            feature_scaled = self.scaler.transform(feature_array)
            
            # Predict energy
            energy = self.model.predict(feature_scaled)[0]
            
            # Calculate cost based on time
            is_weekend = schedule_time.weekday() >= 5
            is_peak = 9 <= schedule_time.hour < 17
            
            if is_weekend:
                rate = self.pricing['weekend']
            elif is_peak:
                rate = self.pricing['peak']
            else:
                rate = self.pricing['off_peak']
            
            cost = energy * rate
            
            total_energy += energy * job['quantity']  # Total for all parts
            total_cost += cost * job['quantity']
        
        return total_energy, total_cost
    
    def optimize_schedule(self, jobs, planning_horizon_hours=168):
        """
        Optimize production schedule to minimize energy costs.
        
        Uses a greedy algorithm with time-of-day optimization:
        1. Sort jobs by priority and deadline
        2. Schedule each job in the lowest-cost time slot
        3. Respect machine capacity and deadlines
        
        Args:
            jobs: List of job dictionaries
            planning_horizon_hours: How far ahead to plan (default 1 week)
            
        Returns:
            Optimized schedule DataFrame
        """
        print("\nOptimizing production schedule...")
        print(f"Jobs to schedule: {len(jobs)}")
        print(f"Planning horizon: {planning_horizon_hours} hours")
        
        # Start time
        start_time = datetime.now().replace(minute=0, second=0, microsecond=0)
        
        # Create time slots (1-hour granularity)
        time_slots = [start_time + timedelta(hours=i) 
                     for i in range(planning_horizon_hours)]
        
        # Calculate energy cost for each job at each time slot
        job_costs = []
        for job in jobs:
            costs_by_time = []
            for slot in time_slots:
                energy, cost = self.predict_job_energy(job, schedule_time=slot)
                total_duration = sum(op['duration'] for op in job['operations']) * job['quantity']
                costs_by_time.append({
                    'time': slot,
                    'energy_kwh': energy,
                    'cost_usd': cost,
                    'duration_min': total_duration,
                    'rate': cost / energy if energy > 0 else 0
                })
            
            job_costs.append({
                'job': job,
                'costs': costs_by_time
            })
        
        # Schedule jobs using greedy optimization
        schedule = []
        machine_availability = {}  # Track when each machine is free
        
        # Sort jobs by priority and deadline
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        sorted_jobs = sorted(job_costs, 
                           key=lambda x: (priority_order[x['job']['priority']], 
                                        x['job']['deadline_hours']))
        
        for job_data in sorted_jobs:
            job = job_data['job']
            costs = job_data['costs']
            
            # Find earliest available slot that meets deadline
            deadline = start_time + timedelta(hours=job['deadline_hours'])
            
            # Filter slots before deadline
            valid_slots = [c for c in costs if c['time'] < deadline]
            
            if not valid_slots:
                print(f"Warning: Cannot meet deadline for job {job['job_id']}")
                valid_slots = costs[:len(costs)//2]  # Use first half of horizon
            
            # Sort by cost (prefer off-peak times)
            valid_slots.sort(key=lambda x: x['cost_usd'])
            
            # Find first slot where machine is available
            scheduled = False
            for slot_info in valid_slots:
                slot_time = slot_info['time']
                duration_hours = slot_info['duration_min'] / 60
                end_time = slot_time + timedelta(hours=duration_hours)
                
                # Check if any machine is available
                available_machine = None
                for machine in ['CNC_001', 'CNC_002', 'CNC_003']:
                    if machine not in machine_availability:
                        machine_availability[machine] = start_time
                    
                    if machine_availability[machine] <= slot_time:
                        available_machine = machine
                        break
                
                if available_machine:
                    # Schedule the job
                    schedule.append({
                        'job_id': job['job_id'],
                        'part_name': job['part_name'],
                        'machine_id': available_machine,
                        'start_time': slot_time,
                        'end_time': end_time,
                        'duration_hours': duration_hours,
                        'quantity': job['quantity'],
                        'material': job['material'],
                        'priority': job['priority'],
                        'energy_kwh': slot_info['energy_kwh'],
                        'cost_usd': slot_info['cost_usd'],
                        'deadline': deadline,
                        'meets_deadline': end_time <= deadline
                    })
                    
                    machine_availability[available_machine] = end_time
                    scheduled = True
                    break
            
            if not scheduled:
                print(f"Warning: Could not schedule job {job['job_id']}")
        
        schedule_df = pd.DataFrame(schedule)
        
        # Summary statistics
        print("\n" + "="*70)
        print("OPTIMIZED SCHEDULE SUMMARY")
        print("="*70)
        print(f"Total jobs scheduled: {len(schedule_df)}")
        print(f"Total energy consumption: {schedule_df['energy_kwh'].sum():.2f} kWh")
        print(f"Total energy cost: ${schedule_df['cost_usd'].sum():.2f}")
        print(f"Average cost per kWh: ${schedule_df['cost_usd'].sum()/schedule_df['energy_kwh'].sum():.3f}")
        print(f"Jobs meeting deadline: {schedule_df['meets_deadline'].sum()}/{len(schedule_df)}")
        
        return schedule_df
    
    def compare_schedules(self, jobs):
        """
        Compare optimized schedule vs. naive FIFO schedule.
        
        Returns comparison metrics showing energy and cost savings.
        """
        print("\n" + "="*70)
        print("SCHEDULE COMPARISON: Optimized vs. Naive FIFO")
        print("="*70)
        
        # Optimized schedule
        optimized = self.optimize_schedule(jobs)
        
        # Naive FIFO schedule (just schedule jobs sequentially starting now)
        naive_schedule = []
        current_time = datetime.now().replace(minute=0, second=0, microsecond=0)
        
        for job in jobs:
            energy, cost = self.predict_job_energy(job, schedule_time=current_time)
            total_duration = sum(op['duration'] for op in job['operations']) * job['quantity']
            duration_hours = total_duration / 60
            end_time = current_time + timedelta(hours=duration_hours)
            
            naive_schedule.append({
                'job_id': job['job_id'],
                'start_time': current_time,
                'end_time': end_time,
                'energy_kwh': energy,
                'cost_usd': cost
            })
            
            current_time = end_time
        
        naive_df = pd.DataFrame(naive_schedule)
        
        # Compare results
        print("\nNaive FIFO Schedule:")
        print(f"  Total energy: {naive_df['energy_kwh'].sum():.2f} kWh")
        print(f"  Total cost: ${naive_df['cost_usd'].sum():.2f}")
        print(f"  Avg rate: ${naive_df['cost_usd'].sum()/naive_df['energy_kwh'].sum():.3f}/kWh")
        
        print("\nOptimized Schedule:")
        print(f"  Total energy: {optimized['energy_kwh'].sum():.2f} kWh")
        print(f"  Total cost: ${optimized['cost_usd'].sum():.2f}")
        print(f"  Avg rate: ${optimized['cost_usd'].sum()/optimized['energy_kwh'].sum():.3f}/kWh")
        
        # Savings
        energy_savings = ((naive_df['energy_kwh'].sum() - optimized['energy_kwh'].sum()) / 
                         naive_df['energy_kwh'].sum() * 100)
        cost_savings = ((naive_df['cost_usd'].sum() - optimized['cost_usd'].sum()) / 
                       naive_df['cost_usd'].sum() * 100)
        dollar_savings = naive_df['cost_usd'].sum() - optimized['cost_usd'].sum()
        
        print("\n" + "="*70)
        print("SAVINGS FROM OPTIMIZATION:")
        print(f"  Energy savings: {energy_savings:.1f}%")
        print(f"  Cost savings: {cost_savings:.1f}% (${dollar_savings:.2f})")
        print("="*70)
        
        return optimized, naive_df
    
    def visualize_schedule(self, schedule_df, save_dir=None):
        """Create Gantt chart visualization of the production schedule."""
        if save_dir is None:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_dir = os.path.dirname(script_dir)
            save_dir = os.path.join(project_dir, 'visualizations')
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Create Gantt chart
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        
        # Color map for machines
        machine_colors = {'CNC_001': 'royalblue', 'CNC_002': 'forestgreen', 
                         'CNC_003': 'darkorange'}
        
        # Plot 1: Schedule timeline by machine
        for idx, row in schedule_df.iterrows():
            machine = row['machine_id']
            ax1.barh(machine, 
                    (row['end_time'] - row['start_time']).total_seconds() / 3600,
                    left=(row['start_time'] - schedule_df['start_time'].min()).total_seconds() / 3600,
                    color=machine_colors[machine],
                    edgecolor='black',
                    alpha=0.7,
                    label=row['job_id'])
            
            # Add job ID text
            mid_time = row['start_time'] + (row['end_time'] - row['start_time']) / 2
            mid_x = (mid_time - schedule_df['start_time'].min()).total_seconds() / 3600
            ax1.text(mid_x, machine, row['job_id'], 
                    ha='center', va='center', fontsize=8, fontweight='bold')
        
        ax1.set_xlabel('Hours from Start')
        ax1.set_ylabel('Machine')
        ax1.set_title('Production Schedule - Gantt Chart')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Plot 2: Energy consumption and cost over time
        ax2_twin = ax2.twinx()
        
        schedule_sorted = schedule_df.sort_values('start_time')
        cumulative_energy = schedule_sorted['energy_kwh'].cumsum()
        cumulative_cost = schedule_sorted['cost_usd'].cumsum()
        
        hours_from_start = [(t - schedule_df['start_time'].min()).total_seconds() / 3600 
                           for t in schedule_sorted['start_time']]
        
        ax2.plot(hours_from_start, cumulative_energy, 'b-', linewidth=2, label='Energy (kWh)')
        ax2_twin.plot(hours_from_start, cumulative_cost, 'r-', linewidth=2, label='Cost ($)')
        
        ax2.set_xlabel('Hours from Start')
        ax2.set_ylabel('Cumulative Energy (kWh)', color='b')
        ax2_twin.set_ylabel('Cumulative Cost ($)', color='r')
        ax2.set_title('Cumulative Energy Consumption and Cost')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='y', labelcolor='b')
        ax2_twin.tick_params(axis='y', labelcolor='r')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/production_schedule_gantt.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create energy cost heatmap by hour and day
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create hourly cost data
        schedule_df['hour'] = schedule_df['start_time'].dt.hour
        schedule_df['day'] = schedule_df['start_time'].dt.day_name()
        
        hourly_cost = schedule_df.groupby('hour')['cost_usd'].sum()
        
        ax.bar(hourly_cost.index, hourly_cost.values, color='steelblue', edgecolor='black')
        
        # Highlight peak hours
        peak_hours = range(9, 17)
        for h in peak_hours:
            if h in hourly_cost.index:
                ax.axvspan(h-0.4, h+0.4, alpha=0.2, color='red')
        
        ax.set_xlabel('Hour of Day')
        ax.set_ylabel('Total Energy Cost ($)')
        ax.set_title('Energy Cost by Hour of Day (Red = Peak Hours)')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/energy_cost_by_hour.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nSchedule visualizations saved to {save_dir}/")


def main():
    """Main scheduling optimization pipeline."""
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    
    print("="*70)
    print("CNC PRODUCTION SCHEDULE OPTIMIZER")
    print("="*70)
    
    # Load model
    model_path = os.path.join(project_dir, 'models', 'cnc_energy_model.pkl')
    optimizer = ProductionScheduleOptimizer(model_path)
    
    # Create job library
    jobs = optimizer.create_job_library()
    print(f"\nCreated job library with {len(jobs)} jobs")
    
    # Compare schedules
    optimized_schedule, naive_schedule = optimizer.compare_schedules(jobs)
    
    # Visualize optimized schedule
    optimizer.visualize_schedule(optimized_schedule)
    
    # Save optimized schedule to CSV
    results_dir = os.path.join(project_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    output_file = os.path.join(results_dir, 'optimized_production_schedule.csv')
    optimized_schedule.to_csv(output_file, index=False)
    print(f"\nOptimized schedule saved to {output_file}")


if __name__ == "__main__":
    main()
