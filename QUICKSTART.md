# 🚀 Quick Start Guide

## Installation

1. **Clone or download this project**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Run the Complete Pipeline

### Step 1: Generate Data
```bash
cd cnc_energy_optimization
python src/generate_data.py
```
**Output:** Creates `data/cnc_energy_data.csv` with 5,000 synthetic CNC operations

### Step 2: Train Models
```bash
python src/train_model.py
```
**Output:** 
- Trains 3 ML models (Linear Regression, Random Forest, Gradient Boosting)
- Saves best model to `models/cnc_energy_model.pkl`
- Creates visualizations in `visualizations/`

**Expected Results:**
```
Best Model: Gradient Boosting
Test R²: 0.9815
Test RMSE: 1.19 kWh
Test MAE: 0.44 kWh
```

### Step 3: Optimize Schedule
```bash
python src/schedule_optimizer.py
```
**Output:**
- Optimized production schedule
- Comparison with naive FIFO scheduling
- Gantt charts and cost analysis
- Saves schedule to `results/optimized_production_schedule.csv`

**Expected Savings:**
```
Energy savings: ~0.0%
Cost savings: ~5.2% ($10.06)
```

## Interactive Exploration

### Jupyter Notebook
```bash
jupyter notebook notebooks/interactive_demo.ipynb
```

The notebook provides:
- Step-by-step walkthrough
- Interactive visualizations
- Experiment with different parameters
- Learn ML concepts hands-on

## Project Structure

```
cnc_energy_optimization/
├── data/                    # Generated datasets
├── models/                  # Trained ML models
├── src/                     # Source code
│   ├── generate_data.py    # Data generation
│   ├── train_model.py      # Model training
│   └── schedule_optimizer.py  # Scheduling
├── results/                 # Output schedules
├── visualizations/          # Plots and charts
├── notebooks/               # Jupyter notebooks
├── README.md               # Full documentation
├── QUICKSTART.md           # This file
└── requirements.txt        # Dependencies
```

## Customize for Your Data

### Use Real CNC Data

Replace the synthetic data with your actual logs:

```python
# Your CSV should have these columns:
required_columns = [
    'timestamp', 'machine_id', 'operation_type',
    'spindle_speed_rpm', 'feed_rate_mm_min', 
    'depth_of_cut_mm', 'material_type', 
    'tool_wear_percent', 'coolant_flow_lpm',
    'ambient_temp_celsius', 'duration_minutes', 
    'energy_consumption_kwh'
]
```

### Add Custom Jobs

Edit `src/schedule_optimizer.py`:

```python
jobs.append({
    'job_id': 'J006',
    'part_name': 'Custom Part',
    'material': 'Steel',
    'quantity': 100,
    'operations': [{
        'type': 'Cutting',
        'spindle_speed': 3000,
        'feed_rate': 700,
        'depth_of_cut': 2.0,
        'duration': 20,
        'coolant_flow': 6.0
    }],
    'deadline_hours': 72,
    'priority': 'high'
})
```

## Key Files

- **`src/train_model.py`**: Main ML training pipeline
- **`src/schedule_optimizer.py`**: Production scheduling logic
- **`notebooks/interactive_demo.ipynb`**: Learn by doing

## Troubleshooting

### Import Error
```bash
pip install --upgrade pandas numpy scikit-learn matplotlib seaborn
```

### File Not Found
Always run scripts from project root:
```bash
cd cnc_energy_optimization  # Go to project root
python src/train_model.py   # Then run
```

### Model Not Found
Train the model first:
```bash
python src/train_model.py        # Creates model
python src/schedule_optimizer.py  # Uses model
```

## Learn More

- Full documentation: `README.md`
- Interactive tutorial: `notebooks/interactive_demo.ipynb`
- Visualizations: Check `visualizations/` folder

## Next Steps

1. ✅ Run the complete pipeline (Steps 1-3 above)
2. 📊 Explore the Jupyter notebook
3. 🔧 Customize with your own data
4. 📈 Experiment with different parameters
5. 🚀 Deploy in your manufacturing environment

Happy optimizing! ⚡🔧
