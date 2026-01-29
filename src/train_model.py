"""
CNC Energy Consumption Prediction Model

This module trains various ML models to predict energy consumption
based on CNC machining parameters.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')


class CNCEnergyPredictor:
    """
    Machine learning model for predicting CNC energy consumption.
    
    This class handles:
    - Data preprocessing and feature engineering
    - Model training with multiple algorithms
    - Model evaluation and comparison
    - Saving/loading trained models
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.best_model_name = None
        
    def load_data(self, filepath):
        """Load and perform initial data exploration."""
        print(f"Loading data from {filepath}...")
        self.df = pd.read_csv(filepath)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        print(f"Data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df
    
    def explore_data(self, save_dir=None):
        """Generate exploratory data analysis visualizations."""
        if save_dir is None:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_dir = os.path.dirname(script_dir)
            save_dir = os.path.join(project_dir, 'visualizations')
        
        print("\nPerforming exploratory data analysis...")
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Energy consumption distribution by operation type
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Distribution of energy consumption
        axes[0, 0].hist(self.df['energy_consumption_kwh'], bins=50, edgecolor='black')
        axes[0, 0].set_xlabel('Energy Consumption (kWh)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Energy Consumption')
        
        # Energy by operation type
        self.df.boxplot(column='energy_consumption_kwh', by='operation_type', ax=axes[0, 1])
        axes[0, 1].set_xlabel('Operation Type')
        axes[0, 1].set_ylabel('Energy Consumption (kWh)')
        axes[0, 1].set_title('Energy Consumption by Operation Type')
        plt.sca(axes[0, 1])
        plt.xticks(rotation=45)
        
        # Energy by material type
        self.df.boxplot(column='energy_consumption_kwh', by='material_type', ax=axes[1, 0])
        axes[1, 0].set_xlabel('Material Type')
        axes[1, 0].set_ylabel('Energy Consumption (kWh)')
        axes[1, 0].set_title('Energy Consumption by Material Type')
        plt.sca(axes[1, 0])
        plt.xticks(rotation=45)
        
        # Energy consumption over time
        daily_energy = self.df.groupby(self.df['timestamp'].dt.date)['energy_consumption_kwh'].sum()
        axes[1, 1].plot(daily_energy.index, daily_energy.values)
        axes[1, 1].set_xlabel('Date')
        axes[1, 1].set_ylabel('Total Energy (kWh)')
        axes[1, 1].set_title('Daily Energy Consumption Trend')
        plt.sca(axes[1, 1])
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/eda_overview.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Correlation heatmap
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation = self.df[numeric_cols].corr()
        
        plt.figure(figsize=(14, 10))
        sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0)
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"EDA visualizations saved to {save_dir}/")
        
        # Print key statistics
        print("\nKey Statistics:")
        print(f"Average energy per operation: {self.df['energy_consumption_kwh'].mean():.3f} kWh")
        print(f"Total energy consumption: {self.df['energy_consumption_kwh'].sum():.2f} kWh")
        print("\nEnergy by operation type:")
        print(self.df.groupby('operation_type')['energy_consumption_kwh'].agg(['mean', 'sum']))
        
    def prepare_features(self):
        """
        Prepare features for model training.
        
        This includes:
        - Encoding categorical variables
        - Creating interaction features
        - Scaling numerical features
        """
        print("\nPreparing features...")
        
        # Create a copy for feature engineering
        df_features = self.df.copy()
        
        # Encode categorical variables
        categorical_cols = ['operation_type', 'material_type', 'machine_id']
        for col in categorical_cols:
            if col in df_features.columns:
                le = LabelEncoder()
                df_features[f'{col}_encoded'] = le.fit_transform(df_features[col])
                self.label_encoders[col] = le
        
        # Select features for training
        feature_cols = [
            'spindle_speed_rpm',
            'feed_rate_mm_min',
            'depth_of_cut_mm',
            'material_hardness_factor',
            'tool_wear_percent',
            'coolant_flow_lpm',
            'ambient_temp_celsius',
            'duration_minutes',
            'is_peak_hour',
            'hour_of_day',
            'day_of_week',
            'material_removal_rate',
            'operation_type_encoded',
            'material_type_encoded',
            'machine_id_encoded'
        ]
        
        # Add interaction features (domain knowledge)
        df_features['power_intensity'] = (df_features['spindle_speed_rpm'] * 
                                         df_features['feed_rate_mm_min'] / 1000)
        df_features['wear_hardness_interaction'] = (df_features['tool_wear_percent'] * 
                                                   df_features['material_hardness_factor'])
        
        feature_cols.extend(['power_intensity', 'wear_hardness_interaction'])
        
        self.feature_names = feature_cols
        
        # Prepare X and y
        X = df_features[feature_cols]
        y = df_features['energy_consumption_kwh']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Features prepared: {len(feature_cols)} features")
        print(f"Training set: {X_train_scaled.shape[0]} samples")
        print(f"Test set: {X_test_scaled.shape[0]} samples")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test
    
    def train_models(self, X_train, X_test, y_train, y_test, X_train_raw, X_test_raw):
        """
        Train multiple regression models and compare performance.
        
        Models trained:
        - Linear Regression (baseline)
        - Random Forest Regressor
        - Gradient Boosting Regressor
        """
        print("\nTraining models...")
        
        # Define models
        models_to_train = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
        }
        
        results = {}
        
        for name, model in models_to_train.items():
            print(f"\nTraining {name}...")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # Evaluate
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            test_mae = mean_absolute_error(y_test, y_test_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, 
                                       cv=5, scoring='r2', n_jobs=-1)
            
            results[name] = {
                'model': model,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'test_mae': test_mae,
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'y_test_pred': y_test_pred
            }
            
            print(f"  Train RMSE: {train_rmse:.4f}")
            print(f"  Test RMSE: {test_rmse:.4f}")
            print(f"  Test R²: {test_r2:.4f}")
            print(f"  Test MAE: {test_mae:.4f}")
            print(f"  CV R² (mean ± std): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        self.models = results
        
        # Find best model based on test R²
        self.best_model_name = max(results.keys(), key=lambda k: results[k]['test_r2'])
        print(f"\nBest model: {self.best_model_name}")
        
        # Feature importance for tree-based models
        if self.best_model_name in ['Random Forest', 'Gradient Boosting']:
            self.plot_feature_importance(X_train_raw)
        
        return results
    
    def plot_feature_importance(self, X_train_raw, save_dir=None):
        """Plot feature importance for the best model."""
        if save_dir is None:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_dir = os.path.dirname(script_dir)
            save_dir = os.path.join(project_dir, 'visualizations')
        
        best_model = self.models[self.best_model_name]['model']
        
        if hasattr(best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': X_train_raw.columns,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            plt.figure(figsize=(10, 8))
            plt.barh(range(len(importance_df)), importance_df['importance'])
            plt.yticks(range(len(importance_df)), importance_df['feature'])
            plt.xlabel('Importance')
            plt.title(f'Feature Importance - {self.best_model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(f'{save_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("\nTop 10 Most Important Features:")
            print(importance_df.head(10))
    
    def plot_predictions(self, y_test, save_dir=None):
        """Plot actual vs predicted values."""
        if save_dir is None:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_dir = os.path.dirname(script_dir)
            save_dir = os.path.join(project_dir, 'visualizations')
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (name, results) in enumerate(self.models.items()):
            y_pred = results['y_test_pred']
            
            axes[idx].scatter(y_test, y_pred, alpha=0.5)
            axes[idx].plot([y_test.min(), y_test.max()], 
                          [y_test.min(), y_test.max()], 
                          'r--', lw=2)
            axes[idx].set_xlabel('Actual Energy (kWh)')
            axes[idx].set_ylabel('Predicted Energy (kWh)')
            axes[idx].set_title(f'{name}\nR² = {results["test_r2"]:.4f}')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/predictions_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\nPrediction plots saved to {save_dir}/")
    
    def save_model(self, save_dir=None):
        """Save the best model and preprocessing objects."""
        if save_dir is None:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_dir = os.path.dirname(script_dir)
            save_dir = os.path.join(project_dir, 'models')
        
        os.makedirs(save_dir, exist_ok=True)
        
        model_package = {
            'model': self.models[self.best_model_name]['model'],
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'best_model_name': self.best_model_name,
            'metrics': {
                'test_r2': self.models[self.best_model_name]['test_r2'],
                'test_rmse': self.models[self.best_model_name]['test_rmse'],
                'test_mae': self.models[self.best_model_name]['test_mae']
            }
        }
        
        filepath = f'{save_dir}/cnc_energy_model.pkl'
        joblib.dump(model_package, filepath)
        print(f"\nModel saved to {filepath}")
        
    def predict(self, input_data):
        """Make predictions on new data."""
        if self.best_model_name is None:
            raise ValueError("Model not trained yet. Call train_models() first.")
        
        X_scaled = self.scaler.transform(input_data)
        predictions = self.models[self.best_model_name]['model'].predict(X_scaled)
        return predictions


def main():
    """Main training pipeline."""
    import os
    print("=" * 70)
    print("CNC ENERGY CONSUMPTION PREDICTION MODEL")
    print("=" * 70)
    
    # Initialize predictor
    predictor = CNCEnergyPredictor()
    
    # Load data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, 'data', 'cnc_energy_data.csv')
    predictor.load_data(data_path)
    
    # Explore data
    predictor.explore_data()
    
    # Prepare features
    X_train, X_test, y_train, y_test, X_train_raw, X_test_raw = predictor.prepare_features()
    
    # Train models
    results = predictor.train_models(X_train, X_test, y_train, y_test, 
                                    X_train_raw, X_test_raw)
    
    # Plot predictions
    predictor.plot_predictions(y_test)
    
    # Save best model
    predictor.save_model()
    
    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nBest Model: {predictor.best_model_name}")
    print(f"Test R²: {results[predictor.best_model_name]['test_r2']:.4f}")
    print(f"Test RMSE: {results[predictor.best_model_name]['test_rmse']:.4f} kWh")
    print(f"Test MAE: {results[predictor.best_model_name]['test_mae']:.4f} kWh")
    

if __name__ == "__main__":
    main()
