"""
Evaluation Script
Evaluates the trained model and calculates metrics.
"""

import pandas as pd
import numpy as np
import yaml
import os
from pathlib import Path
import logging
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model import Autoencoder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Evaluator:
    """Handles evaluation of the trained autoencoder model."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize evaluator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.preprocessor = DataPreprocessor(config_path)
        self.feature_engineer = FeatureEngineer(config_path)
        self.autoencoder = Autoencoder(config_path)
        
        self.results_dir = Path(self.config['evaluation']['plots_dir'])
        self.metrics_file = self.config['evaluation']['metrics_file']
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Load trained model
        model_path = self.config['training']['model_save_path']
        if os.path.exists(model_path):
            self.autoencoder.load_model(model_path)
            logger.info(f"Loaded trained model from: {model_path}")
        else:
            raise FileNotFoundError(
                f"Model not found at {model_path}. Please train the model first."
            )
    
    def calculate_threshold(self, normal_errors: np.ndarray) -> float:
        """
        Calculate anomaly detection threshold.
        
        Args:
            normal_errors: Reconstruction errors on normal data
        
        Returns:
            Threshold value
        """
        method = self.config['anomaly_detection']['threshold_method']
        
        if method == "percentile":
            percentile = self.config['anomaly_detection']['threshold_percentile']
            threshold = np.percentile(normal_errors, percentile)
            logger.info(f"Threshold (percentile {percentile}): {threshold:.4f}")
        
        elif method == "iqr":
            Q1 = np.percentile(normal_errors, 25)
            Q3 = np.percentile(normal_errors, 75)
            IQR = Q3 - Q1
            multiplier = self.config['anomaly_detection']['threshold_multiplier']
            threshold = Q3 + multiplier * IQR
            logger.info(f"Threshold (IQR method): {threshold:.4f}")
        
        elif method == "statistical":
            mean = normal_errors.mean()
            std = normal_errors.std()
            threshold = mean + 3 * std  # 3-sigma rule
            logger.info(f"Threshold (statistical, 3-sigma): {threshold:.4f}")
        
        else:
            raise ValueError(f"Unknown threshold method: {method}")
        
        return threshold
    
    def load_and_prepare_data(self):
        """
        Load and prepare both normal and anomalous data for evaluation.
        
        Returns:
            Tuple of (X_normal, X_anomalous, y_normal, y_anomalous)
        """
        logger.info("Loading data for evaluation...")
        
        # Load data
        df = self.preprocessor.load_data()
        df_clean = self.preprocessor.clean_data(df)
        
        # Separate normal and anomalous
        normal_df, anomalous_df = self.preprocessor.separate_normal_anomalous(df_clean)
        
        # Process features (using the same feature engineering as training)
        X_normal = self.feature_engineer.process_features(normal_df, fit=False)
        X_anomalous = self.feature_engineer.process_features(anomalous_df, fit=False)
        
        # Create labels
        y_normal = np.zeros(len(X_normal))
        y_anomalous = np.ones(len(X_anomalous))
        
        logger.info(f"Normal samples: {len(X_normal)}")
        logger.info(f"Anomalous samples: {len(X_anomalous)}")
        
        return X_normal.values, X_anomalous.values, y_normal, y_anomalous
    
    def evaluate(self):
        """Main evaluation function."""
        logger.info("="*60)
        logger.info("Starting Model Evaluation")
        logger.info("="*60)
        
        # Load data
        X_normal, X_anomalous, y_normal, y_anomalous = self.load_and_prepare_data()
        
        # Calculate reconstruction errors
        logger.info("Calculating reconstruction errors...")
        normal_errors = self.autoencoder.calculate_reconstruction_error(X_normal)
        anomalous_errors = self.autoencoder.calculate_reconstruction_error(X_anomalous)
        
        # Calculate threshold
        threshold = self.calculate_threshold(normal_errors)
        
        # Make predictions
        y_pred_normal = (normal_errors > threshold).astype(int)
        y_pred_anomalous = (anomalous_errors > threshold).astype(int)
        
        # Combine predictions and labels
        y_true = np.concatenate([y_normal, y_anomalous])
        y_pred = np.concatenate([y_pred_normal, y_pred_anomalous])
        
        # Calculate metrics
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate accuracy
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        
        # Log metrics
        logger.info("\n" + "="*60)
        logger.info("Evaluation Metrics")
        logger.info("="*60)
        logger.info(f"Threshold: {threshold:.4f}")
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        logger.info(f"\nConfusion Matrix:")
        logger.info(f"True Negatives (Normal correctly identified): {tn}")
        logger.info(f"False Positives (Normal misclassified as anomaly): {fp}")
        logger.info(f"False Negatives (Anomaly misclassified as normal): {fn}")
        logger.info(f"True Positives (Anomaly correctly identified): {tp}")
        logger.info("="*60)
        
        # Save metrics to file
        self.save_metrics(threshold, accuracy, precision, recall, f1, cm)
        
        # Create visualizations
        self.plot_error_distribution(normal_errors, anomalous_errors, threshold)
        self.plot_confusion_matrix(cm)
        self.plot_error_comparison(normal_errors, anomalous_errors, threshold)
        
        logger.info("Evaluation completed!")
        
        return {
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }
    
    def save_metrics(self, threshold, accuracy, precision, recall, f1, cm):
        """Save metrics to file."""
        metrics_path = Path(self.metrics_file)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(metrics_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("Anomaly Detection Evaluation Metrics\n")
            f.write("="*60 + "\n\n")
            f.write(f"Anomaly Detection Threshold: {threshold:.6f}\n\n")
            f.write("Performance Metrics:\n")
            f.write(f"  Accuracy:  {accuracy:.4f}\n")
            f.write(f"  Precision: {precision:.4f}\n")
            f.write(f"  Recall:    {recall:.4f}\n")
            f.write(f"  F1-Score:  {f1:.4f}\n\n")
            f.write("Confusion Matrix:\n")
            f.write(f"  True Negatives (TN):  {cm[0,0]}\n")
            f.write(f"  False Positives (FP): {cm[0,1]}\n")
            f.write(f"  False Negatives (FN): {cm[1,0]}\n")
            f.write(f"  True Positives (TP):  {cm[1,1]}\n\n")
            f.write("="*60 + "\n")
        
        logger.info(f"Metrics saved to: {metrics_path}")
    
    def plot_error_distribution(self, normal_errors, anomalous_errors, threshold):
        """Plot distribution of reconstruction errors."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(normal_errors, bins=50, alpha=0.7, label='Normal', color='green', density=True)
        axes[0].hist(anomalous_errors, bins=50, alpha=0.7, label='Anomalous', color='red', density=True)
        axes[0].axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
        axes[0].set_xlabel('Reconstruction Error (MSE)')
        axes[0].set_ylabel('Density')
        axes[0].set_title('Distribution of Reconstruction Errors')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Box plot
        data_to_plot = [normal_errors, anomalous_errors]
        bp = axes[1].boxplot(data_to_plot, labels=['Normal', 'Anomalous'], patch_artist=True)
        bp['boxes'][0].set_facecolor('green')
        bp['boxes'][1].set_facecolor('red')
        axes[1].axhline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
        axes[1].set_ylabel('Reconstruction Error (MSE)')
        axes[1].set_title('Reconstruction Error Comparison')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.results_dir / 'error_distribution.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Error distribution plot saved to: {plot_path}")
        plt.close()
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plot_path = self.results_dir / 'confusion_matrix.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix plot saved to: {plot_path}")
        plt.close()
    
    def plot_error_comparison(self, normal_errors, anomalous_errors, threshold):
        """Plot side-by-side comparison of errors."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create violin plot
        data = [normal_errors, anomalous_errors]
        parts = ax.violinplot(data, positions=[1, 2], showmeans=True, showmedians=True)
        
        # Customize colors
        for pc, color in zip(parts['bodies'], ['green', 'red']):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        ax.axhline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Normal Traffic', 'Anomalous Traffic'])
        ax.set_ylabel('Reconstruction Error (MSE)')
        ax.set_title('Reconstruction Error: Normal vs Anomalous Traffic')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.results_dir / 'error_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Error comparison plot saved to: {plot_path}")
        plt.close()


def main():
    """Main function."""
    evaluator = Evaluator()
    evaluator.evaluate()


if __name__ == "__main__":
    main()

