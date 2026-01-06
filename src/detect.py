"""
Detection Script
Detects rogue devices/anomalies in new network traffic data.
"""

import pandas as pd
import numpy as np
import yaml
import os
from pathlib import Path
import logging
from datetime import datetime

from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model import Autoencoder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RogueDeviceDetector:
    """Detects rogue devices and anomalies in network traffic."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize detector with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.preprocessor = DataPreprocessor(config_path)
        self.feature_engineer = FeatureEngineer(config_path)
        self.autoencoder = Autoencoder(config_path)
        
        # Load trained model
        model_path = self.config['training']['model_save_path']
        if os.path.exists(model_path):
            self.autoencoder.load_model(model_path)
            logger.info(f"Loaded trained model from: {model_path}")
        else:
            raise FileNotFoundError(
                f"Model not found at {model_path}. Please train the model first."
            )
        
        # Load threshold (calculate from training data if not available)
        self.threshold = self._load_or_calculate_threshold()
    
    def _load_or_calculate_threshold(self) -> float:
        """Load threshold from metrics file or calculate from training data."""
        metrics_file = self.config['evaluation']['metrics_file']
        
        # Try to load from metrics file
        if os.path.exists(metrics_file):
            try:
                with open(metrics_file, 'r') as f:
                    for line in f:
                        if 'Anomaly Detection Threshold:' in line:
                            threshold = float(line.split(':')[1].strip())
                            logger.info(f"Loaded threshold from metrics file: {threshold:.4f}")
                            return threshold
            except Exception as e:
                logger.warning(f"Could not load threshold from metrics file: {e}")
        
        # Calculate threshold from training data
        logger.info("Calculating threshold from training data...")
        df = self.preprocessor.load_data()
        df_clean = self.preprocessor.clean_data(df)
        normal_df, _ = self.preprocessor.separate_normal_anomalous(df_clean)
        
        # Fit feature engineer on normal data
        X_normal = self.feature_engineer.process_features(normal_df, fit=True)
        normal_errors = self.autoencoder.calculate_reconstruction_error(X_normal.values)
        
        method = self.config['anomaly_detection']['threshold_method']
        if method == "percentile":
            percentile = self.config['anomaly_detection']['threshold_percentile']
            threshold = np.percentile(normal_errors, percentile)
        elif method == "iqr":
            Q1 = np.percentile(normal_errors, 25)
            Q3 = np.percentile(normal_errors, 75)
            IQR = Q3 - Q1
            multiplier = self.config['anomaly_detection']['threshold_multiplier']
            threshold = Q3 + multiplier * IQR
        else:
            mean = normal_errors.mean()
            std = normal_errors.std()
            threshold = mean + 3 * std
        
        logger.info(f"Calculated threshold: {threshold:.4f}")
        return threshold
    
    def detect_anomalies(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies in network traffic data.
        
        Args:
            data: DataFrame with network traffic data
        
        Returns:
            DataFrame with anomaly predictions and scores
        """
        logger.info(f"Detecting anomalies in {len(data)} samples...")
        
        # Ensure feature engineer is fitted (if not already)
        if self.feature_engineer.scaler is None:
            logger.info("Fitting feature engineer on data...")
            # Fit on normal data if available, otherwise fit on all data
            df = self.preprocessor.load_data()
            df_clean = self.preprocessor.clean_data(df)
            normal_df, _ = self.preprocessor.separate_normal_anomalous(df_clean)
            self.feature_engineer.process_features(normal_df, fit=True)
        
        # Process features
        X_processed = self.feature_engineer.process_features(data, fit=False)
        
        # Calculate reconstruction errors
        reconstruction_errors = self.autoencoder.calculate_reconstruction_error(X_processed.values)
        
        # Classify as anomaly if error exceeds threshold
        is_anomaly = reconstruction_errors > self.threshold
        
        # Create results DataFrame
        results = data.copy()
        results['reconstruction_error'] = reconstruction_errors
        results['is_anomaly'] = is_anomaly
        results['anomaly_score'] = reconstruction_errors / self.threshold  # Normalized score
        
        # Log summary
        n_anomalies = is_anomaly.sum()
        logger.info(f"Detected {n_anomalies} anomalies out of {len(data)} samples ({100*n_anomalies/len(data):.2f}%)")
        
        return results
    
    def detect_from_file(self, file_path: str, output_path: str = None) -> pd.DataFrame:
        """
        Detect anomalies from a data file.
        
        Args:
            file_path: Path to input data file
            output_path: Path to save results (optional)
        
        Returns:
            DataFrame with detection results
        """
        logger.info(f"Loading data from: {file_path}")
        
        # Load and clean data
        df = self.preprocessor.load_data(file_path)
        df_clean = self.preprocessor.clean_data(df)
        
        # Detect anomalies
        results = self.detect_anomalies(df_clean)
        
        # Save results if output path provided
        if output_path:
            results.to_csv(output_path, index=False)
            logger.info(f"Results saved to: {output_path}")
        
        return results
    
    def generate_detection_report(self, results: pd.DataFrame, output_path: str = None):
        """
        Generate a detailed detection report.
        
        Args:
            results: DataFrame with detection results
            output_path: Path to save report (optional)
        """
        logger.info("Generating detection report...")
        
        n_total = len(results)
        n_anomalies = results['is_anomaly'].sum()
        n_normal = n_total - n_anomalies
        
        # Get top anomalies by score
        top_anomalies = results.nlargest(10, 'reconstruction_error')
        
        report = f"""
{'='*60}
Rogue Device Detection Report
{'='*60}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Summary:
  Total samples analyzed: {n_total}
  Normal traffic detected: {n_normal} ({100*n_normal/n_total:.2f}%)
  Anomalies detected: {n_anomalies} ({100*n_anomalies/n_total:.2f}%)

Detection Threshold: {self.threshold:.6f}

Statistics:
  Mean reconstruction error: {results['reconstruction_error'].mean():.4f}
  Std reconstruction error: {results['reconstruction_error'].std():.4f}
  Min reconstruction error: {results['reconstruction_error'].min():.4f}
  Max reconstruction error: {results['reconstruction_error'].max():.4f}

Top 10 Anomalies (by reconstruction error):
"""
        
        for idx, row in top_anomalies.iterrows():
            report += f"\n  Sample {idx}:\n"
            report += f"    Reconstruction Error: {row['reconstruction_error']:.4f}\n"
            report += f"    Anomaly Score: {row['anomaly_score']:.2f}x threshold\n"
        
        report += f"\n{'='*60}\n"
        
        logger.info(report)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to: {output_path}")
        
        return report


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Detect rogue devices in network traffic')
    parser.add_argument('--input', type=str, required=True, help='Path to input data file')
    parser.add_argument('--output', type=str, default=None, help='Path to save detection results')
    parser.add_argument('--report', type=str, default=None, help='Path to save detection report')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = RogueDeviceDetector()
    
    # Detect anomalies
    results = detector.detect_from_file(args.input, args.output)
    
    # Generate report
    if args.report:
        detector.generate_detection_report(results, args.report)
    else:
        detector.generate_detection_report(results)


if __name__ == "__main__":
    main()

