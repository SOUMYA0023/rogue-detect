"""
Create Sample Dataset
Generates a synthetic network traffic dataset for demonstration purposes.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_dataset(n_samples=10000, output_path="data/raw/sample_network_traffic.csv"):
    """
    Create a synthetic network traffic dataset.
    
    Args:
        n_samples: Number of samples to generate
        output_path: Path to save the dataset
    """
    logger.info(f"Creating synthetic dataset with {n_samples} samples...")
    
    np.random.seed(42)
    
    # Create directory if it doesn't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Generate normal traffic (80% of data)
    n_normal = int(0.8 * n_samples)
    n_anomalous = n_samples - n_normal
    
    # Normal traffic features
    normal_data = {
        'duration': np.random.exponential(10, n_normal),
        'protocol_type': np.random.choice(['TCP', 'UDP', 'ICMP'], n_normal, p=[0.7, 0.25, 0.05]),
        'service': np.random.choice(['HTTP', 'HTTPS', 'FTP', 'SSH', 'DNS'], n_normal, p=[0.4, 0.3, 0.1, 0.1, 0.1]),
        'src_bytes': np.random.lognormal(7, 1, n_normal),
        'dst_bytes': np.random.lognormal(7, 1, n_normal),
        'count': np.random.poisson(5, n_normal),
        'srv_count': np.random.poisson(3, n_normal),
        'same_srv_rate': np.random.beta(5, 2, n_normal),
        'diff_srv_rate': np.random.beta(2, 5, n_normal),
        'dst_host_count': np.random.poisson(10, n_normal),
        'dst_host_srv_count': np.random.poisson(8, n_normal),
        'dst_host_same_srv_rate': np.random.beta(5, 2, n_normal),
        'dst_host_diff_srv_rate': np.random.beta(2, 5, n_normal),
        'serror_rate': np.random.beta(1, 10, n_normal),  # Low error rate for normal
        'srv_serror_rate': np.random.beta(1, 10, n_normal),
        'rerror_rate': np.random.beta(1, 10, n_normal),
        'srv_rerror_rate': np.random.beta(1, 10, n_normal),
    }
    
    # Anomalous traffic features (different distributions)
    anomalous_data = {
        'duration': np.random.exponential(100, n_anomalous),  # Longer duration
        'protocol_type': np.random.choice(['TCP', 'UDP', 'ICMP'], n_anomalous, p=[0.5, 0.3, 0.2]),
        'service': np.random.choice(['HTTP', 'HTTPS', 'FTP', 'SSH', 'DNS'], n_anomalous, p=[0.2, 0.2, 0.3, 0.2, 0.1]),
        'src_bytes': np.random.lognormal(10, 2, n_anomalous),  # Larger src bytes
        'dst_bytes': np.random.lognormal(3, 2, n_anomalous),  # Smaller dst bytes
        'count': np.random.poisson(50, n_anomalous),  # Higher count
        'srv_count': np.random.poisson(30, n_anomalous),
        'same_srv_rate': np.random.beta(1, 5, n_anomalous),  # Different pattern
        'diff_srv_rate': np.random.beta(5, 1, n_anomalous),
        'dst_host_count': np.random.poisson(100, n_anomalous),  # Higher host count
        'dst_host_srv_count': np.random.poisson(80, n_anomalous),
        'dst_host_same_srv_rate': np.random.beta(1, 5, n_anomalous),
        'dst_host_diff_srv_rate': np.random.beta(5, 1, n_anomalous),
        'serror_rate': np.random.beta(5, 2, n_anomalous),  # High error rate
        'srv_serror_rate': np.random.beta(5, 2, n_anomalous),
        'rerror_rate': np.random.beta(5, 2, n_anomalous),
        'srv_rerror_rate': np.random.beta(5, 2, n_anomalous),
    }
    
    # Add more numeric features for better model training
    for i in range(10):
        normal_data[f'feature_{i}'] = np.random.normal(0, 1, n_normal)
        anomalous_data[f'feature_{i}'] = np.random.normal(2, 1.5, n_anomalous)  # Different mean
    
    # Create DataFrames
    normal_df = pd.DataFrame(normal_data)
    anomalous_df = pd.DataFrame(anomalous_data)
    
    # Add labels
    normal_df['Label'] = 'BENIGN'
    anomalous_df['Label'] = 'ATTACK'
    
    # Combine and shuffle
    df = pd.concat([normal_df, anomalous_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    logger.info(f"Dataset saved to: {output_path}")
    logger.info(f"Normal samples: {n_normal}, Anomalous samples: {n_anomalous}")
    
    return df


if __name__ == "__main__":
    create_sample_dataset(n_samples=10000)

