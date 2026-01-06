# Anomaly-Driven Data Mining Framework for Rogue Device Detection in Network Traffic

A production-ready data mining project that uses unsupervised learning (Autoencoders) to detect rogue devices and anomalies in network traffic data without requiring labeled attack data.

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Data Mining Approach](#data-mining-approach)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Limitations and Future Scope](#limitations-and-future-scope)

## 🎯 Problem Statement

Network security is a critical concern in modern IT infrastructure. Traditional intrusion detection systems rely heavily on signature-based methods and labeled attack data, which are often unavailable or quickly become outdated. This project addresses the challenge of detecting rogue devices and anomalous network behavior using **unsupervised data mining techniques** that:

- Learn normal network behavior patterns automatically
- Detect deviations without requiring labeled attack data
- Adapt to new network environments
- Provide interpretable anomaly scores

## 🧠 Data Mining Approach

### Core Concept

The system employs an **Autoencoder** neural network, a type of unsupervised learning model that:

1. **Learns Normal Patterns**: Trained exclusively on normal network traffic
2. **Reconstruction Error**: Measures how well the model can reconstruct input data
3. **Anomaly Detection**: High reconstruction error indicates anomalous behavior
4. **Threshold-Based Classification**: Automatically determines anomaly threshold using statistical methods

### Data Mining Pipeline

```
Raw Network Traffic Data
    ↓
Data Preprocessing (cleaning, handling missing values)
    ↓
Feature Engineering (selection, normalization, correlation removal)
    ↓
Autoencoder Training (on normal traffic only)
    ↓
Reconstruction Error Calculation
    ↓
Threshold Determination (percentile/IQR/statistical)
    ↓
Anomaly Detection & Classification
    ↓
Results & Visualization
```

### Key Data Mining Techniques

1. **Unsupervised Learning**: No labeled attack data required
2. **Feature Selection**: Removes low-variance and highly correlated features
3. **Dimensionality Reduction**: Encoder compresses data to latent representation
4. **Anomaly Scoring**: Reconstruction error as anomaly score
5. **Statistical Thresholding**: Multiple methods for threshold determination

## 📂 Project Structure

```
rogue-detect/
│
├── data/
│   ├── raw/              # Place your dataset files here
│   └── processed/        # Processed data (auto-generated)
│
├── notebooks/
│   └── data_exploration.ipynb  # Data exploration and analysis
│
├── src/
│   ├── data_preprocessing.py   # Data loading and cleaning
│   ├── feature_engineering.py # Feature selection and normalization
│   ├── model.py                # Autoencoder architecture
│   ├── train.py                # Training script
│   ├── evaluate.py             # Evaluation and metrics
│   └── detect.py               # Detection script for new data
│
├── results/
│   ├── plots/            # Generated visualizations
│   └── metrics.txt       # Evaluation metrics
│
├── models/               # Saved model files (auto-generated)
├── logs/                 # Training logs (auto-generated)
│
├── config.yaml           # Configuration file
├── requirements.txt      # Python dependencies
├── README.md            # This file
└── .gitignore           # Git ignore rules
```

## 🚀 Installation

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- Git

### Setup Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/SOUMYA0023/rogue-detect.git
   cd rogue-detect
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Dataset Setup

This project supports multiple network intrusion datasets:

- **CICIDS 2017**: Canadian Institute for Cybersecurity Intrusion Detection Dataset
- **UNSW-NB15**: University of New South Wales Network-Based Dataset
- **NSL-KDD**: Improved version of KDD Cup 99 dataset

### Download Instructions

1. **CICIDS 2017:**
   - Download from: https://www.unb.ca/cic/datasets/ids-2017.html
   - Extract CSV files to `data/raw/`

2. **UNSW-NB15:**
   - Download from: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/
   - Place training and testing CSV files in `data/raw/`

3. **NSL-KDD:**
   - Download from: https://www.unb.ca/cic/datasets/nsl.html
   - Place KDDTrain+.txt and KDDTest+.txt in `data/raw/`

### Configuration

Update `config.yaml` to match your dataset:

```yaml
data:
  dataset_name: "CICIDS2017"  # or "UNSW-NB15" or "NSL-KDD"
  normal_class_label: "BENIGN"  # Label for normal traffic
```

**Note**: The system automatically detects the label column and normal class. For NSL-KDD, use `"normal"` as the normal class label.

## 💻 Usage

### 1. Data Exploration

Explore your dataset using the Jupyter notebook:

```bash
jupyter notebook notebooks/data_exploration.ipynb
```

### 2. Training the Model

Train the autoencoder on normal traffic:

```bash
python src/train.py
```

This will:
- Load and preprocess the data
- Train the autoencoder on normal traffic only
- Save the trained model to `models/autoencoder_model.h5`
- Generate training history plots

### 3. Evaluation

Evaluate the model performance:

```bash
python src/evaluate.py
```

This will:
- Load the trained model
- Evaluate on both normal and anomalous data
- Calculate precision, recall, F1-score, and accuracy
- Generate confusion matrix and error distribution plots
- Save metrics to `results/metrics.txt`

### 4. Detection

Detect anomalies in new network traffic:

```bash
python src/detect.py --input data/raw/new_traffic.csv --output results/detections.csv --report results/detection_report.txt
```

Or use programmatically:

```python
from src.detect import RogueDeviceDetector

detector = RogueDeviceDetector()
results = detector.detect_from_file('data/raw/new_traffic.csv', 'results/detections.csv')
detector.generate_detection_report(results, 'results/detection_report.txt')
```

## 🏗️ Model Architecture

### Autoencoder Structure

```
Input Layer (N features)
    ↓
Encoder:
  Dense(64) + Dropout(0.2)
    ↓
  Dense(32) + Dropout(0.2)
    ↓
Bottleneck: Dense(32)  # Latent representation
    ↓
Decoder:
  Dense(32) + Dropout(0.2)
    ↓
  Dense(64) + Dropout(0.2)
    ↓
Output Layer (N features)  # Reconstruction
```

### Key Hyperparameters

- **Encoding Dimension**: 32 (configurable in `config.yaml`)
- **Hidden Layers**: [64, 32] (configurable)
- **Activation**: ReLU (encoder/decoder), Sigmoid (output)
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam
- **Dropout Rate**: 0.2 (regularization)

### Threshold Determination Methods

1. **Percentile Method**: Uses 95th percentile of normal traffic errors
2. **IQR Method**: Q3 + 1.5 × IQR (Interquartile Range)
3. **Statistical Method**: Mean + 3 × Standard Deviation (3-sigma rule)

Configure in `config.yaml`:

```yaml
anomaly_detection:
  threshold_method: "percentile"  # Options: percentile, iqr, statistical
  threshold_percentile: 95.0
```

## 📈 Results

### Evaluation Metrics

The system provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Precision**: Ratio of true positives to all predicted positives
- **Recall**: Ratio of true positives to all actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification breakdown

### Visualizations

The evaluation script generates:

1. **Error Distribution**: Histogram and box plots comparing normal vs anomalous reconstruction errors
2. **Confusion Matrix**: Heatmap of classification results
3. **Training History**: Loss and MAE curves over epochs
4. **Error Comparison**: Violin plots showing error distributions

All plots are saved in `results/plots/`.

### Expected Performance

Performance varies by dataset, but typical results:

- **Accuracy**: 85-95%
- **Precision**: 80-90%
- **Recall**: 75-90%
- **F1-Score**: 80-90%

*Note: Actual performance depends on dataset characteristics and threshold selection.*

## 🔍 Features Used

The system automatically processes network traffic features, including:

- **Flow Statistics**: Duration, packet counts, byte counts
- **Protocol Information**: Protocol type, service, flags
- **Connection Features**: Source/destination bytes, connection state
- **Statistical Features**: Error rates, service rates, host statistics
- **Temporal Features**: Connection counts, same service rates

Categorical features are automatically removed, and numeric features are normalized using StandardScaler, MinMaxScaler, or RobustScaler (configurable).

## ⚙️ Configuration

All system parameters can be configured in `config.yaml`:

- **Data Settings**: Dataset name, splits, normal class label
- **Feature Engineering**: Normalization method, feature selection
- **Model Architecture**: Layer sizes, activation functions, dropout
- **Training Parameters**: Epochs, batch size, learning rate
- **Anomaly Detection**: Threshold method and parameters

## 🚧 Limitations and Future Scope

### Current Limitations

1. **Dataset Dependency**: Requires compatible network traffic datasets
2. **Feature Engineering**: Assumes numeric features; categorical features are removed
3. **Threshold Selection**: Fixed threshold methods; may need tuning for different datasets
4. **Computational Resources**: Training can be resource-intensive for large datasets
5. **Real-time Detection**: Current implementation is batch-based

### Future Enhancements

1. **Online Learning**: Incremental learning for adapting to new normal patterns
2. **Ensemble Methods**: Combine multiple autoencoders for improved detection
3. **Feature Engineering**: Advanced feature extraction (e.g., time-series features)
4. **Real-time Processing**: Stream processing for live network monitoring
5. **Explainability**: Feature importance analysis for detected anomalies
6. **Multi-class Detection**: Identify specific types of attacks/anomalies
7. **Adaptive Thresholding**: Dynamic threshold adjustment based on network conditions
8. **Integration**: API for integration with network monitoring systems

## 📚 References

- **Autoencoders**: Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks.
- **Anomaly Detection**: Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey.
- **Network Intrusion Detection**: Various datasets and research papers on network security

## 📝 License

This project is open-source and available for educational and research purposes.

## 👤 Author

**Soumya Sumankar**

GitHub: [@SOUMYA0023](https://github.com/SOUMYA0023)

## 🙏 Acknowledgments

- Canadian Institute for Cybersecurity for CICIDS 2017 dataset
- UNSW Canberra for UNSW-NB15 dataset
- NSL-KDD dataset creators
- Open-source community for excellent tools and libraries

---

**Note**: This project is designed for educational and research purposes. For production network security, consult with cybersecurity experts and follow organizational security policies.

