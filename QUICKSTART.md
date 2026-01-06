# Quick Start Guide

This guide will help you get started with the Rogue Device Detection system quickly.

## Prerequisites

- Python 3.10+
- pip
- A network intrusion dataset (CICIDS2017, UNSW-NB15, or NSL-KDD)

## Step 1: Installation

```bash
# Clone the repository
git clone https://github.com/SOUMYA0023/rogue-detect.git
cd rogue-detect

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Download Dataset

1. Download one of the supported datasets:
   - **CICIDS 2017**: https://www.unb.ca/cic/datasets/ids-2017.html
   - **UNSW-NB15**: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/
   - **NSL-KDD**: https://www.unb.ca/cic/datasets/nsl.html

2. Extract and place CSV files in `data/raw/` directory

3. Update `config.yaml` if needed:
   ```yaml
   data:
     dataset_name: "CICIDS2017"  # or your dataset name
     normal_class_label: "BENIGN"  # or "normal" for NSL-KDD
   ```

## Step 3: Explore Data (Optional)

```bash
jupyter notebook notebooks/data_exploration.ipynb
```

## Step 4: Train the Model

```bash
python src/train.py
```

This will:
- Load and preprocess your data
- Train the autoencoder on normal traffic
- Save the model to `models/autoencoder_model.h5`
- Generate training plots

**Expected time**: 10-30 minutes depending on dataset size and hardware.

## Step 5: Evaluate the Model

```bash
python src/evaluate.py
```

This will:
- Load the trained model
- Evaluate on test data
- Calculate metrics (accuracy, precision, recall, F1)
- Generate visualizations
- Save results to `results/metrics.txt`

## Step 6: Detect Anomalies

```bash
python src/detect.py --input data/raw/your_data.csv --output results/detections.csv --report results/report.txt
```

## Troubleshooting

### Issue: "No data file found"
**Solution**: Make sure your dataset CSV files are in `data/raw/` directory.

### Issue: "Model not found"
**Solution**: Run `python src/train.py` first to train the model.

### Issue: Memory errors during training
**Solution**: Reduce batch size in `config.yaml`:
```yaml
training:
  batch_size: 128  # Reduce from 256
```

### Issue: Import errors
**Solution**: Make sure you're in the project root directory and virtual environment is activated.

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Explore the configuration options in `config.yaml`
- Customize the model architecture for your specific needs
- Experiment with different threshold methods

## Support

For issues or questions, please open an issue on GitHub.

