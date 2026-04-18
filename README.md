# fjtp — Flight Outcome Prediction

Machine learning system for predicting flight outcomes (delay, cancellation) using XGBoost.

## Overview

Two sub-projects:
- **flight-xgboots**: XGBoost model for flight delay/outcome prediction
- **flight-cancel-predictor**: flight cancellation probability estimator

## Requirements

```bash
pip install xgboost scikit-learn pandas numpy matplotlib
```

## Quick Start

```bash
# XGBoost flight predictor
cd flight-xgboots
pip install -r requirements.txt
python train.py
python predict.py

# Cancellation predictor
cd flight-cancel-predictor
pip install -r requirements.txt
python main.py
```

## Data Format

Input: flight segment data with features including departure time, airline, route, weather indicators.

## License

MIT
