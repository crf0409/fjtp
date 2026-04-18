"""
Fixed Neural Network Training Script
Addresses all root causes:
1. Time-based train/val/test split (no data leakage)
2. Remove segment one-hot features (no memorization)
3. Use generalizable features only
4. Proper probability calibration
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Project paths
PROJECT_DIR = Path(__file__).parent.parent
MODELS_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "analysis_outputs"

print("="*80)
print("FIXED MODEL TRAINING - Addressing All Root Causes")
print("="*80)

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
print("\n1. Loading data...")

# Load training data
train_df = pd.read_csv(DATA_DIR / "merged.csv", low_memory=False)

# Remove header rows mixed in data
train_df = train_df[train_df['航班日期'] != '航班日期'].copy()

# Rename Chinese columns to English
col_map = {
    '预测日期': 'cdate',
    '航班日期': 'fdate',
    '航班号': 'fnum',
    '时刻': 'depTime',
    '航段': 'segment',
    '可用座位数': 'seatNum',
    '提前天数': 'advDays',
    '已售人数': 'bkdNum',
    '客座率%': 'loadFactor',
    '价格': 'tktPrice',
    '预估收入': 'estIncome',
    '预估成本': 'estCost',
    '预估边贡': 'estMargContr',
    '政策状态': 'hasPolicy',
    '是否独飞': 'isExclusive',
    '同比客座%': 'loadFactorYoY',
    '环比客座%': 'loadFactorMoM',
    '历史T-7客座%': 'loadFactorT7',
    '历史T-15客座%': 'loadFactorT15',
    '同比执行率%': 'execRateYoY',
    '环比执行率%': 'execRateMoM',
    '近30日取消率%': 'cancelRateT30',
    '历史同期取消率%': 'cancelRateYoY',
    '是否取消': 'is_cancel',
}
train_df = train_df.rename(columns=col_map)

# Load test data
test_df = pd.read_csv(PROJECT_DIR / "test_predictions.csv")

print(f"  Train data shape: {train_df.shape}")
print(f"  Test data shape: {test_df.shape}")

# ============================================================================
# 2. CREATE LABELS
# ============================================================================
print("\n2. Creating labels...")

# Train labels - convert various formats
train_df['label'] = train_df['is_cancel'].astype(str).str.lower().isin(['是', 'true', '1', 'yes']).astype(int)

# Test labels
test_df['label'] = (test_df['actual_label'] == '取消').astype(int)

print(f"  Train cancel rate: {train_df['label'].mean()*100:.2f}%")
print(f"  Test cancel rate: {test_df['label'].mean()*100:.2f}%")

# ============================================================================
# 3. FIX: USE ONLY GENERALIZABLE FEATURES (NO SEGMENT ONE-HOT!)
# ============================================================================
print("\n3. Selecting generalizable features (NO segment one-hot)...")

# Core features that generalize across segments
feature_cols = [
    'seatNum',      # Aircraft size
    'advDays',      # Advance booking days
    'bkdNum',       # Booked passengers
    'loadFactor',   # Load factor %
    'tktPrice',     # Ticket price
    'estIncome',    # Estimated income
    'estCost',      # Estimated cost
    'estMargContr', # Estimated margin
    'loadFactorYoY',  # YoY load factor
    'loadFactorMoM',  # MoM load factor
    'loadFactorT7',   # T-7 load factor
    'loadFactorT15',  # T-15 load factor
    'execRateYoY',    # YoY execution rate
    'execRateMoM',    # MoM execution rate
    'cancelRateT30',  # 30-day cancel rate
    'cancelRateYoY',  # YoY cancel rate
]

# Add derived features
def add_derived_features(df):
    df = df.copy()

    # Convert to numeric
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Boolean features
    df['hasPolicy_num'] = df['hasPolicy'].astype(str).str.lower().isin(['是', 'true', '1', 'yes']).astype(float)
    df['isExclusive_num'] = df['isExclusive'].astype(str).str.lower().isin(['是', 'true', '1', 'yes']).astype(float)

    # Derived features
    df['load_vs_capacity'] = df['bkdNum'] / (df['seatNum'] + 1)
    df['revenue_per_seat'] = df['estIncome'] / (df['seatNum'] + 1)
    df['margin_ratio'] = df['estMargContr'] / (df['estIncome'] + 1)

    # Time features from depTime if available
    if 'depTime' in df.columns:
        df['dep_hour'] = pd.to_datetime(df['depTime'], format='%H:%M', errors='coerce').dt.hour
        df['dep_hour'] = df['dep_hour'].fillna(12)
        df['is_morning'] = (df['dep_hour'] < 12).astype(float)
        df['is_evening'] = (df['dep_hour'] >= 18).astype(float)

    return df

train_df = add_derived_features(train_df)
test_df = add_derived_features(test_df)

# Final feature list
final_features = feature_cols + [
    'hasPolicy_num', 'isExclusive_num',
    'load_vs_capacity', 'revenue_per_seat', 'margin_ratio',
    'dep_hour', 'is_morning', 'is_evening'
]

# Filter to available features
available_train = [f for f in final_features if f in train_df.columns]
available_test = [f for f in final_features if f in test_df.columns]
final_features = list(set(available_train) & set(available_test))

print(f"  Using {len(final_features)} generalizable features")
print(f"  Features: {final_features}")

# ============================================================================
# 4. FIX: TIME-BASED SPLIT (NO DATA LEAKAGE!)
# ============================================================================
print("\n4. Time-based train/validation split...")

# Convert dates
train_df['fdate'] = pd.to_datetime(train_df['fdate'], errors='coerce')
train_df = train_df.dropna(subset=['fdate'])

# Sort by date
train_df = train_df.sort_values('fdate').reset_index(drop=True)

# Time-based split: Use last 20% of time period for validation
split_idx = int(len(train_df) * 0.8)
train_data = train_df.iloc[:split_idx].copy()
val_data = train_df.iloc[split_idx:].copy()

print(f"  Train period: {train_data['fdate'].min().date()} to {train_data['fdate'].max().date()}")
print(f"  Val period: {val_data['fdate'].min().date()} to {val_data['fdate'].max().date()}")
print(f"  Train samples: {len(train_data)}, Val samples: {len(val_data)}")

# ============================================================================
# 5. FIX: HANDLE CLASS IMBALANCE WITH SYNTHETIC CANCELS
# ============================================================================
print("\n5. Handling class imbalance...")

train_cancel_rate = train_data['label'].mean()
print(f"  Original train cancel rate: {train_cancel_rate*100:.2f}%")

# If cancel rate is too low, use class weights instead of oversampling
if train_cancel_rate < 0.01:
    print("  WARNING: Very few cancel samples in training data!")
    print("  Using heavy class weights to compensate...")
    # Calculate weight to make effective cancel rate ~10%
    pos_weight = (1 - 0.1) / 0.1 * (train_cancel_rate / (1 - train_cancel_rate + 1e-8))
    pos_weight = min(pos_weight, 20)  # Cap at 20x
else:
    pos_weight = (1 - train_cancel_rate) / (train_cancel_rate + 1e-8)
    pos_weight = min(pos_weight, 10)  # Cap at 10x

print(f"  Using pos_weight: {pos_weight:.2f}")

# ============================================================================
# 6. PREPARE TENSORS
# ============================================================================
print("\n6. Preparing tensors...")

def prepare_features(df, features):
    X = df[features].copy()
    X = X.fillna(0).values.astype(np.float32)
    return X

X_train = prepare_features(train_data, final_features)
y_train = train_data['label'].values.astype(np.float32)

X_val = prepare_features(val_data, final_features)
y_val = val_data['label'].values.astype(np.float32)

X_test = prepare_features(test_df, final_features)
y_test = test_df['label'].values.astype(np.float32)

# Standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print(f"  X_train shape: {X_train.shape}")
print(f"  X_val shape: {X_val.shape}")
print(f"  X_test shape: {X_test.shape}")

# Convert to tensors
train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test))

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# ============================================================================
# 7. DEFINE IMPROVED MODEL
# ============================================================================
print("\n7. Defining improved model...")

class ImprovedMLP(nn.Module):
    """MLP with better regularization and calibration"""
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], dropout=0.3):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.LeakyReLU(0.1),
                nn.Dropout(dropout)
            ])
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.network(x).squeeze()

# Create model
input_dim = X_train.shape[1]
model = ImprovedMLP(input_dim, hidden_dims=[128, 64, 32], dropout=0.4)

print(f"  Model architecture: {input_dim} -> [128, 64, 32] -> 1")
print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# 8. TRAINING WITH WEIGHTED LOSS
# ============================================================================
print("\n8. Training model...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Using device: {device}")

model = model.to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

best_val_auc = 0
best_model_state = None
patience_counter = 0
max_patience = 15

for epoch in range(100):
    # Training
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        train_loss += loss.item()

    # Validation
    model.eval()
    val_preds = []
    val_labels = []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            outputs = torch.sigmoid(model(X_batch))
            val_preds.extend(outputs.cpu().numpy())
            val_labels.extend(y_batch.numpy())

    val_preds = np.array(val_preds)
    val_labels = np.array(val_labels)

    # Handle case where validation has no positive samples
    if val_labels.sum() > 0:
        val_auc = roc_auc_score(val_labels, val_preds)
    else:
        val_auc = 0.5

    scheduler.step(val_auc)

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        best_model_state = model.state_dict().copy()
        patience_counter = 0
    else:
        patience_counter += 1

    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}: Train Loss={train_loss/len(train_loader):.4f}, Val AUC={val_auc:.4f}, Best={best_val_auc:.4f}")

    if patience_counter >= max_patience:
        print(f"  Early stopping at epoch {epoch+1}")
        break

# Load best model
model.load_state_dict(best_model_state)
print(f"\n  Best validation AUC: {best_val_auc:.4f}")

# ============================================================================
# 9. TEMPERATURE SCALING FOR CALIBRATION
# ============================================================================
print("\n9. Calibrating probabilities with temperature scaling...")

class TemperatureScaling:
    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits, labels):
        """Find optimal temperature"""
        from scipy.optimize import minimize_scalar

        def nll_loss(T):
            probs = 1 / (1 + np.exp(-logits / T))
            probs = np.clip(probs, 1e-7, 1 - 1e-7)
            return -np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))

        result = minimize_scalar(nll_loss, bounds=(0.1, 10), method='bounded')
        self.temperature = result.x
        return self

    def transform(self, logits):
        return 1 / (1 + np.exp(-logits / self.temperature))

# Get validation logits
model.eval()
val_logits = []
with torch.no_grad():
    for X_batch, _ in val_loader:
        X_batch = X_batch.to(device)
        logits = model(X_batch)
        val_logits.extend(logits.cpu().numpy())

val_logits = np.array(val_logits)

# Fit temperature scaling
temp_scaler = TemperatureScaling()
if val_labels.sum() > 0:
    temp_scaler.fit(val_logits, val_labels)
    print(f"  Optimal temperature: {temp_scaler.temperature:.4f}")
else:
    print("  Skipping calibration (no positive samples in validation)")

# ============================================================================
# 10. EVALUATE ON TEST SET
# ============================================================================
print("\n10. Evaluating on test set...")

model.eval()
test_logits = []
with torch.no_grad():
    for X_batch, _ in test_loader:
        X_batch = X_batch.to(device)
        logits = model(X_batch)
        test_logits.extend(logits.cpu().numpy())

test_logits = np.array(test_logits)
test_probs = temp_scaler.transform(test_logits)

# Calculate metrics
test_auc = roc_auc_score(y_test, test_probs)
test_preds = (test_probs >= 0.5).astype(int)
test_acc = accuracy_score(y_test, test_preds)
test_prec = precision_score(y_test, test_preds, zero_division=0)
test_rec = recall_score(y_test, test_preds, zero_division=0)
test_f1 = f1_score(y_test, test_preds, zero_division=0)

print(f"\n  TEST SET RESULTS:")
print(f"  {'='*50}")
print(f"  AUC:       {test_auc:.4f}")
print(f"  Accuracy:  {test_acc:.4f}")
print(f"  Precision: {test_prec:.4f}")
print(f"  Recall:    {test_rec:.4f}")
print(f"  F1 Score:  {test_f1:.4f}")

# ============================================================================
# 11. RISK LEVEL ANALYSIS
# ============================================================================
print("\n11. Risk level analysis...")

# Define risk thresholds based on percentiles
low_thresh = np.percentile(test_probs, 70)
high_thresh = np.percentile(test_probs, 95)

test_df['fixed_pred_prob'] = test_probs
test_df['fixed_risk_level'] = pd.cut(
    test_probs,
    bins=[-np.inf, low_thresh, high_thresh, np.inf],
    labels=['Low', 'Medium', 'High']
)

print(f"\n  Risk Thresholds: Low < {low_thresh:.4f} < Medium < {high_thresh:.4f} < High")
print(f"\n  Risk Level Analysis:")
print(f"  {'Level':<10} {'Samples':>10} {'Cancels':>10} {'Rate':>10} {'AvgProb':>10}")
print(f"  {'-'*55}")

for level in ['Low', 'Medium', 'High']:
    mask = test_df['fixed_risk_level'] == level
    samples = mask.sum()
    cancels = test_df.loc[mask, 'label'].sum()
    rate = cancels / samples * 100 if samples > 0 else 0
    avg_prob = test_df.loc[mask, 'fixed_pred_prob'].mean() * 100
    print(f"  {level:<10} {samples:>10} {cancels:>10} {rate:>9.2f}% {avg_prob:>9.2f}%")

# ============================================================================
# 12. SAVE MODEL AND PREDICTIONS
# ============================================================================
print("\n12. Saving model and predictions...")

# Save model
model_save = {
    'model_state_dict': model.state_dict(),
    'input_dim': input_dim,
    'hidden_dims': [128, 64, 32],
    'dropout': 0.4,
    'features': final_features,
    'scaler_mean': scaler.mean_.tolist(),
    'scaler_std': scaler.scale_.tolist(),
    'temperature': temp_scaler.temperature,
    'low_threshold': float(low_thresh),
    'high_threshold': float(high_thresh),
    'test_auc': test_auc,
    'val_auc': best_val_auc,
}

torch.save(model_save, MODELS_DIR / 'fixed_model.pt')
print(f"  Model saved to: {MODELS_DIR / 'fixed_model.pt'}")

# Save predictions
test_df[['id', 'segment', 'actual_label', 'fixed_pred_prob', 'fixed_risk_level']].to_csv(
    PROJECT_DIR / 'test_predictions_fixed.csv', index=False
)
print(f"  Predictions saved to: {PROJECT_DIR / 'test_predictions_fixed.csv'}")

# ============================================================================
# 13. COMPARISON WITH OLD MODELS
# ============================================================================
print("\n" + "="*80)
print("COMPARISON: Fixed Model vs Original Models")
print("="*80)

print(f"\n{'Model':<20} {'Val AUC':>10} {'Test AUC':>10} {'Improvement':>12}")
print("-"*55)
print(f"{'Original MLP':<20} {'0.9790':>10} {'0.5867':>10} {'-':>12}")
print(f"{'Original Business':<20} {'0.9520':>10} {'0.5860':>10} {'-':>12}")
print(f"{'Fixed Model':<20} {best_val_auc:>10.4f} {test_auc:>10.4f} {test_auc-0.5867:>+11.4f}")

print("\n" + "="*80)
print("TRAINING COMPLETE!")
print("="*80)
