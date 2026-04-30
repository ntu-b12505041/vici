# -*- coding: utf-8 -*-
"""
Quantitative Machine Learning Pipeline
Includes feature engineering, custom time-series cross-validation, and multiple model trials 
(ElasticNet, LightGBM, TabNet, Supervised DAE, and Multi-Task Learning).
"""

import warnings
import numpy as np
import pandas as pd

# Machine Learning & Deep Learning Libraries
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Scikit-Learn Modules
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder, SplineTransformer, LabelEncoder
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV

# TabNet Modules
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetRegressor

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ==========================================
# 1. Data Loading & Exploratory Data Analysis
# ==========================================
print("===== 1. Data Loading & EDA =====")
train_data = pd.read_feather("./sample_data/train_data.fth")
test_data = pd.read_feather("./sample_data/test_data.fth")

print(f"Training Set Shape: {train_data.shape}") # Expected: (110000, 60)
print(f"Testing Set Shape: {test_data.shape}")   # Expected: (10000, 59)

# Basic Exploratory Data Analysis
print("\nPreview of Training Data:")
print(train_data.head())

print("\nRandom Sample (5 rows) to observe different time periods and industry codes:")
print(train_data.sample(5))

print("\nStatistical Summary of Numerical Features:")
print(train_data.describe().T)

print("\nDistribution of Industry Codes:")
print(train_data['code'].value_counts())

print("\nDate Range Information:")
print(f"Total unique trading days: {train_data['date'].nunique()}")
print(f"Date range: {train_data['date'].min()} to {train_data['date'].max()}")

print("\nMaximum Micro-timestamp per Day (Top 10):")
print(train_data.groupby('date')['timestamp'].max().head(10))

missing_values = train_data.isnull().sum()
print("\nColumns with Missing Values:")
print(missing_values[missing_values > 0])

# ==========================================
# 2. Base Feature Engineering
# ==========================================
print("\n===== 2. Base Feature Engineering =====")
num_features = [f"feature_{i}" for i in range(1, 57)]

def preprocess_features(df):
    """
    Clips numerical features to remove extreme outliers and 
    adds relative time (sine/cosine) features to capture intra-day seasonality.
    """
    df_processed = df.copy()
    # Clip extreme values for stability
    df_processed[num_features] = df_processed[num_features].clip(-5, 5)
    
    # Calculate relative time within each day
    max_time_per_date = df_processed.groupby('date')['timestamp'].transform('max')
    df_processed['relative_time'] = df_processed['timestamp'] / (max_time_per_date + 1e-9)
    
    # Cyclical encoding for relative time
    df_processed['time_sin'] = np.sin(df_processed['relative_time'] * 2 * np.pi)
    df_processed['time_cos'] = np.cos(df_processed['relative_time'] * 2 * np.pi)
    
    return df_processed

X_train_base = preprocess_features(train_data)
X_test_base = preprocess_features(test_data)
y_train = train_data['y'].values

# --- Periodic Spline Features ---
print("Generating Periodic Spline Features...")
spline = SplineTransformer(n_knots=4, degree=3, extrapolation='periodic', include_bias=False)
spline_train = spline.fit_transform(X_train_base[['relative_time']])
spline_test = spline.transform(X_test_base[['relative_time']])

spline_cols = [f"spline_{i}" for i in range(spline_train.shape[1])]
df_spline_train = pd.DataFrame(spline_train, columns=spline_cols, index=X_train_base.index)
df_spline_test = pd.DataFrame(spline_test, columns=spline_cols, index=X_test_base.index)

X_train_base = pd.concat([X_train_base, df_spline_train], axis=1)
X_test_base = pd.concat([X_test_base, df_spline_test], axis=1)

# Define final columns (with and without temporal tags)
final_feature_cols_no_time = num_features + ['time_sin'] + spline_cols + ['code']
final_feature_cols_with_time = ['date', 'timestamp'] + num_features + ['time_sin'] + spline_cols + ['code']

X_train_final = X_train_base[final_feature_cols_no_time]
X_test_final = X_test_base[final_feature_cols_no_time]

X_train_final_data = X_train_base[final_feature_cols_with_time]
X_test_final_data = X_test_base[final_feature_cols_with_time]

# ==========================================
# 3. Time-Based Train/Validation Split
# ==========================================
print("\n===== 3. Time-Based Split (80/20) =====")
max_date = train_data['date'].max()
split_date = int(max_date * 0.8)

# Create masks based on the 80th percentile of time
train_mask = train_data['date'] <= split_date
val_mask = train_data['date'] > split_date

X_train_split = X_train_final[train_mask]
y_train_split = y_train[train_mask]

X_val_split = X_train_final[val_mask]
y_val_split = y_train[val_mask]

# Extract dates strictly for the custom Cross-Validation strategy
groups_train_split = train_data.loc[train_mask, 'date'].values

print(f"Train Set Size: {X_train_split.shape[0]} rows (Date 0 ~ {split_date})")
print(f"Val Set Size:   {X_val_split.shape[0]} rows (Date {split_date + 1} ~ {max_date})")

# ==========================================
# Purged Date Time-Series Split Class
# ==========================================
class PurgedDateTimeSeriesSplit:
    """
    Custom Cross-Validation generator that implements an embargo and horizon 
    to strictly prevent forward-looking bias (data leakage) in time-series models.
    """
    def __init__(self, dates, n_splits=5, horizon_days=1, embargo_days=1):
        self.dates = np.array(dates)
        self.n_splits = n_splits
        self.horizon_days = horizon_days
        self.embargo_days = embargo_days

    def split(self, X, y=None, groups=None):
        dates = self.dates
        unique_dates = np.sort(np.unique(dates))
        n_dates = len(unique_dates)
        val_size = n_dates // (self.n_splits + 1)

        for i in range(self.n_splits):
            val_end_idx = n_dates - (self.n_splits - 1 - i) * val_size
            val_start_idx = val_end_idx - val_size

            val_dates = unique_dates[val_start_idx : val_end_idx]
            train_end_date = val_dates[0] - self.horizon_days - self.embargo_days
            train_dates = unique_dates[unique_dates <= train_end_date]

            train_idx = np.where(np.isin(dates, train_dates))[0]
            val_idx = np.where(np.isin(dates, val_dates))[0]

            yield train_idx, val_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

# Instantiate Custom CV with the extracted dates
custom_cv = PurgedDateTimeSeriesSplit(
    dates=groups_train_split,
    n_splits=5,
    horizon_days=1,
    embargo_days=1
)

# ==========================================
# TRIAL 1: ElasticNet Pipeline
# ==========================================
print("\n===== Trial 1: ElasticNet Pipeline =====")
pipeline = Pipeline([
    ('target_encoder', TargetEncoder(smooth="auto", target_type="continuous")),
    ('scaler', StandardScaler()),
    ('elastic_net', ElasticNetCV(
        l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1],
        cv=custom_cv,
        n_jobs=-1,
        random_state=42
    ))
])

print("Training Trial 1 Model...")
pipeline.fit(X_train_split, y_train_split)

y_val_pred = pipeline.predict(X_val_split)
val_mse = mean_squared_error(y_val_split, y_val_pred)
print(f"Trial 1 Validation MSE: {val_mse:.5f}")

trial_1_predictions = pipeline.predict(X_test_final)

# Initialize output DataFrame
submission_df = pd.DataFrame({
    'index': range(len(trial_1_predictions)),
    'trial_1': trial_1_predictions
})
print("Trial 1 predictions added to submission matrix.")

# ==========================================
# TRIAL 2: LightGBM with Rolling Features
# ==========================================
print("\n===== Trial 2: LightGBM with Rolling Features =====")
X_train_final_data['code'] = X_train_final_data['code'].astype('category')
X_test_final_data['code'] = X_test_final_data['code'].astype('category')

def add_rolling_features(df, features_to_roll, window_size=5):
    """
    Computes rolling mean and standard deviation. 
    Strictly sorts by time to ensure historical realism without look-ahead bias.
    """
    df_rolled = df.sort_values(by=['date', 'code', 'timestamp']).copy()
    grouped = df_rolled.groupby(['date', 'code'])[features_to_roll]

    roll_mean = grouped.rolling(window=window_size, min_periods=1).mean().reset_index(level=[0,1], drop=True)
    roll_std = grouped.rolling(window=window_size, min_periods=1).std().reset_index(level=[0,1], drop=True).fillna(0)

    for col in features_to_roll:
        df_rolled[f'{col}_roll_mean'] = roll_mean[col]
        df_rolled[f'{col}_roll_std'] = roll_std[col]

    return df_rolled.sort_index()

# Correlation-Based Feature Selection
print("Performing Pearson Correlation analysis on the training set...")
train_only_data = train_data[train_mask]
correlations = train_only_data[num_features].apply(lambda col: col.corr(train_only_data['y']))
top_10_features = correlations.abs().sort_values(ascending=False).head(10).index.tolist()

X_train_rolled = add_rolling_features(X_train_final_data, top_10_features, window_size=5)
X_test_rolled = add_rolling_features(X_test_final_data, top_10_features, window_size=5)

# Drop temporal metadata to force model to learn market structure rather than memorizing dates
cols_to_drop = ['y', 'date', 'timestamp']
train_dates_array = X_train_rolled.loc[train_mask, 'date'].values

X_train_t2 = X_train_rolled[train_mask].drop(columns=[c for c in cols_to_drop if c in X_train_rolled.columns])
y_train_t2 = y_train[train_mask]
X_val_t2 = X_train_rolled[val_mask].drop(columns=[c for c in cols_to_drop if c in X_train_rolled.columns])
y_val_t2 = y_train[val_mask]
X_test_t2 = X_test_rolled.drop(columns=[c for c in cols_to_drop if c in X_test_rolled.columns])

# Remove duplicated columns if any
X_train_t2 = X_train_t2.loc[:, ~X_train_t2.columns.duplicated()]
X_val_t2 = X_val_t2.loc[:, ~X_val_t2.columns.duplicated()]
X_test_t2 = X_test_t2.loc[:, ~X_test_t2.columns.duplicated()]

# Hyperparameter search with Custom CV
custom_cv_lgb = PurgedDateTimeSeriesSplit(dates=train_dates_array, n_splits=3, horizon_days=1, embargo_days=1)

base_lgb = lgb.LGBMRegressor(objective='huber', alpha=1.2, random_state=42, n_jobs=-1)
param_dist = {
    'learning_rate': [0.01, 0.05, 0.1],
    'num_leaves': [31, 63, 127],
    'min_data_in_leaf': [150],
    'n_estimators': [500]
}

print("Running RandomizedSearchCV for LightGBM...")
random_search = RandomizedSearchCV(
    estimator=base_lgb,
    param_distributions=param_dist,
    n_iter=5,
    scoring='neg_mean_squared_error',
    cv=custom_cv_lgb,
    verbose=0,
    random_state=42
)
random_search.fit(X_train_t2, y_train_t2)
best_params = random_search.best_params_

print("Training final LightGBM model with Early Stopping...")
final_lgb_model = lgb.LGBMRegressor(
    objective='huber',
    alpha=1.2,
    random_state=42,
    n_jobs=-1,
    **{k: v for k, v in best_params.items() if k != 'n_estimators'},
    n_estimators=2000
)

final_lgb_model.fit(
    X_train_t2, y_train_t2,
    eval_set=[(X_val_t2, y_val_t2)],
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
)

trial_2_predictions = final_lgb_model.predict(X_test_t2)
submission_df['trial_2'] = trial_2_predictions

# ==========================================
# TRIAL 3: TabNet Semi-Supervised
# ==========================================
print("\n===== Trial 3: TabNet Semi-Supervised Model =====")
le = LabelEncoder()
all_codes = pd.concat([X_train_final_data['code'], X_test_final_data['code']], axis=0).astype(str)
le.fit(all_codes)

cols_to_drop_tab = ['date', 'timestamp']
features_tab = [c for c in X_train_final_data.columns if c not in cols_to_drop_tab]

X_train_tab = X_train_final_data[features_tab].copy()
X_test_tab = X_test_final_data[features_tab].copy()

X_train_tab['code'] = le.transform(X_train_tab['code'].astype(str))
X_test_tab['code'] = le.transform(X_test_tab['code'].astype(str))

cat_idxs = [X_train_tab.columns.get_loc('code')]
cat_dims = [len(le.classes_)]
cat_emb_dim = [4]

X_train_split_tab = X_train_tab[train_mask].values
y_train_split_tab = y_train[train_mask].reshape(-1, 1)
X_val_split_tab = X_train_tab[val_mask].values
y_val_split_tab = y_train[val_mask].reshape(-1, 1)
X_test_tab_np = X_test_tab.values

print("Phase 1: Semi-supervised Self-Pretraining")
unsupervised_data = np.vstack([X_train_tab.values, X_test_tab_np])
unsupervised_model = TabNetPretrainer(
    cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=cat_emb_dim,
    optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=2e-2),
    mask_type='entmax', device_name='auto'
)

unsupervised_model.fit(
    X_train=unsupervised_data, eval_set=[unsupervised_data],
    max_epochs=30, patience=5, batch_size=2048, virtual_batch_size=256,
    num_workers=0, drop_last=False, pretraining_ratio=0.2
)

print("Phase 2: Supervised Fine-Tuning")
tabnet_regressor = TabNetRegressor(
    cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=cat_emb_dim,
    optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=1e-2),
    scheduler_params={"step_size":10, "gamma":0.9}, scheduler_fn=torch.optim.lr_scheduler.StepLR,
    mask_type='entmax', device_name='auto'
)

tabnet_regressor.fit(
    X_train=X_train_split_tab, y_train=y_train_split_tab,
    eval_set=[(X_val_split_tab, y_val_split_tab)],
    eval_name=['val'], eval_metric=['mse', 'mae'],
    max_epochs=100, patience=15, batch_size=2048, virtual_batch_size=256,
    num_workers=0, drop_last=False, from_unsupervised=unsupervised_model
)

trial_3_predictions = tabnet_regressor.predict(X_test_tab_np).flatten()
submission_df['trial_3'] = trial_3_predictions

# ==========================================
# TRIAL 4: Supervised Denoising Autoencoder (DAE)
# ==========================================
print("\n===== Trial 4: PyTorch Supervised DAE =====")
features_t4 = [f"feature_{i}" for i in range(1, 57)] + ['relative_time']

X_train_t4 = X_train_base[features_t4].values
X_test_t4_np = X_test_base[features_t4].values

X_train_split_t4 = X_train_t4[train_mask]
y_train_split_t4 = y_train[train_mask].reshape(-1, 1)
X_val_split_t4 = X_train_t4[val_mask]
y_val_split_t4 = y_train[val_mask].reshape(-1, 1)

X_train_tensor = torch.tensor(X_train_split_t4, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_split_t4, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val_split_t4, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val_split_t4, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_t4_np, dtype=torch.float32)

batch_size = 1024
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

class NoiseInjector(nn.Module):
    """Injects Gaussian and Swap noise to create robustness during encoding."""
    def __init__(self, noise_level=0.1, swap_prob=0.1):
        super().__init__()
        self.noise_level = noise_level
        self.swap_prob = swap_prob

    def forward(self, x):
        if self.training:
            noise = torch.randn_like(x) * self.noise_level
            x_noisy = x + noise
            swap_mask = torch.rand_like(x) < self.swap_prob
            idx = torch.randperm(x.size(0))
            x_noisy = torch.where(swap_mask, x[idx], x_noisy)
            return x_noisy
        return x

class SupervisedDAE(nn.Module):
    def __init__(self, input_dim, bottleneck_dim=16):
        super().__init__()
        self.noise = NoiseInjector(noise_level=0.1, swap_prob=0.1)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.BatchNorm1d(32), nn.Mish(),
            nn.Linear(32, bottleneck_dim), nn.BatchNorm1d(bottleneck_dim), nn.Mish()
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 32), nn.BatchNorm1d(32), nn.Mish(),
            nn.Linear(32, input_dim)
        )
        self.regressor = nn.Sequential(nn.Linear(bottleneck_dim, 1))
        
    def forward(self, x):
        x_noisy = self.noise(x)
        latent_features = self.encoder(x_noisy)
        reconstructed_x = self.decoder(latent_features)
        y_pred = self.regressor(latent_features)
        return reconstructed_x, y_pred

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dae_model = SupervisedDAE(input_dim=X_train_tensor.shape[1]).to(device)

criterion_recon = nn.MSELoss()
criterion_reg = nn.HuberLoss()
optimizer_dae = optim.AdamW(dae_model.parameters(), lr=1e-3, weight_decay=1e-4)
alpha = 0.5
epochs = 30

for epoch in range(epochs):
    dae_model.train()
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer_dae.zero_grad()
        recon_X, pred_y = dae_model(batch_X)
        
        # Dual-objective Loss Formulation
        loss = alpha * criterion_recon(recon_X, batch_X) + (1 - alpha) * criterion_reg(pred_y, batch_y)
        loss.backward()
        optimizer_dae.step()

dae_model.eval()
with torch.no_grad():
    _, pred_t4 = dae_model(X_test_tensor.to(device))
    submission_df['trial_4'] = pred_t4.cpu().numpy().flatten()

# ==========================================
# TRIAL 5: Multi-Task Learning (MTL) 
# ==========================================
print("\n===== Trial 5: Multi-Task Learning (MTL) =====")
y_cls_full = le.transform(train_data['code'].astype(str))
y_cls_train_tensor = torch.tensor(y_cls_full[train_mask], dtype=torch.long)
y_cls_val_tensor = torch.tensor(y_cls_full[val_mask], dtype=torch.long)

train_dataset_t5 = TensorDataset(X_train_tensor, y_train_tensor, y_cls_train_tensor)
val_dataset_t5 = TensorDataset(X_val_tensor, y_val_tensor, y_cls_val_tensor)
train_loader_t5 = DataLoader(train_dataset_t5, batch_size=batch_size, shuffle=True)
val_loader_t5 = DataLoader(val_dataset_t5, batch_size=batch_size, shuffle=False)

# Inverse square root weights to handle severe class imbalance
class_counts = np.maximum(np.bincount(y_cls_full[train_mask], minlength=len(le.classes_)), 1)
smoothed_weights = 1.0 / np.sqrt(class_counts)
smoothed_weights = smoothed_weights / np.sum(smoothed_weights) * len(smoothed_weights)
weight_tensor = torch.tensor(smoothed_weights, dtype=torch.float32).to(device)

class MultiTaskNet(nn.Module):
    """Predicts target variable (regression) whilst predicting industry code (classification)."""
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.Mish(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.Mish()
        )
        self.reg_head = nn.Sequential(nn.Linear(32, 16), nn.Mish(), nn.Linear(16, 1))
        self.cls_head = nn.Sequential(nn.Linear(32, 16), nn.Mish(), nn.Linear(16, num_classes))

    def forward(self, x):
        shared_feat = self.shared(x)
        return self.reg_head(shared_feat), self.cls_head(shared_feat)

mtl_model = MultiTaskNet(input_dim=X_train_tensor.shape[1], num_classes=len(le.classes_)).to(device)
criterion_cls = nn.CrossEntropyLoss(weight=weight_tensor)
optimizer_mtl = optim.AdamW(mtl_model.parameters(), lr=1e-3, weight_decay=1e-4)

alpha_mtl = 0.7

for epoch in range(epochs):
    mtl_model.train()
    for b_X, b_y_reg, b_y_cls in train_loader_t5:
        b_X, b_y_reg, b_y_cls = b_X.to(device), b_y_reg.to(device), b_y_cls.to(device)
        optimizer_mtl.zero_grad()
        
        pred_reg, pred_cls = mtl_model(b_X)
        loss = alpha_mtl * criterion_reg(pred_reg, b_y_reg) + (1 - alpha_mtl) * criterion_cls(pred_cls, b_y_cls)
        loss.backward()
        optimizer_mtl.step()

mtl_model.eval()
with torch.no_grad():
    pred_t5, _ = mtl_model(X_test_tensor.to(device))
    submission_df['trial_5'] = pred_t5.cpu().numpy().flatten()

# ==========================================
# FINAL OUTPUT
# ==========================================
print("\n===== FINAL PREDICTIONS PREVIEW =====")
print(submission_df.head())

submission_df.to_csv('predictions.csv', index=False)
print("\nExported successful independent trials directly to predictions.csv!")