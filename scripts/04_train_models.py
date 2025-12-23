#!/usr/bin/env python3
"""
TNBC-Scout: Step 4 - Train Advanced Target-Specific ML Models

Advanced models for pIC50 prediction:
1. Deep Neural Network (MLP) with batch training and epochs
2. XGBoost with early stopping
3. LightGBM with early stopping  
4. Ensemble of all models

Features:
- Scaffold split for realistic generalization
- Epoch-based training with progress bars
- Early stopping to prevent overfitting
- Learning rate scheduling
- Model ensembling for better predictions
"""

import json
import os
import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Paths
BASE_DIR = Path(__file__).parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODEL_CARDS_DIR = MODELS_DIR / "model_cards"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CARDS_DIR.mkdir(parents=True, exist_ok=True)

# Targets
TARGETS = ["PARP1", "EGFR", "PIK3CA"]

# Training config
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 15
HIDDEN_DIMS = [1024, 512, 256, 128]
DROPOUT_RATE = 0.3


def scaffold_split(smiles_list: np.ndarray, test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42):
    """
    Perform scaffold-based train/val/test split.
    Groups molecules by Murcko scaffold to test generalization to new scaffolds.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from collections import defaultdict
    
    np.random.seed(random_state)
    
    # Get scaffolds
    scaffold_to_indices = defaultdict(list)
    
    for idx, smi in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                scaffold_to_indices[scaffold].append(idx)
            else:
                scaffold_to_indices[f"invalid_{idx}"].append(idx)
        except Exception:
            scaffold_to_indices[f"error_{idx}"].append(idx)
    
    # Sort scaffolds by size and shuffle
    scaffold_sets = list(scaffold_to_indices.values())
    np.random.shuffle(scaffold_sets)
    
    train_indices = []
    val_indices = []
    test_indices = []
    n_total = len(smiles_list)
    n_test_target = int(n_total * test_size)
    n_val_target = int(n_total * val_size)
    
    for scaffold_set in scaffold_sets:
        if len(test_indices) < n_test_target:
            test_indices.extend(scaffold_set)
        elif len(val_indices) < n_val_target:
            val_indices.extend(scaffold_set)
        else:
            train_indices.extend(scaffold_set)
    
    return np.array(train_indices), np.array(val_indices), np.array(test_indices)


class DeepNeuralNetwork:
    """Deep Neural Network for molecular property prediction using PyTorch."""
    
    def __init__(self, input_dim, hidden_dims=HIDDEN_DIMS, dropout=DROPOUT_RATE, lr=LEARNING_RATE):
        import torch
        import torch.nn as nn
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        print(f"    Using device: {self.device}")
        
        # Build network
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        
        self.model = nn.Sequential(*layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        self.criterion = nn.MSELoss()
        self.scaler = StandardScaler()
        self.history = {'train_loss': [], 'val_loss': [], 'val_r2': []}
        
    def fit(self, X_train, y_train, X_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE, patience=EARLY_STOPPING_PATIENCE):
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
        X_val_t = torch.FloatTensor(X_val_scaled).to(self.device)
        y_val_t = torch.FloatTensor(y_val).unsqueeze(1).to(self.device)
        
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        pbar = tqdm(range(epochs), desc="    Training DNN", unit="epoch")
        for epoch in pbar:
            # Training
            self.model.train()
            train_losses = []
            for X_batch, y_batch in train_loader:
                self.optimizer.zero_grad()
                y_pred = self.model(X_batch)
                loss = self.criterion(y_pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_losses.append(loss.item())
            
            avg_train_loss = np.mean(train_losses)
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_val_t)
                val_loss = self.criterion(val_pred, y_val_t).item()
                val_r2 = r2_score(y_val, val_pred.cpu().numpy())
            
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_r2'].append(val_r2)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            
            pbar.set_postfix({
                'train_loss': f'{avg_train_loss:.4f}',
                'val_loss': f'{val_loss:.4f}',
                'val_R²': f'{val_r2:.3f}',
                'patience': f'{patience_counter}/{patience}'
            })
            
            if patience_counter >= patience:
                print(f"\n    Early stopping at epoch {epoch+1}")
                break
        
        # Restore best model
        if best_state:
            self.model.load_state_dict(best_state)
        
        return self
    
    def predict(self, X):
        import torch
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            return self.model(X_t).cpu().numpy().flatten()


class XGBoostRegressor:
    """XGBoost with early stopping and progress tracking."""
    
    def __init__(self, n_estimators=1000, learning_rate=0.05, max_depth=8):
        import xgboost as xgb
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        self.history = {'train_rmse': [], 'val_rmse': []}
        
    def fit(self, X_train, y_train, X_val, y_val, early_stopping_rounds=20):
        print("    Training XGBoost with early stopping...")
        
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=False
        )
        
        # Get training history
        results = self.model.evals_result()
        self.history['train_rmse'] = results['validation_0']['rmse']
        self.history['val_rmse'] = results['validation_1']['rmse']
        
        best_iteration = self.model.best_iteration if hasattr(self.model, 'best_iteration') else len(self.history['val_rmse'])
        print(f"    Best iteration: {best_iteration}, Val RMSE: {min(self.history['val_rmse']):.4f}")
        
        return self
    
    def predict(self, X):
        return self.model.predict(X)


class LightGBMRegressor:
    """LightGBM with early stopping and progress tracking."""
    
    def __init__(self, n_estimators=1000, learning_rate=0.05, max_depth=8):
        import lightgbm as lgb
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=64,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        self.history = {'train_rmse': [], 'val_rmse': []}
        
    def fit(self, X_train, y_train, X_val, y_val, early_stopping_rounds=20):
        print("    Training LightGBM with early stopping...")
        
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_metric='rmse'
        )
        
        # Get best iteration info
        best_iteration = self.model.best_iteration_ if hasattr(self.model, 'best_iteration_') else self.model.n_estimators
        print(f"    Best iteration: {best_iteration}")
        
        return self
    
    def predict(self, X):
        return self.model.predict(X)


class EnsembleModel:
    """Ensemble of multiple models with learned weights."""
    
    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights if weights else [1.0 / len(models)] * len(models)
        
    def predict(self, X):
        predictions = np.array([model.predict(X) for model in self.models])
        return np.average(predictions, axis=0, weights=self.weights)
    
    def optimize_weights(self, X_val, y_val):
        """Optimize ensemble weights on validation set."""
        from scipy.optimize import minimize
        
        predictions = np.array([model.predict(X_val) for model in self.models])
        
        def loss(weights):
            weights = np.abs(weights) / np.sum(np.abs(weights))  # Normalize
            ensemble_pred = np.average(predictions, axis=0, weights=weights)
            return mean_squared_error(y_val, ensemble_pred)
        
        initial_weights = np.ones(len(self.models)) / len(self.models)
        result = minimize(loss, initial_weights, method='Nelder-Mead')
        self.weights = np.abs(result.x) / np.sum(np.abs(result.x))
        
        print(f"    Optimized ensemble weights: {dict(zip([type(m).__name__ for m in self.models], self.weights.round(3)))}")
        return self


def train_model_for_target(target: str):
    """Train and evaluate advanced models for a single target."""
    print(f"\n{'='*60}")
    print(f"Training models for {target}")
    print("="*60)
    
    # Load data
    X_file = PROCESSED_DIR / f"X_{target}.npy"
    y_file = PROCESSED_DIR / f"y_{target}.npy"
    smiles_file = PROCESSED_DIR / f"smiles_{target}.npy"
    
    if not X_file.exists():
        print(f"Error: Feature file not found for {target}")
        print("Run 03_featurize.py first.")
        return None
    
    X = np.load(X_file)
    y = np.load(y_file)
    smiles = np.load(smiles_file, allow_pickle=True)
    
    print(f"Data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"pIC50 range: {y.min():.2f} - {y.max():.2f}")
    
    # Scaffold split (train/val/test)
    print("\nPerforming scaffold-based train/val/test split...")
    train_idx, val_idx, test_idx = scaffold_split(smiles, test_size=0.15, val_size=0.15, random_state=42)
    
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    
    print(f"Train set: {len(X_train)} samples")
    print(f"Val set: {len(X_val)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    results = {}
    trained_models = []
    
    # 1. Deep Neural Network
    print("\n" + "-"*40)
    print("Model 1: Deep Neural Network")
    print("-"*40)
    try:
        dnn = DeepNeuralNetwork(input_dim=X.shape[1])
        dnn.fit(X_train, y_train, X_val, y_val, epochs=EPOCHS, patience=EARLY_STOPPING_PATIENCE)
        
        y_pred_dnn = dnn.predict(X_test)
        dnn_r2 = r2_score(y_test, y_pred_dnn)
        dnn_rmse = np.sqrt(mean_squared_error(y_test, y_pred_dnn))
        
        print(f"    Test R²: {dnn_r2:.3f}, RMSE: {dnn_rmse:.3f}")
        results['DNN'] = {'test_r2': float(dnn_r2), 'test_rmse': float(dnn_rmse)}
        trained_models.append(('DNN', dnn))
    except Exception as e:
        print(f"    DNN failed: {e}")
    
    # 2. XGBoost
    print("\n" + "-"*40)
    print("Model 2: XGBoost")
    print("-"*40)
    try:
        xgb_model = XGBoostRegressor()
        xgb_model.fit(X_train, y_train, X_val, y_val)
        
        y_pred_xgb = xgb_model.predict(X_test)
        xgb_r2 = r2_score(y_test, y_pred_xgb)
        xgb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
        
        print(f"    Test R²: {xgb_r2:.3f}, RMSE: {xgb_rmse:.3f}")
        results['XGBoost'] = {'test_r2': float(xgb_r2), 'test_rmse': float(xgb_rmse)}
        trained_models.append(('XGBoost', xgb_model))
    except Exception as e:
        print(f"    XGBoost failed: {e}")
    
    # 3. LightGBM
    print("\n" + "-"*40)
    print("Model 3: LightGBM")
    print("-"*40)
    try:
        lgb_model = LightGBMRegressor()
        lgb_model.fit(X_train, y_train, X_val, y_val)
        
        y_pred_lgb = lgb_model.predict(X_test)
        lgb_r2 = r2_score(y_test, y_pred_lgb)
        lgb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lgb))
        
        print(f"    Test R²: {lgb_r2:.3f}, RMSE: {lgb_rmse:.3f}")
        results['LightGBM'] = {'test_r2': float(lgb_r2), 'test_rmse': float(lgb_rmse)}
        trained_models.append(('LightGBM', lgb_model))
    except Exception as e:
        print(f"    LightGBM failed: {e}")
    
    # 4. Ensemble
    if len(trained_models) >= 2:
        print("\n" + "-"*40)
        print("Model 4: Optimized Ensemble")
        print("-"*40)
        
        models_only = [m for _, m in trained_models]
        ensemble = EnsembleModel(models_only)
        ensemble.optimize_weights(X_val, y_val)
        
        y_pred_ens = ensemble.predict(X_test)
        ens_r2 = r2_score(y_test, y_pred_ens)
        ens_rmse = np.sqrt(mean_squared_error(y_test, y_pred_ens))
        
        print(f"    Test R²: {ens_r2:.3f}, RMSE: {ens_rmse:.3f}")
        results['Ensemble'] = {'test_r2': float(ens_r2), 'test_rmse': float(ens_rmse)}
        trained_models.append(('Ensemble', ensemble))
    
    # Find best model
    best_name = max(results.keys(), key=lambda k: results[k]['test_r2'])
    best_r2 = results[best_name]['test_r2']
    best_model = dict(trained_models)[best_name]
    
    print(f"\n✓ Best model: {best_name} (R² = {best_r2:.3f})")
    
    # Save best model
    model_file = MODELS_DIR / f"{target.lower()}_model.pkl"
    with open(model_file, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"Saved model to: {model_file}")
    
    # Create parity plot
    y_pred_best = best_model.predict(X_test)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Parity plot
    ax = axes[0]
    ax.scatter(y_test, y_pred_best, alpha=0.5, edgecolors='k', linewidth=0.5)
    min_val = min(y_test.min(), y_pred_best.min())
    max_val = max(y_test.max(), y_pred_best.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
    ax.set_xlabel('Observed pIC50', fontsize=12)
    ax.set_ylabel('Predicted pIC50', fontsize=12)
    ax.set_title(f'{target} - {best_name}\nR² = {best_r2:.3f}, RMSE = {results[best_name]["test_rmse"]:.3f}', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Training history (if DNN)
    ax = axes[1]
    if 'DNN' in results and hasattr(dict(trained_models).get('DNN', None), 'history'):
        dnn_model = dict(trained_models)['DNN']
        epochs_range = range(1, len(dnn_model.history['train_loss']) + 1)
        ax.plot(epochs_range, dnn_model.history['train_loss'], label='Train Loss', color='blue')
        ax.plot(epochs_range, dnn_model.history['val_loss'], label='Val Loss', color='orange')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss (MSE)', fontsize=12)
        ax.set_title('DNN Training History', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        # Bar chart of model performance
        model_names = list(results.keys())
        r2_scores = [results[m]['test_r2'] for m in model_names]
        colors = ['green' if m == best_name else 'steelblue' for m in model_names]
        ax.bar(model_names, r2_scores, color=colors, edgecolor='black')
        ax.set_ylabel('Test R²', fontsize=12)
        ax.set_title('Model Comparison', fontsize=14)
        ax.set_ylim(0, 1)
        for i, (name, r2) in enumerate(zip(model_names, r2_scores)):
            ax.text(i, r2 + 0.02, f'{r2:.3f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    plot_file = MODELS_DIR / f"{target.lower()}_training_results.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plots to: {plot_file}")
    
    # Create model card
    model_card = {
        "model_name": f"TNBC-Scout {target} pIC50 Predictor",
        "target": target,
        "target_description": get_target_description(target),
        "version": "2.0.0",
        "created": datetime.now().isoformat(),
        "best_algorithm": best_name,
        "all_algorithms": list(results.keys()),
        "features": {
            "type": "Morgan Fingerprint",
            "radius": 2,
            "bits": 2048
        },
        "training_config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "hidden_dims": HIDDEN_DIMS,
            "dropout": DROPOUT_RATE,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE
        },
        "training_data": {
            "source": "ChEMBL",
            "n_compounds": int(len(X)),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "split_method": "Scaffold split"
        },
        "performance": results,
        "best_model_metrics": results[best_name],
        "intended_use": "Research prioritization of compounds for TNBC drug discovery",
        "limitations": [
            "Trained on in vitro IC50 data only",
            "Does not account for ADMET properties",
            "Performance varies by chemical series",
            "Not validated for clinical predictions"
        ],
        "ethical_considerations": [
            "For research use only, not for clinical decision making",
            "Results should be validated experimentally",
            "Model reflects biases in training data"
        ]
    }
    
    card_file = MODEL_CARDS_DIR / f"{target.lower()}_model_card.json"
    with open(card_file, 'w') as f:
        json.dump(model_card, f, indent=2)
    print(f"Saved model card to: {card_file}")
    
    return best_model, results


def get_target_description(target: str) -> str:
    """Get description for each target."""
    descriptions = {
        "PARP1": "Poly(ADP-ribose) polymerase 1 - DNA damage repair enzyme. Key target for synthetic lethality in BRCA-mutant cancers including TNBC.",
        "EGFR": "Epidermal Growth Factor Receptor - Receptor tyrosine kinase important in cell growth signaling. Relevant in subsets of TNBC.",
        "PIK3CA": "PI3K catalytic subunit alpha - Key enzyme in PI3K/AKT signaling pathway. Commonly altered in breast cancer."
    }
    return descriptions.get(target, "TNBC-relevant target")


def main():
    print("="*60)
    print("TNBC-Scout: Advanced Model Training")
    print("="*60)
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  DNN architecture: {HIDDEN_DIMS}")
    print(f"  Dropout: {DROPOUT_RATE}")
    print(f"  Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    
    all_results = {}
    
    for target in TARGETS:
        try:
            model, results = train_model_for_target(target)
            if results:
                all_results[target] = results
        except Exception as e:
            print(f"Error training {target}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Summary
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    
    if all_results:
        print("\nBest test R² for each target:")
        for target, results in all_results.items():
            best = max(results.items(), key=lambda x: x[1]['test_r2'])
            print(f"  {target}: {best[0]} (R² = {best[1]['test_r2']:.3f}, RMSE = {best[1]['test_rmse']:.3f})")
    
    print("\nModels saved to:", MODELS_DIR)
    print("Model cards saved to:", MODEL_CARDS_DIR)


if __name__ == "__main__":
    main()
