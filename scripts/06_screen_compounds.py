#!/usr/bin/env python3
"""
TNBC-Scout: Screen New Compounds

Predict pIC50 activity for new compounds against TNBC targets:
- PARP1 (synthetic lethality in BRCA-mutant)
- EGFR (growth signaling)
- PIK3CA (PI3K pathway)

Usage:
    python 06_screen_compounds.py --smiles "CCO" "c1ccccc1"
    python 06_screen_compounds.py --file compounds.csv
    python 06_screen_compounds.py --interactive
"""

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit import DataStructs

# Suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "screening_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["PARP1", "EGFR", "PIK3CA"]

# Activity thresholds (pIC50)
ACTIVITY_THRESHOLDS = {
    "highly_active": 7.0,    # IC50 < 100 nM
    "active": 6.0,           # IC50 < 1 µM  
    "moderate": 5.0          # IC50 < 10 µM
}


# ============================================================
# Model Classes (needed for unpickling)
# ============================================================

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

class DeepNeuralNetwork:
    """Deep Neural Network for molecular property prediction using PyTorch."""
    
    def __init__(self, input_dim=2048, hidden_dims=[1024, 512, 256, 128], dropout=0.3, lr=0.001):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        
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
        self.scaler = StandardScaler()
        self.history = {'train_loss': [], 'val_loss': [], 'val_r2': []}
        
    def predict(self, X):
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            return self.model(X_t).cpu().numpy().flatten()


class XGBoostRegressor:
    """XGBoost wrapper for unpickling."""
    def __init__(self):
        self.model = None
        self.history = {}
    
    def predict(self, X):
        return self.model.predict(X)


class LightGBMRegressor:
    """LightGBM wrapper for unpickling."""
    def __init__(self):
        self.model = None
        self.history = {}
    
    def predict(self, X):
        return self.model.predict(X)


class EnsembleModel:
    """Ensemble of multiple models with learned weights."""
    def __init__(self, models=None, weights=None):
        self.models = models if models else []
        self.weights = weights if weights else [1.0 / max(len(self.models), 1)] * max(len(self.models), 1)
    
    def predict(self, X):
        predictions = np.array([model.predict(X) for model in self.models])
        return np.average(predictions, axis=0, weights=self.weights)


# ============================================================
# Feature Generation
# ============================================================

def smiles_to_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048):
    """Convert SMILES to Morgan fingerprint."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def calculate_properties(smiles: str):
    """Calculate drug-likeness properties."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    
    return {
        "MW": round(Descriptors.MolWt(mol), 1),
        "LogP": round(Descriptors.MolLogP(mol), 2),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "TPSA": round(Descriptors.TPSA(mol), 1),
        "RotBonds": Lipinski.NumRotatableBonds(mol),
        "Lipinski_Violations": sum([
            Descriptors.MolWt(mol) > 500,
            Descriptors.MolLogP(mol) > 5,
            Lipinski.NumHDonors(mol) > 5,
            Lipinski.NumHAcceptors(mol) > 10
        ])
    }


def get_activity_label(pic50: float) -> str:
    """Convert pIC50 to activity label."""
    if pic50 >= ACTIVITY_THRESHOLDS["highly_active"]:
        return "🟢 Highly Active"
    elif pic50 >= ACTIVITY_THRESHOLDS["active"]:
        return "🟡 Active"
    elif pic50 >= ACTIVITY_THRESHOLDS["moderate"]:
        return "🟠 Moderate"
    else:
        return "🔴 Inactive"


def pic50_to_ic50_range(pic50: float, std: float = 0.7) -> str:
    """Convert pIC50 ± std to IC50 range (accounts for model uncertainty)."""
    # Use model RMSE (~0.7) as default uncertainty if std not provided
    pic50_low = pic50 - std
    pic50_high = pic50 + std
    
    ic50_high_nm = 10 ** (9 - pic50_low)  # Lower pIC50 = higher IC50
    ic50_low_nm = 10 ** (9 - pic50_high)   # Higher pIC50 = lower IC50
    
    def format_ic50(ic50_nm):
        if ic50_nm < 1:
            return f"{ic50_nm*1000:.0f} pM"
        elif ic50_nm < 1000:
            return f"{ic50_nm:.0f} nM"
        elif ic50_nm < 1000000:
            return f"{ic50_nm/1000:.1f} µM"
        else:
            return f"{ic50_nm/1000000:.1f} mM"
    
    return f"{format_ic50(ic50_low_nm)}–{format_ic50(ic50_high_nm)}"


def pic50_to_ic50(pic50: float) -> str:
    """Convert pIC50 to human-readable IC50 point estimate."""
    ic50_nm = 10 ** (9 - pic50)  # Convert to nM
    if ic50_nm < 1:
        return f"{ic50_nm*1000:.0f} pM"
    elif ic50_nm < 1000:
        return f"{ic50_nm:.0f} nM"
    elif ic50_nm < 1000000:
        return f"{ic50_nm/1000:.1f} µM"
    else:
        return f"{ic50_nm/1000000:.1f} mM"


# ============================================================
# Applicability Domain
# ============================================================

# Cache for training fingerprints
_training_fps_cache = {}

def load_training_fingerprints(target: str):
    """Load training set fingerprints for similarity calculation."""
    if target in _training_fps_cache:
        return _training_fps_cache[target]
    
    smiles_file = BASE_DIR / "data" / "processed" / f"smiles_{target}.npy"
    if not smiles_file.exists():
        return None
    
    smiles_arr = np.load(smiles_file, allow_pickle=True)
    
    # Convert to RDKit fingerprints for fast similarity
    fps = []
    for smi in smiles_arr[:1000]:  # Use first 1000 for speed
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            fps.append(fp)
    
    _training_fps_cache[target] = fps
    return fps


def calculate_max_similarity(query_smiles: str, target: str) -> float:
    """Calculate max Tanimoto similarity to training set."""
    training_fps = load_training_fingerprints(target)
    if not training_fps:
        return -1.0
    
    query_mol = Chem.MolFromSmiles(query_smiles)
    if not query_mol:
        return -1.0
    
    query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=2048)
    
    similarities = DataStructs.BulkTanimotoSimilarity(query_fp, training_fps)
    return max(similarities) if similarities else 0.0


def get_confidence_label(max_sim: float, std_dev: float) -> str:
    """Get confidence label based on similarity and model agreement."""
    if max_sim < 0:
        return "⚠️ Unknown"
    
    # Applicability domain check
    if max_sim < 0.3:
        ad_conf = "low"
    elif max_sim < 0.5:
        ad_conf = "medium"
    else:
        ad_conf = "high"
    
    # Model agreement check
    if std_dev > 1.0:
        agree_conf = "low"
    elif std_dev > 0.5:
        agree_conf = "medium"
    else:
        agree_conf = "high"
    
    # Combined
    if ad_conf == "low" or agree_conf == "low":
        return "🔴 Low"
    elif ad_conf == "medium" or agree_conf == "medium":
        return "🟡 Medium"
    else:
        return "🟢 High"


# ============================================================
# Model Loading and Prediction
# ============================================================

def load_models():
    """Load all trained models."""
    models = {}
    for target in TARGETS:
        model_file = MODELS_DIR / f"{target.lower()}_model.pkl"
        if model_file.exists():
            with open(model_file, 'rb') as f:
                models[target] = pickle.load(f)
            print(f"  ✓ Loaded {target} model")
        else:
            print(f"  ✗ {target} model not found")
    return models


def predict_compound(smiles: str, models: dict, verbose: bool = False) -> dict:
    """Predict activity for a single compound with uncertainty estimates."""
    # Generate fingerprint
    fp = smiles_to_fingerprint(smiles)
    if fp is None:
        return {"error": "Invalid SMILES"}
    
    X = fp.reshape(1, -1)
    
    # Predict for each target
    predictions = {}
    for target, model in models.items():
        try:
            # Get ensemble prediction
            ensemble_pred = model.predict(X)[0]
            
            # Get individual model predictions for uncertainty
            individual_preds = []
            model_names = []
            if hasattr(model, 'models'):
                for sub_model in model.models:
                    try:
                        sub_pred = sub_model.predict(X)[0]
                        individual_preds.append(sub_pred)
                        model_names.append(type(sub_model).__name__)
                    except:
                        pass
            
            # Calculate uncertainty
            if individual_preds:
                std_dev = np.std(individual_preds)
                pred_range = (min(individual_preds), max(individual_preds))
            else:
                std_dev = 0.0
                pred_range = (ensemble_pred, ensemble_pred)
            
            # Applicability domain - max similarity to training set
            max_sim = calculate_max_similarity(smiles, target)
            
            # Confidence assessment
            confidence = get_confidence_label(max_sim, std_dev)
            
            predictions[target] = {
                "pIC50": round(ensemble_pred, 2),
                "IC50": pic50_to_ic50(ensemble_pred),
                "label": get_activity_label(ensemble_pred),
                "std_dev": round(std_dev, 2),
                "pred_range": (round(pred_range[0], 2), round(pred_range[1], 2)),
                "max_similarity": round(max_sim, 2),
                "confidence": confidence,
                "individual_preds": dict(zip(model_names, [round(p, 2) for p in individual_preds])) if verbose else {}
            }
        except Exception as e:
            predictions[target] = {"error": str(e)}
    
    # Add properties
    predictions["properties"] = calculate_properties(smiles)
    
    return predictions


def screen_compounds(smiles_list: list, models: dict) -> pd.DataFrame:
    """Screen multiple compounds and return results DataFrame."""
    from rdkit.Chem.inchi import MolToInchiKey
    
    results = []
    
    for i, smi in enumerate(smiles_list):
        pred = predict_compound(smi, models)
        
        if "error" in pred:
            results.append({
                "SMILES": smi,
                "Error": pred["error"]
            })
            continue
        
        # Get InChIKey for identity tracking
        mol = Chem.MolFromSmiles(smi)
        inchikey = MolToInchiKey(mol) if mol else "N/A"
        
        row = {"SMILES": smi, "InChIKey": inchikey}
        
        # Add predictions with uncertainty
        for target in TARGETS:
            if target in pred and "pIC50" in pred[target]:
                pic50 = pred[target]["pIC50"]
                std = pred[target].get("std_dev", 0.7)
                row[f"{target}_pIC50"] = pic50
                row[f"{target}_std"] = std
                row[f"{target}_IC50_range"] = pic50_to_ic50_range(pic50, max(std, 0.5))  # Min uncertainty 0.5
                row[f"{target}_MaxSim"] = pred[target].get("max_similarity", -1)
                row[f"{target}_Conf"] = pred[target].get("confidence", "Unknown")
        
        # Add properties
        if "properties" in pred:
            row.update(pred["properties"])
        
        # Calculate composite scores
        pic50_values = [pred[t]["pIC50"] for t in TARGETS if t in pred and "pIC50" in pred[t]]
        std_values = [pred[t].get("std_dev", 0) for t in TARGETS if t in pred and "pIC50" in pred[t]]
        sim_values = [pred[t].get("max_similarity", 0) for t in TARGETS if t in pred and "pIC50" in pred[t]]
        conf_values = [pred[t].get("confidence", "") for t in TARGETS if t in pred and "pIC50" in pred[t]]
        
        if pic50_values:
            best_idx = np.argmax(pic50_values)
            best_target = TARGETS[best_idx]
            
            row["Avg_pIC50"] = round(np.mean(pic50_values), 2)
            row["Max_pIC50"] = round(max(pic50_values), 2)
            row["Avg_Std"] = round(np.mean(std_values), 2)
            row["Min_Sim"] = round(min(sim_values), 2)
            row["Best_Target"] = best_target
            
            # Best target confidence (what matters for prioritization)
            row["Best_Target_pIC50"] = pic50_values[best_idx]
            row["Best_Target_Std"] = std_values[best_idx]
            row["Best_Target_MaxSim"] = sim_values[best_idx]
            row["Best_Target_Conf"] = conf_values[best_idx]
            
            # Trust score for filtering (higher = more trustworthy)
            best_sim = sim_values[best_idx]
            best_std = std_values[best_idx]
            if best_sim >= 0.4 and best_std <= 0.3:
                row["Trust"] = "🟢 High"
            elif best_sim >= 0.3 and best_std <= 0.5:
                row["Trust"] = "🟡 Medium"
            else:
                row["Trust"] = "🔴 Low"
        
        results.append(row)
    
    df = pd.DataFrame(results)
    
    # Sort by max pIC50
    if "Max_pIC50" in df.columns:
        df = df.sort_values("Max_pIC50", ascending=False)
    
    return df


# ============================================================
# Interactive Mode
# ============================================================

def interactive_mode(models: dict):
    """Interactive compound screening."""
    print("\n" + "="*60)
    print("TNBC-Scout Interactive Screening")
    print("="*60)
    print("Enter SMILES to predict activity (type 'quit' to exit)")
    print("Example: CC(=O)Oc1ccccc1C(=O)O  (Aspirin)")
    print("-"*60)
    
    while True:
        try:
            smiles = input("\nSMILES> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
            
        if smiles.lower() in ['quit', 'exit', 'q']:
            break
        
        if not smiles:
            continue
        
        # Validate SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print("❌ Invalid SMILES. Please try again.")
            continue
        
        # Canonicalize
        smiles = Chem.MolToSmiles(mol)
        
        # Predict
        pred = predict_compound(smiles, models)
        
        if "error" in pred:
            print(f"❌ Error: {pred['error']}")
            continue
        
        # Display results
        print(f"\n📊 Predictions for: {smiles}")
        print("-"*70)
        
        print(f"  {'Target':<8} {'pIC50':>7} {'IC50':>10} {'±Std':>6} {'MaxSim':>7} {'Confidence':<12} Activity")
        print("  " + "-"*66)
        
        for target in TARGETS:
            if target in pred and "pIC50" in pred[target]:
                p = pred[target]
                print(f"  {target:<8} {p['pIC50']:>7.2f} {p['IC50']:>10} {p['std_dev']:>6.2f} {p['max_similarity']:>7.2f} {p['confidence']:<12} {p['label']}")
        
        # Show individual model predictions if high disagreement
        any_high_std = any(pred[t].get('std_dev', 0) > 0.5 for t in TARGETS if t in pred)
        if any_high_std:
            print(f"\n  ⚠️  High model disagreement detected - individual predictions:")
            for target in TARGETS:
                if target in pred and "individual_preds" not in pred[target]:
                    # Re-predict with verbose
                    verbose_pred = predict_compound(smiles, {target: models[target]}, verbose=True)
                    if target in verbose_pred and "individual_preds" in verbose_pred[target]:
                        ind = verbose_pred[target]["individual_preds"]
                        if ind:
                            print(f"    {target}: " + " | ".join([f"{k}={v:.2f}" for k, v in ind.items()]))
        
        # Applicability domain warnings
        low_sim_targets = [t for t in TARGETS if t in pred and pred[t].get('max_similarity', 1) < 0.3]
        if low_sim_targets:
            print(f"\n  ⚠️  Low similarity to training data for: {', '.join(low_sim_targets)}")
            print(f"      Predictions may be unreliable (extrapolation)")
        
        # Properties
        if "properties" in pred:
            props = pred["properties"]
            print(f"\n  Properties:")
            print(f"    MW: {props.get('MW', 'N/A')} | LogP: {props.get('LogP', 'N/A')} | TPSA: {props.get('TPSA', 'N/A')}")
            print(f"    HBD: {props.get('HBD', 'N/A')} | HBA: {props.get('HBA', 'N/A')} | RotBonds: {props.get('RotBonds', 'N/A')}")
            violations = props.get('Lipinski_Violations', 0)
            drug_like = "✓ Drug-like" if violations <= 1 else f"⚠ {violations} Lipinski violations"
            print(f"    {drug_like}")
    
    print("\nGoodbye!")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="TNBC-Scout: Screen compounds for TNBC activity")
    parser.add_argument("--smiles", nargs="+", help="SMILES strings to screen")
    parser.add_argument("--file", type=str, help="CSV file with SMILES column")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--output", "-o", type=str, help="Output CSV file")
    
    args = parser.parse_args()
    
    print("="*60)
    print("TNBC-Scout: Compound Screening")
    print("="*60)
    
    # Load models
    print("\nLoading models...")
    models = load_models()
    
    if not models:
        print("Error: No models found. Run 04_train_models.py first.")
        sys.exit(1)
    
    # Interactive mode
    if args.interactive or (not args.smiles and not args.file):
        interactive_mode(models)
        return
    
    # Collect SMILES
    smiles_list = []
    
    if args.smiles:
        smiles_list.extend(args.smiles)
    
    if args.file:
        df = pd.read_csv(args.file)
        smiles_col = None
        for col in ['SMILES', 'smiles', 'Smiles', 'canonical_smiles', 'CANONICAL_SMILES']:
            if col in df.columns:
                smiles_col = col
                break
        if smiles_col:
            smiles_list.extend(df[smiles_col].dropna().tolist())
        else:
            print(f"Error: No SMILES column found in {args.file}")
            sys.exit(1)
    
    if not smiles_list:
        print("No compounds to screen. Use --smiles, --file, or --interactive")
        sys.exit(1)
    
    # Screen compounds
    print(f"\nScreening {len(smiles_list)} compounds...")
    results = screen_compounds(smiles_list, models)
    
    # Display results
    print(f"\n{'='*60}")
    print("SCREENING RESULTS")
    print("="*60)
    
    display_cols = ['SMILES'] + [f"{t}_pIC50" for t in TARGETS] + ['Avg_pIC50', 'Best_Target']
    display_cols = [c for c in display_cols if c in results.columns]
    
    pd.set_option('display.max_colwidth', 40)
    print(results[display_cols].to_string(index=False))
    
    # Save results
    if args.output:
        output_file = Path(args.output)
    else:
        output_file = OUTPUT_DIR / "screening_results.csv"
    
    results.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to: {output_file}")
    
    # Summary
    if "Avg_pIC50" in results.columns:
        n_active = (results["Avg_pIC50"] >= ACTIVITY_THRESHOLDS["active"]).sum()
        n_highly_active = (results["Avg_pIC50"] >= ACTIVITY_THRESHOLDS["highly_active"]).sum()
        print(f"\nSummary:")
        print(f"  Total compounds: {len(results)}")
        print(f"  Active (pIC50 ≥ 6.0): {n_active}")
        print(f"  Highly active (pIC50 ≥ 7.0): {n_highly_active}")


if __name__ == "__main__":
    main()
