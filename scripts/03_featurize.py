#!/usr/bin/env python3
"""
TNBC-Scout: Step 3 - Feature Engineering

This script generates molecular fingerprints (Morgan/ECFP-like) for:
1. ChEMBL training compounds (per target)
2. PRISM screening compounds (for inference)

Features:
- Morgan fingerprints (radius=2, 2048 bits) - similar to ECFP4
- Optional: RDKit descriptors (MolWt, LogP, TPSA, etc.)
"""

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit import RDLogger

RDLogger.logger().setLevel(RDLogger.ERROR)

# Paths
BASE_DIR = Path(__file__).parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Fingerprint parameters
FP_RADIUS = 2
FP_BITS = 2048


def compute_morgan_fingerprint(smiles: str) -> np.ndarray:
    """Compute Morgan fingerprint for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_BITS)
        return np.array(fp)
    except Exception:
        return None


def compute_rdkit_descriptors(smiles: str) -> dict:
    """Compute a set of RDKit molecular descriptors."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        return {
            'MolWt': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'TPSA': Descriptors.TPSA(mol),
            'NumHDonors': Descriptors.NumHDonors(mol),
            'NumHAcceptors': Descriptors.NumHAcceptors(mol),
            'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
            'NumAromaticRings': Descriptors.NumAromaticRings(mol),
            'FractionCSP3': Descriptors.FractionCSP3(mol),
        }
    except Exception:
        return None


def featurize_chembl_data():
    """Generate features for ChEMBL training data (per target)."""
    print("\n" + "="*60)
    print("Generating features for ChEMBL training data...")
    print("="*60)
    
    chembl_file = PROCESSED_DIR / "chembl_clean.csv"
    
    if not chembl_file.exists():
        print(f"Error: Cleaned ChEMBL data not found at {chembl_file}")
        print("Run 02_clean_data.py first.")
        return None
    
    df = pd.read_csv(chembl_file)
    print(f"Loaded {len(df)} records")
    
    # Use cleaned SMILES
    smiles_col = 'smiles_clean' if 'smiles_clean' in df.columns else 'smiles'
    
    # Compute fingerprints
    print("Computing Morgan fingerprints...")
    fingerprints = []
    valid_indices = []
    
    for idx, smiles in enumerate(df[smiles_col]):
        if (idx + 1) % 1000 == 0:
            print(f"  Processing {idx+1}/{len(df)}...")
        
        fp = compute_morgan_fingerprint(smiles)
        if fp is not None:
            fingerprints.append(fp)
            valid_indices.append(idx)
    
    # Filter to valid records
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    X = np.array(fingerprints)
    
    print(f"Generated fingerprints for {len(df_valid)} compounds")
    print(f"Feature matrix shape: {X.shape}")
    
    # Compute additional descriptors
    print("\nComputing RDKit descriptors...")
    descriptors = []
    for smiles in df_valid[smiles_col]:
        desc = compute_rdkit_descriptors(smiles)
        descriptors.append(desc if desc else {})
    
    desc_df = pd.DataFrame(descriptors)
    
    # Save per target
    targets = df_valid['target_name'].unique()
    
    for target in targets:
        print(f"\nProcessing {target}...")
        mask = df_valid['target_name'] == target
        
        X_target = X[mask]
        y_target = df_valid.loc[mask, 'pIC50'].values
        smiles_target = df_valid.loc[mask, smiles_col].values
        mol_ids = df_valid.loc[mask, 'molecule_chembl_id'].values
        desc_target = desc_df[mask].values
        
        print(f"  Compounds: {len(y_target)}")
        print(f"  pIC50 range: {y_target.min():.2f} - {y_target.max():.2f}")
        print(f"  pIC50 mean: {y_target.mean():.2f}")
        
        # Save features
        target_safe = target.replace('/', '_').replace(' ', '_')
        
        np.save(PROCESSED_DIR / f"X_{target_safe}.npy", X_target)
        np.save(PROCESSED_DIR / f"y_{target_safe}.npy", y_target)
        np.save(PROCESSED_DIR / f"smiles_{target_safe}.npy", smiles_target)
        np.save(PROCESSED_DIR / f"desc_{target_safe}.npy", desc_target)
        
        # Save metadata
        meta_df = pd.DataFrame({
            'molecule_chembl_id': mol_ids,
            'smiles': smiles_target,
            'pIC50': y_target
        })
        meta_df.to_csv(PROCESSED_DIR / f"meta_{target_safe}.csv", index=False)
    
    print(f"\nSaved feature files to: {PROCESSED_DIR}")
    return df_valid, X


def featurize_prism_compounds():
    """Generate features for PRISM compounds (for inference)."""
    print("\n" + "="*60)
    print("Generating features for PRISM compounds...")
    print("="*60)
    
    prism_file = PROCESSED_DIR / "prism_compounds_clean.csv"
    
    if not prism_file.exists():
        print(f"Error: Cleaned PRISM data not found at {prism_file}")
        print("Run 02_clean_data.py first.")
        return None
    
    df = pd.read_csv(prism_file)
    print(f"Loaded {len(df)} compound records")
    
    # Use cleaned SMILES
    smiles_col = 'smiles_clean' if 'smiles_clean' in df.columns else 'smiles'
    
    # Compute fingerprints
    print("Computing Morgan fingerprints...")
    fingerprints = []
    valid_indices = []
    
    for idx, smiles in enumerate(df[smiles_col]):
        if (idx + 1) % 500 == 0:
            print(f"  Processing {idx+1}/{len(df)}...")
        
        fp = compute_morgan_fingerprint(smiles)
        if fp is not None:
            fingerprints.append(fp)
            valid_indices.append(idx)
    
    # Filter to valid
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    X = np.array(fingerprints)
    
    print(f"Generated fingerprints for {len(df_valid)} compounds")
    print(f"Feature matrix shape: {X.shape}")
    
    # Compute descriptors
    print("\nComputing RDKit descriptors...")
    descriptors = []
    for smiles in df_valid[smiles_col]:
        desc = compute_rdkit_descriptors(smiles)
        descriptors.append(desc if desc else {})
    
    desc_df = pd.DataFrame(descriptors)
    
    # Save
    np.save(PROCESSED_DIR / "X_prism.npy", X)
    np.save(PROCESSED_DIR / "desc_prism.npy", desc_df.values)
    df_valid.to_csv(PROCESSED_DIR / "prism_compounds_featurized.csv", index=False)
    
    print(f"\nSaved:")
    print(f"  X_prism.npy: {X.shape}")
    print(f"  prism_compounds_featurized.csv: {len(df_valid)} records")
    
    return df_valid, X


def main():
    print("="*60)
    print("TNBC-Scout: Feature Engineering")
    print("="*60)
    print(f"Fingerprint settings: Morgan radius={FP_RADIUS}, bits={FP_BITS}")
    
    # 1. Featurize ChEMBL training data
    featurize_chembl_data()
    
    # 2. Featurize PRISM compounds
    featurize_prism_compounds()
    
    print("\n" + "="*60)
    print("Feature engineering complete!")
    print("="*60)
    print("\nFeature files ready for model training.")


if __name__ == "__main__":
    main()
