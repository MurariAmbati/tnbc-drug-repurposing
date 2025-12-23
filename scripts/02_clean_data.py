#!/usr/bin/env python3
"""
TNBC-Scout: Step 2 - Data cleaning and standardization.

This script:
1. Cleans ChEMBL training data (standardize SMILES, validate structures)
2. Cleans PRISM compound data (standardize SMILES for inference)
3. Processes PRISM cell line data (filter breast cancer lines)
4. Prepares the LFC viability matrix
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress RDKit warnings
from rdkit import Chem
from rdkit import RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
DEPMAP_DIR = BASE_DIR / "depmap"
PROCESSED_DIR = DATA_DIR / "processed"

# Create output directory
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def standardize_smiles(smiles: str) -> str:
    """
    Standardize SMILES using RDKit:
    - Parse and validate
    - Remove salts (keep largest fragment)
    - Canonicalize
    """
    if not smiles or pd.isna(smiles):
        return None
    
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        
        # Remove salts - keep largest fragment
        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda x: x.GetNumAtoms())
        
        # Canonicalize
        canonical = Chem.MolToSmiles(mol, canonical=True)
        return canonical
    except Exception:
        return None


def clean_chembl_data():
    """Clean and standardize ChEMBL training data."""
    print("\n" + "="*60)
    print("Cleaning ChEMBL data...")
    print("="*60)
    
    chembl_file = PROCESSED_DIR / "chembl_target_ic50.csv"
    
    if not chembl_file.exists():
        print(f"Warning: ChEMBL data not found at {chembl_file}")
        print("Run 01_fetch_chembl.py first.")
        return None
    
    df = pd.read_csv(chembl_file)
    print(f"Loaded {len(df)} records")
    
    # Standardize SMILES
    print("Standardizing SMILES structures...")
    df['smiles_clean'] = df['smiles'].apply(standardize_smiles)
    
    # Remove invalid
    invalid_count = df['smiles_clean'].isna().sum()
    df = df.dropna(subset=['smiles_clean'])
    print(f"Removed {invalid_count} invalid structures")
    
    # Check for reasonable pIC50 range (typically 3-12 for drug-like)
    df = df[(df['pIC50'] >= 3) & (df['pIC50'] <= 12)]
    print(f"After pIC50 range filter (3-12): {len(df)} records")
    
    # Deduplicate by clean SMILES and target
    df_dedup = df.groupby(['target_id', 'target_name', 'smiles_clean']).agg({
        'molecule_chembl_id': 'first',
        'smiles': 'first',  # Keep original too
        'ic50_nM': 'median',
        'pIC50': 'median'
    }).reset_index()
    
    # Summary
    print(f"\nCleaned ChEMBL data summary:")
    for target in df_dedup['target_name'].unique():
        count = len(df_dedup[df_dedup['target_name'] == target])
        print(f"  {target}: {count} unique compounds")
    
    # Save
    output_file = PROCESSED_DIR / "chembl_clean.csv"
    df_dedup.to_csv(output_file, index=False)
    print(f"\nSaved to: {output_file}")
    
    return df_dedup


def clean_prism_treatment_info():
    """Clean PRISM treatment info (compound metadata with SMILES)."""
    print("\n" + "="*60)
    print("Cleaning PRISM treatment info...")
    print("="*60)
    
    treatment_file = DEPMAP_DIR / "primary-screen-replicate-collapsed-treatment-info.csv"
    
    if not treatment_file.exists():
        print(f"Error: PRISM treatment info not found at {treatment_file}")
        return None
    
    df = pd.read_csv(treatment_file)
    print(f"Loaded {len(df)} treatment records")
    
    # Check SMILES column
    smiles_col = 'smiles' if 'smiles' in df.columns else None
    if smiles_col is None:
        print("Warning: No SMILES column found in treatment info")
        print(f"Available columns: {df.columns.tolist()}")
        return None
    
    # Count compounds with SMILES
    has_smiles = df[smiles_col].notna() & (df[smiles_col] != '')
    print(f"Compounds with SMILES: {has_smiles.sum()}/{len(df)}")
    
    # Filter to compounds with SMILES
    df_with_smiles = df[has_smiles].copy()
    
    # Standardize SMILES
    print("Standardizing SMILES structures...")
    df_with_smiles['smiles_clean'] = df_with_smiles[smiles_col].apply(standardize_smiles)
    
    # Remove invalid
    invalid_count = df_with_smiles['smiles_clean'].isna().sum()
    df_valid = df_with_smiles.dropna(subset=['smiles_clean'])
    print(f"Removed {invalid_count} invalid structures")
    print(f"Valid compounds: {len(df_valid)}")
    
    # Show MOA distribution if available
    if 'moa' in df_valid.columns:
        moa_counts = df_valid['moa'].value_counts().head(10)
        print("\nTop mechanisms of action:")
        for moa, count in moa_counts.items():
            if pd.notna(moa):
                print(f"  {moa}: {count}")
    
    # Show phase distribution if available
    if 'phase' in df_valid.columns:
        phase_counts = df_valid['phase'].value_counts()
        print("\nClinical phases:")
        for phase, count in phase_counts.items():
            if pd.notna(phase):
                print(f"  {phase}: {count}")
    
    # Save
    output_file = PROCESSED_DIR / "prism_compounds_clean.csv"
    df_valid.to_csv(output_file, index=False)
    print(f"\nSaved to: {output_file}")
    
    return df_valid


def process_prism_cell_lines():
    """Process PRISM cell line info, identify breast cancer lines."""
    print("\n" + "="*60)
    print("Processing PRISM cell line info...")
    print("="*60)
    
    cell_line_file = DEPMAP_DIR / "primary-screen-cell-line-info.csv"
    
    if not cell_line_file.exists():
        print(f"Error: Cell line info not found at {cell_line_file}")
        return None
    
    df = pd.read_csv(cell_line_file)
    print(f"Loaded {len(df)} cell line records")
    
    # Show tissue distribution
    tissue_col = 'primary_tissue' if 'primary_tissue' in df.columns else None
    if tissue_col:
        print("\nTissue distribution:")
        tissue_counts = df[tissue_col].value_counts()
        for tissue, count in tissue_counts.head(15).items():
            if pd.notna(tissue):
                marker = " <-- BREAST" if 'breast' in str(tissue).lower() else ""
                print(f"  {tissue}: {count}{marker}")
    
    # Identify breast cancer lines
    breast_mask = df[tissue_col].str.lower().str.contains('breast', na=False)
    breast_lines = df[breast_mask]
    print(f"\nBreast cancer cell lines: {len(breast_lines)}")
    
    if 'ccle_name' in df.columns:
        print("Breast cell lines:")
        for name in breast_lines['ccle_name'].values[:20]:
            print(f"  - {name}")
        if len(breast_lines) > 20:
            print(f"  ... and {len(breast_lines) - 20} more")
    
    # Save processed cell line info
    df['is_breast'] = breast_mask
    output_file = PROCESSED_DIR / "prism_cell_lines.csv"
    df.to_csv(output_file, index=False)
    print(f"\nSaved to: {output_file}")
    
    # Save breast lines separately
    breast_file = PROCESSED_DIR / "prism_breast_cell_lines.csv"
    breast_lines.to_csv(breast_file, index=False)
    print(f"Breast lines saved to: {breast_file}")
    
    return df, breast_lines


def process_prism_lfc_matrix():
    """Process PRISM log-fold-change viability matrix."""
    print("\n" + "="*60)
    print("Processing PRISM LFC matrix...")
    print("="*60)
    
    lfc_file = DEPMAP_DIR / "primary-screen-replicate-collapsed-logfold-change.csv"
    
    if not lfc_file.exists():
        print(f"Error: LFC matrix not found at {lfc_file}")
        return None
    
    # Load LFC matrix (first column is cell line ID)
    print("Loading LFC matrix (this may take a moment)...")
    df = pd.read_csv(lfc_file, index_col=0)
    print(f"LFC matrix shape: {df.shape}")
    print(f"  Cell lines (rows): {df.shape[0]}")
    print(f"  Treatments (columns): {df.shape[1]}")
    
    # Check for missing values
    missing_pct = (df.isna().sum().sum() / df.size) * 100
    print(f"Missing values: {missing_pct:.1f}%")
    
    # LFC interpretation: more negative = more growth inhibition
    print("\nLFC statistics:")
    print(f"  Mean: {df.values.mean():.3f}")
    print(f"  Std: {df.values.std():.3f}")
    print(f"  Min: {df.values.min():.3f} (strong inhibition)")
    print(f"  Max: {df.values.max():.3f}")
    
    # Save as parquet for faster loading later (if pyarrow available)
    try:
        output_file = PROCESSED_DIR / "prism_lfc_matrix.parquet"
        df.to_parquet(output_file)
        print(f"\nSaved to: {output_file} (parquet)")
    except Exception:
        output_file = PROCESSED_DIR / "prism_lfc_matrix.csv"
        df.to_csv(output_file)
        print(f"\nSaved to: {output_file} (csv)")
    
    return df


def main():
    print("="*60)
    print("TNBC-Scout: Data Cleaning & Standardization")
    print("="*60)
    
    # 1. Clean ChEMBL data
    chembl_df = clean_chembl_data()
    
    # 2. Clean PRISM treatment info
    prism_compounds = clean_prism_treatment_info()
    
    # 3. Process cell lines
    cell_lines, breast_lines = process_prism_cell_lines()
    
    # 4. Process LFC matrix
    lfc_matrix = process_prism_lfc_matrix()
    
    print("\n" + "="*60)
    print("Data cleaning complete!")
    print("="*60)
    print("\nOutput files:")
    for f in PROCESSED_DIR.glob("*"):
        size_mb = f.stat().st_size / (1024*1024)
        print(f"  {f.name}: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
