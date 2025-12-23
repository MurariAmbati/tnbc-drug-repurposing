#!/usr/bin/env python3
"""
TNBC-Scout: Step 5 - Compound Ranking Pipeline

This is the CORE differentiator: fusing ChEMBL potency predictions with PRISM viability evidence.

Pipeline:
1. Load trained models for PARP1, EGFR, PI3Kα
2. Predict potency for all PRISM compounds
3. Compute breast cancer sensitivity scores from PRISM LFC data
4. Create multi-objective ranking (potency + viability evidence)
5. Generate ranked candidate list with evidence
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Paths
BASE_DIR = Path(__file__).parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
DEPMAP_DIR = BASE_DIR / "depmap"
OUTPUT_DIR = BASE_DIR / "data" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Targets
TARGETS = ["PARP1", "EGFR", "PIK3CA"]


def load_models():
    """Load trained models for all targets."""
    print("Loading trained models...")
    models = {}
    
    for target in TARGETS:
        model_file = MODELS_DIR / f"{target.lower()}_model.pkl"
        if model_file.exists():
            with open(model_file, 'rb') as f:
                models[target] = pickle.load(f)
            print(f"  Loaded {target} model")
        else:
            print(f"  Warning: {target} model not found")
    
    return models


def predict_potency(models: dict, X: np.ndarray, compound_df: pd.DataFrame):
    """Predict pIC50 for each target on PRISM compounds."""
    print("\nPredicting target potency for PRISM compounds...")
    
    predictions = {}
    
    for target, model in models.items():
        print(f"  Predicting {target}...")
        preds = model.predict(X)
        predictions[f"{target}_pIC50"] = preds
        print(f"    Mean predicted pIC50: {preds.mean():.2f}")
        print(f"    Range: {preds.min():.2f} - {preds.max():.2f}")
    
    # Add to dataframe
    for col, values in predictions.items():
        compound_df[col] = values
    
    return compound_df


def compute_breast_sensitivity_scores(compound_df: pd.DataFrame):
    """
    Compute breast cancer sensitivity scores from PRISM LFC data.
    
    LFC interpretation: more negative = more growth inhibition (more sensitive)
    """
    print("\nComputing breast cancer sensitivity scores...")
    
    # Load LFC matrix
    lfc_parquet = PROCESSED_DIR / "prism_lfc_matrix.parquet"
    lfc_csv = PROCESSED_DIR / "prism_lfc_matrix.csv"
    
    if lfc_parquet.exists():
        lfc_df = pd.read_parquet(lfc_parquet)
    elif lfc_csv.exists():
        lfc_df = pd.read_csv(lfc_csv, index_col=0)
    else:
        # Try loading directly from depmap
        lfc_file = DEPMAP_DIR / "primary-screen-replicate-collapsed-logfold-change.csv"
        if not lfc_file.exists():
            print("Error: LFC matrix not found")
            return compound_df
        lfc_df = pd.read_csv(lfc_file, index_col=0)
    
    print(f"LFC matrix shape: {lfc_df.shape}")
    
    # Load breast cell lines
    breast_lines_file = PROCESSED_DIR / "prism_breast_cell_lines.csv"
    cell_lines_file = PROCESSED_DIR / "prism_cell_lines.csv"
    
    if breast_lines_file.exists():
        breast_df = pd.read_csv(breast_lines_file)
        breast_ids = breast_df['row_name'].tolist() if 'row_name' in breast_df.columns else breast_df.iloc[:, 0].tolist()
    elif cell_lines_file.exists():
        cell_df = pd.read_csv(cell_lines_file)
        breast_df = cell_df[cell_df['is_breast'] == True]
        breast_ids = breast_df['row_name'].tolist() if 'row_name' in breast_df.columns else breast_df.iloc[:, 0].tolist()
    else:
        # Load directly and filter
        cell_file = DEPMAP_DIR / "primary-screen-cell-line-info.csv"
        cell_df = pd.read_csv(cell_file)
        breast_mask = cell_df['primary_tissue'].str.lower().str.contains('breast', na=False)
        breast_ids = cell_df.loc[breast_mask, 'row_name'].tolist()
    
    print(f"Breast cancer cell lines: {len(breast_ids)}")
    
    # Filter LFC matrix to breast lines
    breast_ids_in_lfc = [bid for bid in breast_ids if bid in lfc_df.index]
    print(f"Breast lines in LFC matrix: {len(breast_ids_in_lfc)}")
    
    if len(breast_ids_in_lfc) == 0:
        print("Warning: No breast lines found in LFC matrix")
        return compound_df
    
    lfc_breast = lfc_df.loc[breast_ids_in_lfc]
    
    # Map compound IDs to LFC columns
    # LFC columns are like "BRD-A00055058-001-01-0::2.325889319::MTS004"
    # compound_df has column_name with same format
    
    if 'column_name' not in compound_df.columns:
        print("Warning: column_name not in compound_df")
        return compound_df
    
    # Compute sensitivity scores for each compound
    breast_median_lfc = []
    breast_min_lfc = []
    breast_q25_lfc = []
    n_sensitive_lines = []
    
    for col_name in compound_df['column_name']:
        if col_name in lfc_breast.columns:
            values = lfc_breast[col_name].dropna()
            if len(values) > 0:
                breast_median_lfc.append(values.median())
                breast_min_lfc.append(values.min())  # Most sensitive
                breast_q25_lfc.append(values.quantile(0.25))
                n_sensitive_lines.append((values < -0.5).sum())  # Count strongly inhibited
            else:
                breast_median_lfc.append(np.nan)
                breast_min_lfc.append(np.nan)
                breast_q25_lfc.append(np.nan)
                n_sensitive_lines.append(0)
        else:
            breast_median_lfc.append(np.nan)
            breast_min_lfc.append(np.nan)
            breast_q25_lfc.append(np.nan)
            n_sensitive_lines.append(0)
    
    compound_df['breast_median_LFC'] = breast_median_lfc
    compound_df['breast_min_LFC'] = breast_min_lfc
    compound_df['breast_q25_LFC'] = breast_q25_lfc
    compound_df['n_sensitive_breast_lines'] = n_sensitive_lines
    
    # Convert LFC to sensitivity score (higher = more sensitive)
    # LFC is negative for inhibition, so negate
    compound_df['breast_sensitivity_score'] = -compound_df['breast_median_LFC']
    
    # Report statistics
    valid = ~compound_df['breast_sensitivity_score'].isna()
    print(f"\nCompounds with breast sensitivity data: {valid.sum()}")
    print(f"Breast sensitivity score range: {compound_df.loc[valid, 'breast_sensitivity_score'].min():.2f} to {compound_df.loc[valid, 'breast_sensitivity_score'].max():.2f}")
    
    return compound_df


def compute_composite_score(compound_df: pd.DataFrame, weights: dict = None):
    """
    Compute multi-objective composite score.
    
    Score = weighted combination of:
    - Predicted potency (pIC50) for each target
    - Breast cancer sensitivity (evidence from PRISM)
    - Repurposability bonus (clinical phase)
    """
    print("\nComputing composite ranking scores...")
    
    if weights is None:
        weights = {
            'potency': 0.5,      # Weight for predicted potency
            'sensitivity': 0.4,  # Weight for PRISM breast sensitivity
            'phase_bonus': 0.1   # Bonus for advanced clinical phase
        }
    
    # Normalize potency scores (mean of target pIC50s)
    pic50_cols = [f"{t}_pIC50" for t in TARGETS if f"{t}_pIC50" in compound_df.columns]
    
    if pic50_cols:
        compound_df['mean_pIC50'] = compound_df[pic50_cols].mean(axis=1)
        compound_df['max_pIC50'] = compound_df[pic50_cols].max(axis=1)
        
        # Normalize to 0-1
        pic50_min = compound_df['mean_pIC50'].min()
        pic50_max = compound_df['mean_pIC50'].max()
        compound_df['potency_score'] = (compound_df['mean_pIC50'] - pic50_min) / (pic50_max - pic50_min + 1e-6)
    else:
        compound_df['potency_score'] = 0
    
    # Normalize sensitivity score
    if 'breast_sensitivity_score' in compound_df.columns:
        valid = ~compound_df['breast_sensitivity_score'].isna()
        if valid.sum() > 0:
            sens_min = compound_df.loc[valid, 'breast_sensitivity_score'].min()
            sens_max = compound_df.loc[valid, 'breast_sensitivity_score'].max()
            compound_df['sensitivity_score_norm'] = (compound_df['breast_sensitivity_score'] - sens_min) / (sens_max - sens_min + 1e-6)
            compound_df.loc[~valid, 'sensitivity_score_norm'] = 0
        else:
            compound_df['sensitivity_score_norm'] = 0
    else:
        compound_df['sensitivity_score_norm'] = 0
    
    # Clinical phase bonus
    if 'phase' in compound_df.columns:
        phase_map = {
            'Launched': 1.0,
            'Phase 3': 0.8,
            'Phase 2': 0.6,
            'Phase 1': 0.4,
            'Preclinical': 0.2
        }
        compound_df['phase_score'] = compound_df['phase'].map(phase_map).fillna(0)
    else:
        compound_df['phase_score'] = 0
    
    # Compute composite score
    compound_df['composite_score'] = (
        weights['potency'] * compound_df['potency_score'] +
        weights['sensitivity'] * compound_df['sensitivity_score_norm'] +
        weights['phase_bonus'] * compound_df['phase_score']
    )
    
    print(f"Composite score range: {compound_df['composite_score'].min():.3f} to {compound_df['composite_score'].max():.3f}")
    
    return compound_df


def generate_rankings(compound_df: pd.DataFrame, top_n: int = 50):
    """Generate final ranked list of top candidates."""
    print(f"\nGenerating top {top_n} ranked candidates...")
    
    # Sort by composite score
    ranked_df = compound_df.sort_values('composite_score', ascending=False).reset_index(drop=True)
    ranked_df['rank'] = ranked_df.index + 1
    
    # Select columns for output
    output_cols = ['rank', 'name', 'smiles_clean', 'composite_score']
    
    # Add target potencies
    for target in TARGETS:
        col = f"{target}_pIC50"
        if col in ranked_df.columns:
            output_cols.append(col)
    
    # Add sensitivity metrics
    sens_cols = ['breast_sensitivity_score', 'breast_median_LFC', 'n_sensitive_breast_lines']
    output_cols.extend([c for c in sens_cols if c in ranked_df.columns])
    
    # Add metadata
    meta_cols = ['moa', 'target', 'indication', 'phase', 'broad_id']
    output_cols.extend([c for c in meta_cols if c in ranked_df.columns])
    
    # Filter to available columns
    output_cols = [c for c in output_cols if c in ranked_df.columns]
    
    top_candidates = ranked_df[output_cols].head(top_n)
    
    return top_candidates, ranked_df


def create_visualizations(ranked_df: pd.DataFrame, top_candidates: pd.DataFrame):
    """Create visualization plots for ranked compounds."""
    print("\nGenerating visualizations...")
    
    # 1. Pareto frontier plot (potency vs sensitivity)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    valid = (~ranked_df['potency_score'].isna()) & (~ranked_df['sensitivity_score_norm'].isna())
    df_plot = ranked_df[valid]
    
    scatter = ax.scatter(
        df_plot['potency_score'], 
        df_plot['sensitivity_score_norm'],
        c=df_plot['composite_score'],
        cmap='viridis',
        alpha=0.6,
        edgecolors='k',
        linewidth=0.3
    )
    
    # Highlight top 20
    top20 = df_plot.head(20)
    ax.scatter(
        top20['potency_score'],
        top20['sensitivity_score_norm'],
        c='red',
        s=100,
        marker='*',
        label='Top 20 candidates',
        edgecolors='darkred',
        linewidth=1
    )
    
    # Label top 5
    if 'name' in top20.columns:
        for i in range(min(5, len(top20))):
            row = top20.iloc[i]
            ax.annotate(
                row['name'][:15],
                (row['potency_score'], row['sensitivity_score_norm']),
                fontsize=8,
                ha='left'
            )
    
    plt.colorbar(scatter, label='Composite Score')
    ax.set_xlabel('Predicted Potency Score (normalized)', fontsize=12)
    ax.set_ylabel('Breast Sensitivity Score (normalized)', fontsize=12)
    ax.set_title('TNBC-Scout: Multi-Objective Compound Ranking\nPotency vs. Breast Cancer Sensitivity', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plot_file = OUTPUT_DIR / "pareto_frontier.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_file}")
    
    # 2. Score distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Composite score distribution
    axes[0].hist(ranked_df['composite_score'].dropna(), bins=50, edgecolor='k', alpha=0.7)
    axes[0].axvline(ranked_df['composite_score'].quantile(0.95), color='r', linestyle='--', label='Top 5%')
    axes[0].set_xlabel('Composite Score')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Composite Score Distribution')
    axes[0].legend()
    
    # Potency score distribution  
    axes[1].hist(ranked_df['potency_score'].dropna(), bins=50, edgecolor='k', alpha=0.7, color='green')
    axes[1].set_xlabel('Potency Score')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Predicted Potency Distribution')
    
    # Sensitivity score distribution
    axes[2].hist(ranked_df['sensitivity_score_norm'].dropna(), bins=50, edgecolor='k', alpha=0.7, color='purple')
    axes[2].set_xlabel('Breast Sensitivity Score')
    axes[2].set_ylabel('Count')
    axes[2].set_title('Breast Sensitivity Distribution')
    
    plt.tight_layout()
    plot_file = OUTPUT_DIR / "score_distributions.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {plot_file}")
    
    # 3. Top candidates bar chart
    if 'name' in top_candidates.columns:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        top20 = top_candidates.head(20)
        y_pos = np.arange(len(top20))
        
        # Stacked bar showing contribution of each score component
        potency_contrib = top20['potency_score'] * 0.5
        sensitivity_contrib = top20['sensitivity_score_norm'] * 0.4 if 'sensitivity_score_norm' in top20.columns else 0
        
        bars1 = ax.barh(y_pos, potency_contrib, label='Potency', color='steelblue')
        bars2 = ax.barh(y_pos, sensitivity_contrib, left=potency_contrib, label='Breast Sensitivity', color='coral')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top20['name'].str[:25])
        ax.invert_yaxis()
        ax.set_xlabel('Score Contribution')
        ax.set_title('Top 20 TNBC Candidates - Score Breakdown')
        ax.legend(loc='lower right')
        
        plt.tight_layout()
        plot_file = OUTPUT_DIR / "top20_breakdown.png"
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {plot_file}")


def main():
    print("="*60)
    print("TNBC-Scout: Compound Ranking Pipeline")
    print("="*60)
    
    # 1. Load models
    models = load_models()
    
    if not models:
        print("\nError: No trained models found. Run 04_train_models.py first.")
        return
    
    # 2. Load PRISM compound features
    prism_file = PROCESSED_DIR / "prism_compounds_featurized.csv"
    X_file = PROCESSED_DIR / "X_prism.npy"
    
    if not prism_file.exists() or not X_file.exists():
        print("\nError: PRISM compound features not found. Run 03_featurize.py first.")
        return
    
    compound_df = pd.read_csv(prism_file)
    X = np.load(X_file)
    print(f"\nLoaded {len(compound_df)} PRISM compounds")
    
    # 3. Predict potency for all targets
    compound_df = predict_potency(models, X, compound_df)
    
    # 4. Compute breast sensitivity scores from PRISM viability data
    compound_df = compute_breast_sensitivity_scores(compound_df)
    
    # 5. Compute composite scores
    compound_df = compute_composite_score(compound_df)
    
    # 6. Generate rankings
    top_candidates, ranked_df = generate_rankings(compound_df, top_n=50)
    
    # 7. Save results
    print("\nSaving results...")
    
    # Top candidates
    top_file = OUTPUT_DIR / "top_candidates.csv"
    top_candidates.to_csv(top_file, index=False)
    print(f"  Top candidates: {top_file}")
    
    # Full ranked list
    full_file = OUTPUT_DIR / "all_compounds_ranked.csv"
    ranked_df.to_csv(full_file, index=False)
    print(f"  Full rankings: {full_file}")
    
    # 8. Create visualizations
    create_visualizations(ranked_df, top_candidates)
    
    # 9. Print top 10 summary
    print("\n" + "="*60)
    print("TOP 10 TNBC CANDIDATES")
    print("="*60)
    
    for i in range(min(10, len(top_candidates))):
        row = top_candidates.iloc[i]
        print(f"\n#{row['rank']}: {row.get('name', 'N/A')}")
        print(f"   Composite Score: {row['composite_score']:.3f}")
        for target in TARGETS:
            col = f"{target}_pIC50"
            if col in row:
                print(f"   {target} pIC50: {row[col]:.2f}")
        if 'breast_sensitivity_score' in row:
            print(f"   Breast Sensitivity: {row['breast_sensitivity_score']:.3f}")
        if 'moa' in row and pd.notna(row['moa']):
            print(f"   MOA: {row['moa']}")
        if 'phase' in row and pd.notna(row['phase']):
            print(f"   Clinical Phase: {row['phase']}")
    
    print("\n" + "="*60)
    print("Ranking complete!")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
