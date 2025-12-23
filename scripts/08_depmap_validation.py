#!/usr/bin/env python3
"""
DepMap External Validation Script

This script validates drug repurposing predictions against the DepMap PRISM
Repurposing dataset, providing independent real-world validation of computational
predictions.

Key features:
1. Match predicted compounds to DepMap drug library
2. Validate on breast cancer cell lines (especially TNBC)
3. Compare predicted activity to observed cell viability
4. Calculate validation metrics (concordance, correlation, enrichment)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# Configuration
# =============================================================================
BASE_DIR = Path(__file__).parent.parent
DEPMAP_DIR = BASE_DIR / "depmap"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "validation"
OUTPUT_DIR.mkdir(exist_ok=True)

# Thresholds
VIABILITY_THRESHOLD = -0.5  # Log2 fold change threshold for "sensitive"
PREDICTION_THRESHOLD = 6.5  # pIC50 threshold for "active"


# =============================================================================
# Data Loading Functions
# =============================================================================
def load_depmap_data():
    """Load DepMap PRISM Repurposing dataset."""
    print("=" * 70)
    print("Loading DepMap PRISM Repurposing Data")
    print("=" * 70)
    
    # Load treatment info
    treatment_info = pd.read_csv(
        DEPMAP_DIR / "primary-screen-replicate-collapsed-treatment-info.csv"
    )
    print(f"✓ Treatment info: {len(treatment_info):,} compounds")
    
    # Load cell line info
    cell_line_info = pd.read_csv(
        DEPMAP_DIR / "primary-screen-cell-line-info.csv"
    )
    print(f"✓ Cell line info: {len(cell_line_info):,} cell lines")
    
    # Load log fold change data
    lfc_file = DEPMAP_DIR / "primary-screen-replicate-collapsed-logfold-change.csv"
    if lfc_file.exists() and lfc_file.stat().st_size > 0:
        lfc_data = pd.read_csv(lfc_file, index_col=0)
        print(f"✓ Log fold change data: {lfc_data.shape[0]} cell lines × {lfc_data.shape[1]} treatments")
    else:
        print("⚠ Log fold change data file empty or missing - will use treatment info only")
        lfc_data = None
    
    return treatment_info, cell_line_info, lfc_data


def load_predictions():
    """Load our drug repurposing predictions."""
    print("\n" + "=" * 70)
    print("Loading Drug Repurposing Predictions")
    print("=" * 70)
    
    predictions = {}
    
    # High confidence hits
    high_conf_file = DATA_DIR / "drug_repurposing" / "high_confidence_hits.csv"
    if high_conf_file.exists():
        predictions['high_confidence'] = pd.read_csv(high_conf_file)
        print(f"✓ High confidence hits: {len(predictions['high_confidence'])} compounds")
    
    # Drug library screening results
    screening_file = DATA_DIR / "drug_repurposing" / "drug_screening_results.csv"
    if screening_file.exists():
        predictions['screened'] = pd.read_csv(screening_file)
        print(f"✓ Screened compounds: {len(predictions['screened'])} compounds")
    
    # All screening results
    all_screening = DATA_DIR / "screening_results" / "screening_results.csv"
    if all_screening.exists():
        predictions['all'] = pd.read_csv(all_screening)
        print(f"✓ All screening results: {len(predictions['all'])} compounds")
    
    return predictions


# =============================================================================
# Breast Cancer Cell Line Analysis
# =============================================================================
def identify_breast_cancer_lines(cell_line_info):
    """Identify breast cancer cell lines, with focus on TNBC."""
    print("\n" + "=" * 70)
    print("Identifying Breast Cancer Cell Lines")
    print("=" * 70)
    
    # Filter for breast cancer
    breast_lines = cell_line_info[
        cell_line_info['primary_tissue'].str.lower() == 'breast'
    ].copy()
    
    # Classify subtypes
    breast_lines['subtype'] = 'Other'
    breast_lines.loc[breast_lines['secondary_tissue'].str.contains('TNBC', na=False), 'subtype'] = 'TNBC'
    breast_lines.loc[breast_lines['secondary_tissue'].str.contains('ERpos', na=False), 'subtype'] = 'ER+'
    breast_lines.loc[breast_lines['secondary_tissue'].str.contains('HER2', na=False), 'subtype'] = 'HER2+'
    
    print(f"\nBreast cancer cell lines in DepMap: {len(breast_lines)}")
    print("\nSubtype distribution:")
    for subtype, count in breast_lines['subtype'].value_counts().items():
        lines = breast_lines[breast_lines['subtype'] == subtype]['ccle_name'].tolist()
        print(f"  {subtype}: {count} ({', '.join(lines[:5])}{'...' if len(lines) > 5 else ''})")
    
    return breast_lines


# =============================================================================
# Compound Matching
# =============================================================================
def normalize_smiles(smiles):
    """Normalize SMILES for comparison (basic cleaning)."""
    if pd.isna(smiles):
        return None
    # Take first SMILES if multiple are provided
    smiles = str(smiles).split(',')[0].strip()
    # Remove stereochemistry for fuzzy matching
    return smiles.replace('@', '').replace('/', '').replace('\\', '')


def normalize_name(name):
    """Normalize drug names for matching."""
    if pd.isna(name):
        return None
    return str(name).lower().strip().replace('-', ' ').replace('_', ' ')


def match_compounds_to_depmap(predictions, treatment_info):
    """Match our predictions to DepMap compounds."""
    print("\n" + "=" * 70)
    print("Matching Compounds to DepMap")
    print("=" * 70)
    
    # Prepare DepMap compound lookup
    depmap_by_smiles = {}
    depmap_by_name = {}
    
    for _, row in treatment_info.iterrows():
        norm_smiles = normalize_smiles(row['smiles'])
        if norm_smiles:
            depmap_by_smiles[norm_smiles] = row
        
        norm_name = normalize_name(row['name'])
        if norm_name:
            depmap_by_name[norm_name] = row
    
    # Match predictions
    matches = []
    unmatched = []
    
    for pred_type, pred_df in predictions.items():
        for _, pred_row in pred_df.iterrows():
            matched = False
            match_method = None
            depmap_row = None
            
            # Get prediction identifier
            pred_name = pred_row.get('name', pred_row.get('Compound', ''))
            pred_smiles = pred_row.get('smiles', pred_row.get('SMILES', ''))
            
            # Try SMILES matching first
            norm_pred_smiles = normalize_smiles(pred_smiles)
            if norm_pred_smiles and norm_pred_smiles in depmap_by_smiles:
                depmap_row = depmap_by_smiles[norm_pred_smiles]
                match_method = 'SMILES'
                matched = True
            
            # Try name matching
            if not matched:
                norm_pred_name = normalize_name(pred_name)
                if norm_pred_name and norm_pred_name in depmap_by_name:
                    depmap_row = depmap_by_name[norm_pred_name]
                    match_method = 'name'
                    matched = True
            
            if matched:
                matches.append({
                    'prediction_name': pred_name,
                    'prediction_smiles': pred_smiles,
                    'prediction_source': pred_type,
                    'depmap_name': depmap_row['name'],
                    'depmap_broad_id': depmap_row['broad_id'],
                    'depmap_column': depmap_row['column_name'],
                    'depmap_moa': depmap_row.get('moa', 'NA'),
                    'depmap_target': depmap_row.get('target', 'NA'),
                    'depmap_indication': depmap_row.get('indication', 'NA'),
                    'match_method': match_method,
                    **{k: v for k, v in pred_row.items() if k not in ['name', 'smiles', 'SMILES', 'Compound']}
                })
            else:
                unmatched.append({
                    'name': pred_name,
                    'smiles': pred_smiles,
                    'source': pred_type
                })
    
    matches_df = pd.DataFrame(matches)
    unmatched_df = pd.DataFrame(unmatched)
    
    print(f"\n✓ Matched compounds: {len(matches_df)}")
    print(f"✗ Unmatched compounds: {len(unmatched_df)}")
    
    if len(matches_df) > 0:
        print(f"\nMatch methods:")
        print(matches_df['match_method'].value_counts().to_string())
    
    return matches_df, unmatched_df


# =============================================================================
# Validation Analysis
# =============================================================================
def validate_against_breast_cancer(matches_df, lfc_data, breast_lines):
    """Validate predictions against breast cancer cell line viability data."""
    print("\n" + "=" * 70)
    print("Validating Against Breast Cancer Cell Lines")
    print("=" * 70)
    
    if lfc_data is None or len(lfc_data) == 0:
        print("⚠ No log fold change data available for validation")
        return None
    
    # Get breast cancer cell line IDs
    breast_line_ids = breast_lines['row_name'].tolist()
    tnbc_line_ids = breast_lines[breast_lines['subtype'] == 'TNBC']['row_name'].tolist()
    
    # Filter LFC data for breast cancer lines
    available_breast = [c for c in breast_line_ids if c in lfc_data.index]
    available_tnbc = [c for c in tnbc_line_ids if c in lfc_data.index]
    
    print(f"\nAvailable breast cancer lines in viability data: {len(available_breast)}")
    print(f"Available TNBC lines: {len(available_tnbc)}")
    
    if len(available_breast) == 0:
        print("⚠ No breast cancer cell lines found in viability data")
        return None
    
    validation_results = []
    
    for _, match in matches_df.iterrows():
        depmap_col = match['depmap_column']
        
        if depmap_col not in lfc_data.columns:
            continue
        
        # Get viability data for this compound
        breast_lfc = lfc_data.loc[available_breast, depmap_col].dropna()
        tnbc_lfc = lfc_data.loc[available_tnbc, depmap_col].dropna() if available_tnbc else pd.Series([])
        
        if len(breast_lfc) == 0:
            continue
        
        # Calculate viability statistics
        result = {
            'prediction_name': match['prediction_name'],
            'depmap_name': match['depmap_name'],
            'depmap_moa': match['depmap_moa'],
            'depmap_target': match['depmap_target'],
            'prediction_source': match['prediction_source'],
            
            # Predicted activity
            'predicted_pIC50': match.get('Best_pIC50', match.get('PARP1_pIC50', np.nan)),
            'predicted_target': match.get('Best_Target', 'Unknown'),
            'predicted_trust': match.get('Best_Trust', match.get('PARP1_Trust', 'Unknown')),
            
            # Observed viability (breast cancer)
            'breast_mean_lfc': breast_lfc.mean(),
            'breast_median_lfc': breast_lfc.median(),
            'breast_min_lfc': breast_lfc.min(),
            'breast_sensitive_count': (breast_lfc < VIABILITY_THRESHOLD).sum(),
            'breast_total_lines': len(breast_lfc),
            'breast_sensitivity_rate': (breast_lfc < VIABILITY_THRESHOLD).sum() / len(breast_lfc),
        }
        
        # TNBC-specific stats
        if len(tnbc_lfc) > 0:
            result.update({
                'tnbc_mean_lfc': tnbc_lfc.mean(),
                'tnbc_median_lfc': tnbc_lfc.median(),
                'tnbc_min_lfc': tnbc_lfc.min(),
                'tnbc_sensitive_count': (tnbc_lfc < VIABILITY_THRESHOLD).sum(),
                'tnbc_total_lines': len(tnbc_lfc),
                'tnbc_sensitivity_rate': (tnbc_lfc < VIABILITY_THRESHOLD).sum() / len(tnbc_lfc),
            })
        
        validation_results.append(result)
    
    results_df = pd.DataFrame(validation_results)
    
    if len(results_df) > 0:
        print(f"\n✓ Validated {len(results_df)} compounds against breast cancer viability")
        
        # Summary statistics
        print("\n" + "-" * 50)
        print("Validation Summary")
        print("-" * 50)
        
        if 'breast_sensitivity_rate' in results_df.columns:
            high_sens = results_df[results_df['breast_sensitivity_rate'] > 0.5]
            print(f"\nCompounds with >50% breast cancer sensitivity: {len(high_sens)}")
            
            if len(high_sens) > 0:
                print("\nTop validated hits:")
                top_cols = ['prediction_name', 'depmap_moa', 'breast_sensitivity_rate', 'breast_mean_lfc']
                available_cols = [c for c in top_cols if c in high_sens.columns]
                print(high_sens.nlargest(10, 'breast_sensitivity_rate')[available_cols].to_string(index=False))
    
    return results_df


def calculate_validation_metrics(validation_df):
    """Calculate validation metrics comparing predictions to observations."""
    print("\n" + "=" * 70)
    print("Validation Metrics")
    print("=" * 70)
    
    if validation_df is None or len(validation_df) == 0:
        print("No validation data available")
        return {}
    
    metrics = {}
    
    # Filter to compounds with both predicted and observed data
    valid_df = validation_df.dropna(subset=['predicted_pIC50', 'breast_mean_lfc'])
    
    if len(valid_df) < 5:
        print(f"Insufficient data for correlation analysis ({len(valid_df)} compounds)")
        return metrics
    
    # Correlation analysis
    pred_pic50 = valid_df['predicted_pIC50']
    obs_lfc = valid_df['breast_mean_lfc']  # More negative = more sensitive
    
    # Pearson correlation (pIC50 vs -LFC, since both should be higher for more active)
    pearson_r, pearson_p = stats.pearsonr(pred_pic50, -obs_lfc)
    metrics['pearson_r'] = pearson_r
    metrics['pearson_p'] = pearson_p
    
    # Spearman correlation (rank-based)
    spearman_r, spearman_p = stats.spearmanr(pred_pic50, -obs_lfc)
    metrics['spearman_r'] = spearman_r
    metrics['spearman_p'] = spearman_p
    
    print(f"\n1. Correlation Analysis (n={len(valid_df)} compounds)")
    print(f"   Pearson r = {pearson_r:.3f} (p = {pearson_p:.2e})")
    print(f"   Spearman r = {spearman_r:.3f} (p = {spearman_p:.2e})")
    
    # Concordance analysis
    pred_active = pred_pic50 >= PREDICTION_THRESHOLD
    obs_sensitive = obs_lfc <= VIABILITY_THRESHOLD
    
    concordance_table = pd.crosstab(
        pred_active.map({True: 'Predicted Active', False: 'Predicted Inactive'}),
        obs_sensitive.map({True: 'Observed Sensitive', False: 'Observed Resistant'})
    )
    
    # Calculate concordance metrics
    if 'Observed Sensitive' in concordance_table.columns and 'Predicted Active' in concordance_table.index:
        tp = concordance_table.loc['Predicted Active', 'Observed Sensitive'] if 'Observed Sensitive' in concordance_table.columns else 0
        fp = concordance_table.loc['Predicted Active', 'Observed Resistant'] if 'Observed Resistant' in concordance_table.columns else 0
        fn = concordance_table.loc['Predicted Inactive', 'Observed Sensitive'] if 'Predicted Inactive' in concordance_table.index and 'Observed Sensitive' in concordance_table.columns else 0
        tn = concordance_table.loc['Predicted Inactive', 'Observed Resistant'] if 'Predicted Inactive' in concordance_table.index and 'Observed Resistant' in concordance_table.columns else 0
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        accuracy = (tp + tn) / len(valid_df)
        
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['accuracy'] = accuracy
        metrics['true_positives'] = tp
        metrics['false_positives'] = fp
        metrics['true_negatives'] = tn
        metrics['false_negatives'] = fn
        
        print(f"\n2. Concordance Analysis")
        print(f"   (Predicted Active: pIC50 >= {PREDICTION_THRESHOLD}, Observed Sensitive: LFC <= {VIABILITY_THRESHOLD})")
        print(f"   True Positives: {tp}")
        print(f"   False Positives: {fp}")
        print(f"   True Negatives: {tn}")
        print(f"   False Negatives: {fn}")
        print(f"   Precision: {precision:.3f}")
        print(f"   Recall: {recall:.3f}")
        print(f"   Accuracy: {accuracy:.3f}")
    
    # Enrichment analysis
    if 'breast_sensitivity_rate' in valid_df.columns:
        top_quartile = valid_df.nlargest(max(1, len(valid_df)//4), 'predicted_pIC50')
        bottom_quartile = valid_df.nsmallest(max(1, len(valid_df)//4), 'predicted_pIC50')
        
        top_sensitivity = top_quartile['breast_sensitivity_rate'].mean()
        bottom_sensitivity = bottom_quartile['breast_sensitivity_rate'].mean()
        overall_sensitivity = valid_df['breast_sensitivity_rate'].mean()
        
        enrichment_ratio = top_sensitivity / overall_sensitivity if overall_sensitivity > 0 else 0
        
        metrics['top_quartile_sensitivity'] = top_sensitivity
        metrics['bottom_quartile_sensitivity'] = bottom_sensitivity
        metrics['overall_sensitivity'] = overall_sensitivity
        metrics['enrichment_ratio'] = enrichment_ratio
        
        print(f"\n3. Enrichment Analysis")
        print(f"   Overall sensitivity rate: {overall_sensitivity:.3f}")
        print(f"   Top quartile (highest pIC50) sensitivity: {top_sensitivity:.3f}")
        print(f"   Bottom quartile (lowest pIC50) sensitivity: {bottom_sensitivity:.3f}")
        print(f"   Enrichment ratio: {enrichment_ratio:.2f}x")
    
    return metrics


def analyze_by_target(validation_df):
    """Analyze validation results by predicted target."""
    print("\n" + "=" * 70)
    print("Validation by Predicted Target")
    print("=" * 70)
    
    if validation_df is None or len(validation_df) == 0:
        print("No validation data available")
        return None
    
    if 'predicted_target' not in validation_df.columns:
        print("No target information in validation data")
        return None
    
    target_summary = validation_df.groupby('predicted_target').agg({
        'breast_mean_lfc': ['mean', 'std', 'count'],
        'breast_sensitivity_rate': 'mean',
        'predicted_pIC50': 'mean'
    }).round(3)
    
    target_summary.columns = ['_'.join(col).strip() for col in target_summary.columns]
    target_summary = target_summary.sort_values('breast_sensitivity_rate_mean', ascending=False)
    
    print("\nPerformance by predicted target:")
    print(target_summary.to_string())
    
    return target_summary


# =============================================================================
# Report Generation
# =============================================================================
def generate_validation_report(matches_df, validation_df, metrics, output_dir):
    """Generate comprehensive validation report."""
    print("\n" + "=" * 70)
    print("Generating Validation Report")
    print("=" * 70)
    
    # Save detailed results
    if matches_df is not None and len(matches_df) > 0:
        matches_df.to_csv(output_dir / 'depmap_compound_matches.csv', index=False)
        print(f"✓ Saved compound matches: {output_dir / 'depmap_compound_matches.csv'}")
    
    if validation_df is not None and len(validation_df) > 0:
        validation_df.to_csv(output_dir / 'depmap_validation_results.csv', index=False)
        print(f"✓ Saved validation results: {output_dir / 'depmap_validation_results.csv'}")
        
        # Identify validated hits (predicted active AND observed sensitive)
        validated_hits = validation_df[
            (validation_df['predicted_pIC50'] >= PREDICTION_THRESHOLD) &
            (validation_df['breast_sensitivity_rate'] > 0.3)
        ].copy()
        
        if len(validated_hits) > 0:
            validated_hits = validated_hits.sort_values('breast_sensitivity_rate', ascending=False)
            validated_hits.to_csv(output_dir / 'depmap_validated_hits.csv', index=False)
            print(f"✓ Saved validated hits: {output_dir / 'depmap_validated_hits.csv'}")
    
    # Generate summary report
    report = []
    report.append("=" * 70)
    report.append("DepMap External Validation Report")
    report.append("=" * 70)
    report.append(f"\nGenerated: {pd.Timestamp.now()}")
    
    report.append("\n\n## Summary Statistics")
    report.append("-" * 40)
    if matches_df is not None:
        report.append(f"Compounds matched to DepMap: {len(matches_df)}")
    if validation_df is not None:
        report.append(f"Compounds validated on breast cancer: {len(validation_df)}")
    
    if metrics:
        report.append("\n\n## Validation Metrics")
        report.append("-" * 40)
        for key, value in metrics.items():
            if isinstance(value, float):
                report.append(f"{key}: {value:.4f}")
            else:
                report.append(f"{key}: {value}")
    
    report.append("\n\n## Interpretation")
    report.append("-" * 40)
    
    if metrics.get('pearson_r', 0) > 0.3:
        report.append("✓ Positive correlation between predicted pIC50 and observed sensitivity")
    elif metrics.get('pearson_r', 0) > 0:
        report.append("◯ Weak positive correlation - predictions partially aligned with observations")
    else:
        report.append("⚠ No correlation detected - may indicate model limitations")
    
    if metrics.get('enrichment_ratio', 0) > 1.5:
        report.append("✓ Top predictions enriched for sensitive compounds (>1.5x)")
    elif metrics.get('enrichment_ratio', 0) > 1.0:
        report.append("◯ Modest enrichment in top predictions")
    
    if metrics.get('precision', 0) > 0.5:
        report.append("✓ Good precision - predicted actives are often truly sensitive")
    
    report.append("\n\n## Limitations")
    report.append("-" * 40)
    report.append("• DepMap uses single-dose viability, not IC50 measurements")
    report.append("• Cell line panels may not fully represent clinical response")
    report.append("• Some predicted compounds may not be in DepMap database")
    report.append("• Validation limited to compounds with matching SMILES/names")
    
    report_text = '\n'.join(report)
    
    with open(output_dir / 'depmap_validation_report.txt', 'w') as f:
        f.write(report_text)
    
    print(f"✓ Saved validation report: {output_dir / 'depmap_validation_report.txt'}")
    print("\n" + report_text)
    
    return report_text


# =============================================================================
# Mechanism Analysis
# =============================================================================
def analyze_mechanism_overlap(matches_df, validation_df):
    """Analyze overlap between predicted and known mechanisms."""
    print("\n" + "=" * 70)
    print("Mechanism Analysis")
    print("=" * 70)
    
    if matches_df is None or len(matches_df) == 0:
        print("No matched compounds for mechanism analysis")
        return
    
    # Compare predicted target vs DepMap target
    mechanism_comparison = []
    
    for _, row in matches_df.iterrows():
        pred_target = row.get('Best_Target', row.get('predicted_target', 'Unknown'))
        depmap_target = row.get('depmap_target', 'NA')
        depmap_moa = row.get('depmap_moa', 'NA')
        
        # Check for target overlap
        overlap = 'Unknown'
        if pd.notna(pred_target) and pd.notna(depmap_target):
            pred_target_clean = str(pred_target).upper()
            depmap_target_clean = str(depmap_target).upper()
            
            if pred_target_clean in depmap_target_clean:
                overlap = 'Match'
            elif any(t in depmap_target_clean for t in pred_target_clean.split(', ')):
                overlap = 'Partial'
            else:
                overlap = 'Different'
        
        mechanism_comparison.append({
            'compound': row.get('prediction_name', row.get('depmap_name', 'Unknown')),
            'predicted_target': pred_target,
            'depmap_target': depmap_target,
            'depmap_moa': depmap_moa,
            'target_overlap': overlap
        })
    
    mech_df = pd.DataFrame(mechanism_comparison)
    
    print("\nTarget overlap analysis:")
    print(mech_df['target_overlap'].value_counts().to_string())
    
    if 'Match' in mech_df['target_overlap'].values:
        print("\nExact target matches:")
        matches = mech_df[mech_df['target_overlap'] == 'Match']
        print(matches[['compound', 'predicted_target', 'depmap_target']].to_string(index=False))
    
    return mech_df


# =============================================================================
# Main Execution
# =============================================================================
def main():
    """Run complete DepMap validation pipeline."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " DepMap External Validation Pipeline ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    # Load data
    treatment_info, cell_line_info, lfc_data = load_depmap_data()
    predictions = load_predictions()
    
    if not predictions:
        print("\n❌ No predictions found to validate")
        return
    
    # Identify breast cancer cell lines
    breast_lines = identify_breast_cancer_lines(cell_line_info)
    
    # Match compounds
    matches_df, unmatched_df = match_compounds_to_depmap(predictions, treatment_info)
    
    # Validate against breast cancer viability
    validation_df = validate_against_breast_cancer(matches_df, lfc_data, breast_lines)
    
    # Calculate metrics
    metrics = calculate_validation_metrics(validation_df)
    
    # Analyze by target
    target_summary = analyze_by_target(validation_df)
    
    # Mechanism analysis
    mech_df = analyze_mechanism_overlap(matches_df, validation_df)
    
    # Generate report
    report = generate_validation_report(matches_df, validation_df, metrics, OUTPUT_DIR)
    
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " Validation Complete ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    print(f"\nOutput files saved to: {OUTPUT_DIR}")
    print("\nKey findings:")
    
    if validation_df is not None and len(validation_df) > 0:
        validated = validation_df[
            (validation_df['predicted_pIC50'] >= PREDICTION_THRESHOLD) &
            (validation_df['breast_sensitivity_rate'] > 0.3)
        ]
        print(f"• {len(validated)} compounds validated (predicted active + observed sensitive)")
        
        if 'pearson_r' in metrics:
            print(f"• Prediction-observation correlation: r = {metrics['pearson_r']:.3f}")
        
        if 'enrichment_ratio' in metrics:
            print(f"• Top predictions enrichment: {metrics['enrichment_ratio']:.2f}x baseline")


if __name__ == "__main__":
    main()
