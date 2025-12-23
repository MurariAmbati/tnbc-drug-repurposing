#!/usr/bin/env python3
"""
TNBC-Scout: Step 1 - Fetch ChEMBL bioactivity data for TNBC-relevant targets.

Targets:
- PARP1 (CHEMBL3105): DNA damage repair / synthetic lethality
- EGFR (CHEMBL203): Receptor signaling important in TNBC subsets  
- PI3Kα (CHEMBL4005): PI3K pathway - common cancer driver axis

This script fetches IC50 measurements and converts them to pIC50 for ML training.
"""

import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Configuration
TARGETS = {
    "CHEMBL3105": "PARP1",
    "CHEMBL203": "EGFR", 
    "CHEMBL4005": "PIK3CA"
}

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "chembl_target_ic50.csv"
CHECKPOINT_FILE = OUTPUT_DIR / "chembl_checkpoint.csv"

# Retry settings
MAX_RETRIES = 5
RETRY_DELAY = 30  # seconds


def ic50_to_pic50_nM(ic50_nM: float) -> float:
    """
    Convert IC50 (nM) to pIC50.
    pIC50 = -log10(IC50 in molar)
    IC50[nM] -> M = nM * 1e-9
    """
    if ic50_nM <= 0:
        return None
    return -math.log10(ic50_nM * 1e-9)


def fetch_chembl_data():
    """Fetch bioactivity data from ChEMBL for each target with retry logic."""
    try:
        from chembl_webresource_client.new_client import new_client
    except ImportError:
        print("Error: chembl_webresource_client not installed.")
        print("Install with: pip install chembl_webresource_client")
        sys.exit(1)
    
    activity = new_client.activity
    molecule = new_client.molecule
    
    # Load checkpoint if exists
    all_rows = []
    completed_targets = set()
    
    if CHECKPOINT_FILE.exists():
        print(f"Found checkpoint file, loading previous progress...")
        checkpoint_df = pd.read_csv(CHECKPOINT_FILE)
        all_rows = checkpoint_df.to_dict('records')
        completed_targets = set(checkpoint_df['target_id'].unique())
        print(f"  Loaded {len(all_rows)} records for targets: {completed_targets}")
    
    for target_id, target_name in TARGETS.items():
        if target_id in completed_targets:
            print(f"\n{'='*60}")
            print(f"Skipping {target_name} ({target_id}) - already fetched")
            continue
            
        print(f"\n{'='*60}")
        print(f"Fetching data for {target_name} ({target_id})...")
        print('='*60)
        
        # Retry loop for fetching activities
        acts_list = None
        for attempt in range(MAX_RETRIES):
            try:
                # Query activities with IC50 in nM, exact values only
                acts = activity.filter(
                    target_chembl_id=target_id,
                    standard_type="IC50",
                    standard_units="nM",
                    relation="="
                ).only([
                    "molecule_chembl_id", 
                    "standard_value", 
                    "pchembl_value",
                    "assay_chembl_id",
                    "document_chembl_id"
                ])
                
                # Convert to list for progress tracking
                acts_list = list(tqdm(acts, desc=f"  Fetching {target_name} activities", unit=" records"))
                break  # Success!
                
            except Exception as e:
                print(f"\n  ⚠️  Error fetching {target_name} (attempt {attempt+1}/{MAX_RETRIES}): {str(e)[:100]}")
                if attempt < MAX_RETRIES - 1:
                    print(f"  Waiting {RETRY_DELAY}s before retry...")
                    time.sleep(RETRY_DELAY)
                else:
                    print(f"  ❌ Failed to fetch {target_name} after {MAX_RETRIES} attempts. Skipping.")
                    continue
        
        if acts_list is None:
            continue
            
        print(f"  Found {len(acts_list)} activity records")
        
        # Track unique molecules
        mol_cache = {}
        target_rows = []
        
        for a in tqdm(acts_list, desc=f"  Processing {target_name}", unit=" mol"):
            mol_id = a.get("molecule_chembl_id")
            ic50 = a.get("standard_value")
            
            if not mol_id or not ic50:
                continue
                
            try:
                ic50_val = float(ic50)
                if ic50_val <= 0 or ic50_val > 1e9:  # Filter unreasonable values
                    continue
            except (ValueError, TypeError):
                continue
            
            # Get SMILES (with caching and retry)
            if mol_id not in mol_cache:
                for mol_attempt in range(3):
                    try:
                        m = molecule.get(mol_id)
                        mol_structures = m.get("molecule_structures") if m else None
                        smi = mol_structures.get("canonical_smiles") if mol_structures else None
                        mol_cache[mol_id] = smi
                        break
                    except Exception:
                        if mol_attempt < 2:
                            time.sleep(2)
                        else:
                            mol_cache[mol_id] = None
            
            smi = mol_cache[mol_id]
            if not smi:
                continue
            
            # Use pchembl_value if available, otherwise calculate
            pchembl = a.get("pchembl_value")
            if pchembl:
                try:
                    pic50 = float(pchembl)
                except (ValueError, TypeError):
                    pic50 = ic50_to_pic50_nM(ic50_val)
            else:
                pic50 = ic50_to_pic50_nM(ic50_val)
            
            if pic50 is None:
                continue
                
            target_rows.append({
                "target_id": target_id,
                "target_name": target_name,
                "molecule_chembl_id": mol_id,
                "smiles": smi,
                "ic50_nM": ic50_val,
                "pIC50": round(pic50, 3),
                "assay_id": a.get("assay_chembl_id"),
                "doc_id": a.get("document_chembl_id")
            })
        
        print(f"  ✓ Retrieved {len(target_rows)} valid records with SMILES")
        all_rows.extend(target_rows)
        
        # Save checkpoint after each target
        checkpoint_df = pd.DataFrame(all_rows)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint_df.to_csv(CHECKPOINT_FILE, index=False)
        print(f"  💾 Checkpoint saved ({len(all_rows)} total records)")
    
    # Create DataFrame and deduplicate
    df = pd.DataFrame(all_rows)
    
    if len(df) == 0:
        print("No data fetched!")
        return None
    
    print(f"\n{'='*60}")
    print("Processing and deduplicating data...")
    print('='*60)
    
    # For duplicate SMILES per target, take median pIC50
    df_dedup = df.groupby(['target_id', 'target_name', 'smiles']).agg({
        'molecule_chembl_id': 'first',
        'ic50_nM': 'median',
        'pIC50': 'median'
    }).reset_index()
    
    df_dedup['pIC50'] = df_dedup['pIC50'].round(3)
    df_dedup['ic50_nM'] = df_dedup['ic50_nM'].round(3)
    
    print(f"\nDataset summary:")
    print(f"  Total records: {len(df_dedup)}")
    for target_id, target_name in TARGETS.items():
        count = len(df_dedup[df_dedup['target_id'] == target_id])
        print(f"  {target_name}: {count} unique compounds")
    
    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_dedup.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved to: {OUTPUT_FILE}")
    
    return df_dedup


if __name__ == "__main__":
    print("TNBC-Scout: ChEMBL Data Fetcher")
    print("=" * 60)
    print("Fetching IC50 data for TNBC-relevant targets...")
    print("Targets: PARP1, EGFR, PI3Kα (PIK3CA)")
    print()
    
    df = fetch_chembl_data()
    
    print("\n" + "=" * 60)
    print("Done! Data ready for cleaning and feature engineering.")
