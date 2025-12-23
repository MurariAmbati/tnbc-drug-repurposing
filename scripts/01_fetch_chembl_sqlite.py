#!/usr/bin/env python3
"""
TNBC-Scout: Step 1 (Alternative) - Fetch ChEMBL data using local SQLite download.

This uses chembl_downloader to download the ChEMBL SQLite database locally,
which is more reliable than the REST API when the server is having issues.

Targets:
- PARP1 (CHEMBL3105): DNA damage repair / synthetic lethality
- EGFR (CHEMBL203): Receptor signaling important in TNBC subsets  
- PI3Kα (CHEMBL4005): PI3K pathway - common cancer driver axis
"""

import math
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


def ic50_to_pic50_nM(ic50_nM: float) -> float:
    """Convert IC50 (nM) to pIC50."""
    if ic50_nM <= 0:
        return None
    return -math.log10(ic50_nM * 1e-9)


def fetch_chembl_data_sqlite():
    """Fetch bioactivity data from ChEMBL using local SQLite database."""
    import chembl_downloader
    
    print("Downloading/caching ChEMBL SQLite database...")
    print("(This may take a while on first run - ~3GB download)")
    
    all_rows = []
    
    for target_id, target_name in TARGETS.items():
        print(f"\n{'='*60}")
        print(f"Querying {target_name} ({target_id})...")
        print('='*60)
        
        # SQL query to get IC50 data with SMILES
        sql = f"""
        SELECT DISTINCT
            md.chembl_id as molecule_chembl_id,
            cs.canonical_smiles,
            a.standard_value as ic50_nM,
            a.pchembl_value,
            ass.chembl_id as assay_chembl_id,
            doc.chembl_id as document_chembl_id
        FROM activities a
        JOIN assays ass ON a.assay_id = ass.assay_id
        JOIN target_dictionary td ON ass.tid = td.tid
        JOIN compound_structures cs ON a.molregno = cs.molregno
        JOIN molecule_dictionary md ON a.molregno = md.molregno
        LEFT JOIN docs doc ON a.doc_id = doc.doc_id
        WHERE td.chembl_id = '{target_id}'
          AND a.standard_type = 'IC50'
          AND a.standard_units = 'nM'
          AND a.standard_relation = '='
          AND a.standard_value IS NOT NULL
          AND a.standard_value > 0
          AND a.standard_value < 1000000000
          AND cs.canonical_smiles IS NOT NULL
        """
        
        # Execute query using chembl_downloader
        df = chembl_downloader.query(sql)
        print(f"  Found {len(df)} records")
        
        if len(df) == 0:
            continue
        
        # Process records
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  Processing {target_name}"):
            ic50_val = float(row['ic50_nM'])
            
            # Use pchembl_value if available, otherwise calculate
            if pd.notna(row['pchembl_value']):
                pic50 = float(row['pchembl_value'])
            else:
                pic50 = ic50_to_pic50_nM(ic50_val)
            
            if pic50 is None:
                continue
            
            all_rows.append({
                "target_id": target_id,
                "target_name": target_name,
                "molecule_chembl_id": row['molecule_chembl_id'],
                "smiles": row['canonical_smiles'],
                "ic50_nM": ic50_val,
                "pIC50": round(pic50, 3),
                "assay_id": row['assay_chembl_id'],
                "doc_id": row['document_chembl_id']
            })
        
        print(f"  ✓ Processed {len([r for r in all_rows if r['target_id'] == target_id])} valid records")
    
    # Create DataFrame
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
    print("TNBC-Scout: ChEMBL Data Fetcher (SQLite version)")
    print("=" * 60)
    print("Fetching IC50 data for TNBC-relevant targets...")
    print("Targets: PARP1, EGFR, PI3Kα (PIK3CA)")
    print()
    
    df = fetch_chembl_data_sqlite()
    
    print("\n" + "=" * 60)
    print("Done! Data ready for cleaning and feature engineering.")
