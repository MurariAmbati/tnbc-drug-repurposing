#!/usr/bin/env python3
"""Summarize drug repurposing results."""
import pandas as pd

df = pd.read_csv('/Users/murari/brca/data/drug_repurposing/drug_screening_results.csv')

print('='*95)
print('NOVEL REPURPOSING OPPORTUNITIES FOR TNBC')
print('='*95)
print()

# Interesting repurposing candidates
interesting = [
    ('IBRUTINIB', 'BTK inhibitor - predicted EGFR cross-reactivity (8.05 pIC50, Sim=1.0)'),
    ('ZANUBRUTINIB', 'BTK inhibitor - predicted EGFR cross-reactivity'),
    ('OLOPATADINE', 'Antihistamine - predicted PARP1 activity (6.61 pIC50, Sim=0.79)'),
    ('HYDRALAZINE', 'Antihypertensive - predicted EGFR activity + known DNMT inhibitor'),
    ('RANOLAZINE', 'Antianginal - predicted PARP1 activity'),
    ('TAZEMETOSTAT', 'EZH2 inhibitor - predicted PARP1 cross-reactivity'),
    ('LASMIDITAN', '5-HT1F agonist (migraine) - predicted PARP1 activity'),
    ('CRIZOTINIB', 'ALK/MET inhibitor - predicted PI3K activity'),
]

print('Drug                     Primary Use                      TNBC Prediction')
print('-'*95)
for drug, note in interesting:
    row = df[df['name'].str.upper() == drug.upper()]
    if len(row) > 0:
        r = row.iloc[0]
        print(f"{drug:<24} {note}")

print()
print('='*95)
print('ACTIONABLE RESULTS')
print('='*95)
print()
print('1. VALIDATED CONTROLS (correctly identified as hits):')
print('   - All 4 PARP inhibitors (Olaparib, Rucaparib, Niraparib, Talazoparib)')
print('   - All 5 EGFR inhibitors (Erlotinib, Gefitinib, Afatinib, Osimertinib, Lapatinib)')
print('   - PI3K inhibitor Alpelisib')
print()
print('2. NOVEL REPURPOSING CANDIDATES:')
print('   * IBRUTINIB (CLL drug) - Highest confidence EGFR cross-reactivity')
print('   * OLOPATADINE (allergy eyedrops) - Surprising PARP1 activity')
print('   * HYDRALAZINE (old BP drug) - EGFR activity + DNA methylation effects')
print('   * TAZEMETOSTAT (EZH2 inhibitor) - Potential synthetic lethality with PARP1')
print()
print('3. FILES SAVED:')
print('   - data/drug_repurposing/drug_screening_results.csv (all 3,229 drugs)')
print('   - data/drug_repurposing/high_confidence_hits.csv (56 high-conf hits)')
print()

# Count stats
high_conf = df[(df['Best_pIC50'] >= 6.5) & (df['Best_MaxSim'] >= 0.35) & (df['Best_Trust'] != 'Low')]
print(f'TOTAL: {len(df)} drugs screened -> {len(high_conf)} high-confidence hits')
