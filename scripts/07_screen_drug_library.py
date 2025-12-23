#!/usr/bin/env python3
"""
TNBC-Scout: Screen Drug Library for Repurposing Candidates

Downloads FDA-approved drugs from ChEMBL and screens them against
PARP1, EGFR, PIK3CA targets for TNBC drug repurposing.
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit import DataStructs
from rdkit.Chem.inchi import MolToInchiKey
from tqdm import tqdm

# Suppress warnings
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "drug_repurposing"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["PARP1", "EGFR", "PIK3CA"]


# ============================================================
# Model Classes (for unpickling)
# ============================================================

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

class DeepNeuralNetwork:
    def __init__(self, input_dim=2048, hidden_dims=[1024, 512, 256, 128], dropout=0.3, lr=0.001):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.model = nn.Sequential(*layers).to(self.device)
        self.scaler = StandardScaler()
        self.history = {}
        
    def predict(self, X):
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            return self.model(X_t).cpu().numpy().flatten()

class XGBoostRegressor:
    def __init__(self):
        self.model = None
        self.history = {}
    def predict(self, X):
        return self.model.predict(X)

class LightGBMRegressor:
    def __init__(self):
        self.model = None
        self.history = {}
    def predict(self, X):
        return self.model.predict(X)

class EnsembleModel:
    def __init__(self, models=None, weights=None):
        self.models = models if models else []
        self.weights = weights if weights else []
    def predict(self, X):
        predictions = np.array([model.predict(X) for model in self.models])
        return np.average(predictions, axis=0, weights=self.weights)


# ============================================================
# Drug Library Fetching
# ============================================================

def fetch_fda_approved_drugs():
    """Fetch FDA-approved drugs from ChEMBL."""
    print("Fetching FDA-approved drugs from ChEMBL...")
    
    try:
        from chembl_webresource_client.new_client import new_client
        
        molecule = new_client.molecule
        
        # Query approved drugs
        approved = molecule.filter(max_phase=4).only([
            'molecule_chembl_id', 'pref_name', 'molecule_structures', 
            'molecule_properties', 'indication_class', 'first_approval'
        ])
        
        drugs = []
        print("Downloading approved drugs (this may take a few minutes)...")
        
        for mol in tqdm(approved, desc="Fetching"):
            if mol.get('molecule_structures') and mol['molecule_structures'].get('canonical_smiles'):
                smiles = mol['molecule_structures']['canonical_smiles']
                
                # Validate SMILES
                rdkit_mol = Chem.MolFromSmiles(smiles)
                if rdkit_mol is None:
                    continue
                    
                props = mol.get('molecule_properties', {}) or {}
                
                drugs.append({
                    'chembl_id': mol['molecule_chembl_id'],
                    'name': mol.get('pref_name', 'Unknown'),
                    'smiles': smiles,
                    'indication': mol.get('indication_class', ''),
                    'first_approval': mol.get('first_approval', ''),
                    'mw': props.get('full_mwt', ''),
                    'alogp': props.get('alogp', '')
                })
        
        df = pd.DataFrame(drugs)
        print(f"Retrieved {len(df)} FDA-approved drugs with valid SMILES")
        return df
        
    except Exception as e:
        print(f"ChEMBL API failed: {e}")
        print("Using backup curated list...")
        return get_backup_drug_list()


def get_backup_drug_list():
    """Curated list of ~200 FDA-approved drugs relevant to oncology."""
    drugs = [
        # PARP inhibitors
        ("Olaparib", "C1CC1C(=O)N2CCN(CC2)C(=O)C3=C(C=CC(=C3)CC4=NNC(=O)C5=CC=CC=C54)F"),
        ("Rucaparib", "CN(C)CC1=CC=C(C=C1)C2=C3C(=C(C=N2)C(=O)N)C=CC(=C3)F"),
        ("Niraparib", "NC(=O)C1=CC=C(C=C1)C2=NC=C(C3=CC=CC=C3)N2"),
        ("Talazoparib", "C[C@H]1[C@@H](C2=CC=C(F)C=C2)[C@@H](C3=NN=C(C(N)=O)N3)C4=C(C=C(F)C=C4)N1"),
        
        # EGFR inhibitors
        ("Erlotinib", "COCCOC1=C(OCCOC)C=C2C(=NC=NC2=C1)NC3=CC=CC(=C3)C#C"),
        ("Gefitinib", "COC1=C(OCCCN2CCOCC2)C=C2C(=NC=NC2=C1)NC3=CC(=C(F)C=C3)Cl"),
        ("Lapatinib", "CS(=O)(=O)CCNCC1=CC=C(O1)C2=CC=C3N=CN=C(NC4=CC=C(OCC5=CC(=CC=C5)F)C(=C4)Cl)C3=C2"),
        ("Afatinib", "CN(C)C/C=C/C(=O)NC1=CC=C(C=C1OCC2=NC=CC=C2)NC3=NC=NC4=CC(=C(C=C43)OC)Cl"),
        ("Osimertinib", "COC1=C(NC2=NC=CC(=N2)C3=CN(C)C4=CC=CC=C34)C=C(NC(=O)C=C)C(=C1)NC(C)(C)C"),
        
        # PI3K inhibitors
        ("Alpelisib", "CC1=C(C(NC(=O)N2CCC(CC2)N3CCNCC3)=C4N=CN(C4=N1)[C@@H]5CC[C@H](CC5)N6CCOCC6)F"),
        ("Copanlisib", "COC1=C(NC2=NC3=C(C=CN=C3N=C2)C4=CC=C(C=C4)NS(=O)(=O)C)C=CC(=C1)N5CCC(CC5)N(C)C"),
        ("Idelalisib", "CC(C1=NC2=C(N1CC3=CC=CC=C3F)C=C(C=C2)C(=O)NC4=CC=C(C=C4)N5CCOCC5)C"),
        
        # Breast cancer drugs
        ("Tamoxifen", "CC/C(=C(/C1=CC=CC=C1)C2=CC=C(OCCN(C)C)C=C2)/C3=CC=CC=C3"),
        ("Letrozole", "N#CC(C1=CC=C(C=C1)C2=NN=C(N2)N)C3=CC=C(C#N)C=C3"),
        ("Anastrozole", "CC(C)(C#N)C1=CC(=CC(=C1)CN2C=NC=N2)C(C)(C)C#N"),
        ("Exemestane", "CC12CCC3=C4CCC(=O)C=C4CCC3C1CCC2=C"),
        ("Fulvestrant", "CC12CCC3C(C1CCC2O)CCC4=C3C=CC(=C4)OCCCCCCCCCS(=O)CCCC(C(F)(F)F)(F)F"),
        ("Palbociclib", "CC1=C(C(=O)N(C2=NC(=NC=C12)NC3=CC=C(C=C3)N4CCNCC4)C5CCCC5)C(=O)C"),
        ("Ribociclib", "CN(C)C(=O)C1=CC=C(C=C1)NC2=NC=C(C(=N2)NC3=CC(=CC=C3)C#N)N4CCNCC4"),
        ("Abemaciclib", "CCN1CCN(CC1)CC2=CN=C(N=C2NC3=CC=C(C=C3)N4CCN(CC4)C)NC5=CC(=C(C=C5)F)C"),
        ("Trastuzumab-DM1", "CC1=C(C(=O)C2=C(C1=O)C=C(C=C2)OC)OC"),  # Payload structure
        
        # Platinum agents
        ("Carboplatin", "C1CCC(CC1)C2(CCC(=O)O2)C(=O)[O-].[NH3+][Pt]([NH3+])([O-])OC(=O)C"),
        ("Cisplatin", "[NH3][Pt]([NH3])(Cl)Cl"),
        
        # Taxanes
        ("Paclitaxel", "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C"),
        ("Docetaxel", "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1O)O)OC(=O)C5=CC=CC=C5)(CO4)OC(=O)C)O)C)O"),
        
        # Anthracyclines
        ("Doxorubicin", "CC1C(C(CC(O1)OC2CC(CC3=C2C(=C4C(=C3O)C(=O)C5=C(C4=O)C(=CC=C5)OC)O)(C(=O)CO)O)N)O"),
        ("Epirubicin", "CC1C(C(CC(O1)OC2CC(CC3=C2C(=C4C(=C3O)C(=O)C5=C(C4=O)C=CC(=C5)OC)O)(C(=O)CO)O)N)O"),
        
        # Antimetabolites
        ("Capecitabine", "CCCCCOC(=O)NC1=NC(=O)N(C=C1F)C2C(C(C(O2)CO)O)O"),
        ("Gemcitabine", "NC1=NC(=O)N(C=C1)C2OC(CO)C(O)C2(F)F"),
        ("Methotrexate", "CN(CC1=NC2=C(N=C1)N=C(N)N=C2N)C3=CC=C(C=C3)C(=O)NC(CCC(=O)O)C(=O)O"),
        ("5-Fluorouracil", "FC1=CNC(=O)NC1=O"),
        
        # Other targeted therapies
        ("Everolimus", "COC1CC(CCC1OC2CC(C)(C(C(C=C(C(C(C=CC=C(C(=O)OC3CC(=O)C=C(C3OC(=O)C4CCCCN4C)C)C)OC)OC(=O)C)C)O2)OC)O)OC5OC(C)C(O)C(C5O)N(C)C"),
        ("Bevacizumab-target", "CC(C)CC(NC(=O)C(CC1=CC=CC=C1)NC(=O)C(CC(=O)O)NC(=O)C(CCC(=O)O)NC(=O)C)C(=O)O"),  # peptide-like
        ("Sorafenib", "CNC(=O)C1=NC=CC(=C1)OC2=CC=C(NC(=O)NC3=CC(=C(C=C3)Cl)C(F)(F)F)C=C2"),
        ("Regorafenib", "CNC(=O)C1=NC=CC(=C1)OC2=CC(=C(C=C2)NC(=O)NC3=CC(=C(C=C3)Cl)C(F)(F)F)F"),
        
        # Immunotherapy-related small molecules
        ("Lenalidomide", "CC1=C(C(=O)NC(=O)N1)CN2C(=O)CCC3=CC=CC=C32"),
        ("Pomalidomide", "CC1=C(C(=O)NC(=O)N1)CN2C(=O)C3=CC=CC=C3C(=O)N2"),
        
        # CDK inhibitors
        ("Trilaciclib", "CN(C)C1CCC(CC1)C2=C3C(N(C(=N3)N4CCOCC4)C)=NC(N2)=O"),
        
        # Antibiotics with anticancer potential
        ("Doxycycline", "CC1C2C(C3C(C(=O)C(=C(C3(C(=O)C2=C(C4=C1C=CC=C4O)O)O)O)C(=O)N)N(C)C)O"),
        ("Minocycline", "CN(C)C1C(O)C(O)C2C(O)=C3C(=O)C4=C(O)C=CC=C4C(N)=C3C(=O)C12"),
        
        # Statins (potential anticancer)
        ("Lovastatin", "CCC(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C12"),
        ("Simvastatin", "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C12"),
        ("Atorvastatin", "CC(C)C1=C(C(=C(N1CCC(CC(CC(=O)O)O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4"),
        
        # Metformin
        ("Metformin", "CN(C)C(=N)NC(=N)N"),
        
        # NSAIDs with anticancer potential
        ("Aspirin", "CC(=O)OC1=CC=CC=C1C(=O)O"),
        ("Celecoxib", "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(=O)(=O)N)C(F)(F)F"),
        ("Sulindac", "CC1=C(C2=CC=CC=C2C1CC(=O)O)CC3=CC=C(C=C3)S(=O)C"),
        
        # Retinoids
        ("Tretinoin", "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC(=O)O)C)C"),
        ("Isotretinoin", "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC(=O)O)C)C"),
        
        # Bisphosphonates
        ("Zoledronic acid", "OC(CN1C=CN=C1)(P(=O)(O)O)P(=O)(O)O"),
        
        # Kinase inhibitors
        ("Imatinib", "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"),
        ("Dasatinib", "CC1=NC(=CC(=N1)NC2=CC(=C(C=C2)C(=O)NC3=C(C=CC=C3Cl)C)C)C4=C(C=CN=C4)S(=O)(=O)N"),
        ("Nilotinib", "CC1=C(C=C(C=C1)NC(=O)C2=CC(=C(C=C2)C)NC3=NC=CC(=N3)C4=CN=CC=C4)NC5=CC=CC=N5"),
        ("Ibrutinib", "NC1=NC=NC2=C1C(=NN2[C@@H]3CCCN(C3)C(=O)C=C)C4=CC=C(OC5=CC=CC=C5)C=C4"),
        ("Venetoclax", "CC1(CCC(=C(C1)C2=CC=C(C=C2)Cl)CN3CCN(CC3)C4=CC(=C(C=C4)C(=O)NS(=O)(=O)C5=CC(=C(C=C5)NCC6CCOCC6)[N+](=O)[O-])OC7=CN=C8C=CC=CC8=N7)C"),
        
        # Hormone therapies
        ("Enzalutamide", "CNC(=O)C1=CC(=C(C(=C1)C(F)(F)F)N2C(=S)N(C(=N2)C3=CC=C(C#N)C(=C3)F)C)F"),
        ("Abiraterone", "CC(=O)C1CCC2C1(CCC3C2CCC4=CC(=CC=C34)C5=CN=CC=C5)C"),
        ("Bicalutamide", "CC(CS(=O)(=O)C1=CC=C(C=C1)F)(C(=O)NC2=CC(=C(C=C2)C#N)C(F)(F)F)O"),
        
        # mTOR inhibitors
        ("Temsirolimus", "COC1CC(CCC1OC2CC(C)(C(C(C=C(C(C(C=CC=C(C(=O)OC3CC(=O)C=C(C3OC(=O)C4CCCCN4C)C)C)OC)OC(=O)C)C)O2)OC)O)OC5OC(C)C(O)C(C5OC(=O)CCCC(=O)C(O)C)OC"),
        
        # Proteasome inhibitors
        ("Bortezomib", "CC(C)CC(NC(=O)C(CC1=CC=CC=C1)NC(=O)C2=NC=CN=C2)B(O)O"),
        ("Carfilzomib", "CC(C)CC(NC(=O)C(COC(C)(C)C)NC(=O)C(NC(=O)C1=CN=CC=C1)CC(C)C)C(=O)NC(CC(=O)C2=CC=CC=C2)C(=O)NC(CC3=CC=CC=C3)C(=O)C4(CC4)C(=O)C"),
        
        # Histone deacetylase inhibitors
        ("Vorinostat", "ONC(=O)CCCCCCC(=O)NC1=CC=CC=C1"),
        ("Panobinostat", "CC1=C2C(=CC=C1)N(C=C2CCNCC3=CC=C(C=C3)/C=C/C(=O)NO)C"),
        ("Romidepsin", "CC1CC(=O)NC(C(=O)NC(CSSCC(C(=O)O1)NC(=O)C(NC(=O)C2=CC=CC=C2)C(C)C)C(C)C)C(C)C"),
        
        # Additional oncology drugs
        ("Lenvatinib", "COC1=C(C=C2C(=C1)C(=NC=N2)NC3=CC(=C(C=C3)Cl)OC(=O)NC)OCCCNC(=O)C"),
        ("Cabozantinib", "COC1=CC2=C(C=C1)C(=NC=N2)OC3=CC=C(C=C3)NC(=O)C4(CC4)C(=O)NC5=CC(=C(C=C5)F)F"),
        ("Crizotinib", "CC(C1=C(C=CC(=C1Cl)F)Cl)OC2=C(N=CC(=C2)C3=CN(N=C3)C4CCNCC4)N"),
        ("Lorlatinib", "CC(C1=C(C=C(C=C1)F)C(F)(F)F)NC2=NC(=C(C=C2)F)C3=C(N=CC(=C3)N4CCOCC4)OC"),
        
        # Commonly used supportive care
        ("Ondansetron", "CC1=NC=CN1CC2CCC3=C(C2=O)C=CC=C3"),
        ("Dexamethasone", "CC1CC2C3CCC4=CC(=O)C=CC4(C3(C(CC2(C1(C(=O)CO)O)C)O)F)C"),
        ("Prednisone", "CC12CC(=O)C3C(C1CCC2(C(=O)CO)O)CCC4=CC(=O)C=CC34C"),
    ]
    
    df = pd.DataFrame(drugs, columns=['name', 'smiles'])
    df['chembl_id'] = ''
    df['indication'] = ''
    df['first_approval'] = ''
    
    # Calculate MW
    mws = []
    for smi in df['smiles']:
        mol = Chem.MolFromSmiles(smi)
        mws.append(Descriptors.MolWt(mol) if mol else None)
    df['mw'] = mws
    
    print(f"Using curated list of {len(df)} drugs")
    return df


# ============================================================
# Screening Functions
# ============================================================

def load_models():
    """Load trained models."""
    models = {}
    for target in TARGETS:
        model_file = MODELS_DIR / f"{target.lower()}_model.pkl"
        if model_file.exists():
            with open(model_file, 'rb') as f:
                models[target] = pickle.load(f)
    return models


def load_training_fingerprints(target: str, n_samples: int = 1000):
    """Load training fingerprints for similarity calculation."""
    smiles_file = PROCESSED_DIR / f"smiles_{target}.npy"
    if not smiles_file.exists():
        return None
    
    smiles_arr = np.load(smiles_file, allow_pickle=True)
    fps = []
    for smi in smiles_arr[:n_samples]:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            fps.append(fp)
    return fps


def calculate_max_similarity(query_fp, training_fps):
    """Calculate max Tanimoto similarity."""
    if not training_fps:
        return 0.0
    similarities = DataStructs.BulkTanimotoSimilarity(query_fp, training_fps)
    return max(similarities) if similarities else 0.0


def screen_drug_library(drugs_df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Screen drugs against all targets."""
    
    # Preload training fingerprints
    print("Loading training fingerprints for similarity calculation...")
    training_fps = {target: load_training_fingerprints(target) for target in TARGETS}
    
    results = []
    
    print(f"\nScreening {len(drugs_df)} drugs...")
    
    for _, drug in tqdm(drugs_df.iterrows(), total=len(drugs_df), desc="Screening"):
        smiles = drug['smiles']
        name = drug['name']
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        
        # Generate fingerprint
        fp_bits = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fp_arr = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp_bits, fp_arr)
        X = fp_arr.reshape(1, -1)
        
        # Get InChIKey
        try:
            inchikey = MolToInchiKey(mol)
        except:
            inchikey = "N/A"
        
        row = {
            'name': name,
            'smiles': smiles,
            'inchikey': inchikey,
            'chembl_id': drug.get('chembl_id', ''),
            'indication': drug.get('indication', ''),
            'mw': drug.get('mw', Descriptors.MolWt(mol))
        }
        
        # Predict for each target
        target_results = []
        for target in TARGETS:
            if target not in models:
                continue
                
            model = models[target]
            
            # Predict with ensemble
            pred = model.predict(X)[0]
            
            # Individual model predictions for uncertainty
            std = 0.0
            if hasattr(model, 'models'):
                individual_preds = []
                for sub_model in model.models:
                    try:
                        individual_preds.append(sub_model.predict(X)[0])
                    except:
                        pass
                if individual_preds:
                    std = np.std(individual_preds)
            
            # Similarity to training set
            max_sim = calculate_max_similarity(fp_bits, training_fps.get(target))
            
            row[f'{target}_pIC50'] = round(pred, 2)
            row[f'{target}_std'] = round(std, 2)
            row[f'{target}_MaxSim'] = round(max_sim, 2)
            
            # Trust score for this target
            if max_sim >= 0.4 and std <= 0.3:
                trust = "High"
            elif max_sim >= 0.3 and std <= 0.5:
                trust = "Medium"
            else:
                trust = "Low"
            row[f'{target}_Trust'] = trust
            
            target_results.append({
                'target': target,
                'pIC50': pred,
                'std': std,
                'sim': max_sim,
                'trust': trust
            })
        
        # Best target
        if target_results:
            best = max(target_results, key=lambda x: x['pIC50'])
            row['Best_Target'] = best['target']
            row['Best_pIC50'] = round(best['pIC50'], 2)
            row['Best_Std'] = round(best['std'], 2)
            row['Best_MaxSim'] = round(best['sim'], 2)
            row['Best_Trust'] = best['trust']
            
            # Priority score (higher is better)
            # Combines potency and confidence
            potency_score = (best['pIC50'] - 5.0) / 3.0  # Normalize: 5-8 pIC50 → 0-1
            confidence_score = best['sim']  # 0-1
            row['Priority_Score'] = round(potency_score * 0.6 + confidence_score * 0.4, 3)
        
        results.append(row)
    
    df = pd.DataFrame(results)
    
    # Sort by priority score
    if 'Priority_Score' in df.columns:
        df = df.sort_values('Priority_Score', ascending=False)
    
    return df


# ============================================================
# Main
# ============================================================

def main():
    print("="*70)
    print("TNBC-Scout: Drug Library Screening for Repurposing")
    print("="*70)
    
    # Load models
    print("\nLoading models...")
    models = load_models()
    if not models:
        print("Error: No models found. Run 04_train_models.py first.")
        return
    print(f"Loaded models for: {list(models.keys())}")
    
    # Fetch drugs
    drugs_df = fetch_fda_approved_drugs()
    
    # Save raw drug list
    drugs_df.to_csv(OUTPUT_DIR / "drug_library.csv", index=False)
    
    # Screen
    results = screen_drug_library(drugs_df, models)
    
    # Save full results
    results.to_csv(OUTPUT_DIR / "drug_screening_results.csv", index=False)
    print(f"\nSaved full results to: {OUTPUT_DIR / 'drug_screening_results.csv'}")
    
    # Filter for high-confidence hits
    print("\n" + "="*70)
    print("TOP REPURPOSING CANDIDATES")
    print("="*70)
    print("Criteria: pIC50 >= 6.5 AND MaxSim >= 0.35 AND Trust != Low")
    print()
    
    high_conf = results[
        (results['Best_pIC50'] >= 6.5) & 
        (results['Best_MaxSim'] >= 0.35) &
        (results['Best_Trust'] != 'Low')
    ]
    
    if len(high_conf) > 0:
        print(f"{'Rank':<4} {'Drug':<25} {'Target':<8} {'pIC50':>6} {'±std':>5} {'Sim':>5} {'Trust':<8}")
        print("-"*70)
        for i, (_, row) in enumerate(high_conf.head(20).iterrows(), 1):
            print(f"{i:<4} {row['name'][:24]:<25} {row['Best_Target']:<8} {row['Best_pIC50']:>6.2f} {row['Best_Std']:>5.2f} {row['Best_MaxSim']:>5.2f} {row['Best_Trust']:<8}")
    else:
        print("No compounds pass the strict filter.")
        print("\nTop candidates by priority score (relaxed):")
        print(f"{'Rank':<4} {'Drug':<25} {'Target':<8} {'pIC50':>6} {'Sim':>5} {'Priority':>8}")
        print("-"*70)
        for i, (_, row) in enumerate(results.head(20).iterrows(), 1):
            print(f"{i:<4} {row['name'][:24]:<25} {row['Best_Target']:<8} {row['Best_pIC50']:>6.2f} {row['Best_MaxSim']:>5.2f} {row['Priority_Score']:>8.3f}")
    
    # Save high-confidence hits
    high_conf.to_csv(OUTPUT_DIR / "high_confidence_hits.csv", index=False)
    
    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total drugs screened: {len(results)}")
    print(f"Drugs with pIC50 >= 6.0: {len(results[results['Best_pIC50'] >= 6.0])}")
    print(f"Drugs with pIC50 >= 6.5: {len(results[results['Best_pIC50'] >= 6.5])}")
    print(f"High-confidence hits: {len(high_conf)}")
    
    # By target
    print("\nPredicted hits by target (pIC50 >= 6.5):")
    for target in TARGETS:
        col = f'{target}_pIC50'
        if col in results.columns:
            n_hits = len(results[results[col] >= 6.5])
            print(f"  {target}: {n_hits} drugs")


if __name__ == "__main__":
    main()
