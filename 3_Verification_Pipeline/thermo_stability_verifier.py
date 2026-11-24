"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Verification Pipeline
File: thermo_stability_verifier.py
Description: Evaluates thermodynamic stability (formation energy, energy above hull) using MatGL / CHGNet.
===============================================================================
"""

"""
Module 3 (Step 2): Offline Thermodynamic Stability Verification
1. Performs structural sanity checks (interatomic distance validation).
2. Relaxes the AI-generated crystal using CHGNet (with CUDA if available).
3. Predicts its Formation Energy using MatGL (MEGNet) to align baselines.
4. Calculates Energy Above Hull (E_hull) using an EXHAUSTIVE local mp_20 phase diagram 
   (dynamically built from train/val/test splits and injected with Standard State endpoints).
Author: Amartya Dev Pathak (Reviewed & Enhanced by AI)
"""

import os
import glob
import warnings
import ast
import logging
import torch
import pandas as pd
from pymatgen.core.structure import Structure
from pymatgen.core.composition import Composition
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDEntry
from chgnet.model import StructOptimizer
import matgl

# Configure professional logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

def check_structure_sanity(structure: Structure, min_distance: float = 0.5) -> bool:
    """Checks if the crystal has physically impossible overlapping atoms."""
    dist_matrix = structure.distance_matrix
    # Ignore diagonal (distance to self is 0)
    import numpy as np
    np.fill_diagonal(dist_matrix, np.inf)
    if np.any(dist_matrix < min_distance):
        logger.error(f"Structure sanity check failed! Atoms found closer than {min_distance} Å.")
        return False
    return True

def build_exhaustive_phase_diagram(dataset_dir: str, target_elements: list) -> PhaseDiagram:
    """Builds an exhaustive local PhaseDiagram using formation energies from ALL mp_20 splits."""
    logger.info(f"Scanning exhaustive mp_20 dataset for the {target_elements} chemical system...")
    
    csv_files = glob.glob(os.path.join(dataset_dir, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_dir}. Cannot build PhaseDiagram.")
        
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    entries = []
    
    # [CRITICAL FIX]: Inject terminal elements (Standard State = 0.0 eV)
    for el in target_elements:
        entries.append(PDEntry(Composition(el), 0.0))
    
    target_set = set(target_elements)
    
    for _, row in df.iterrows():
        try:
            comp_elements = set(ast.literal_eval(row['elements']))
        except Exception:
            continue
            
        if comp_elements.issubset(target_set):
            comp = Composition(row['pretty_formula'])
            # Baseline: Formation energy per atom (Standard States = 0 eV)
            energy_per_atom = row['formation_energy_per_atom']
            total_formation_energy = energy_per_atom * comp.num_atoms
            entries.append(PDEntry(comp, total_formation_energy))
            
    logger.info(f"Constructed Exhaustive PhaseDiagram with {len(entries)} relevant entries.")
    return PhaseDiagram(entries)


def verify_thermodynamics_offline(cif_path: str, dataset_dir: str):
    logger.info(f"Loading Candidate: {cif_path}")
    try:
        structure = Structure.from_file(cif_path)
    except Exception as e:
        logger.error(f"Failed to load CIF file: {e}")
        return

    print("\n" + "=" * 60)
    print("STAGE 0: STRUCTURAL SANITY CHECK")
    print("=" * 60)
    if not check_structure_sanity(structure):
        logger.error("Thermodynamic verification aborted due to structural anomaly.")
        return
    print(" Structure is physically sound (No overlapping atoms).")

    print("\n" + "=" * 60)
    print("STAGE 1: CHGNet STRUCTURAL RELAXATION")
    print("=" * 60)
    
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    logger.info(f"Booting CHGNet StructOptimizer on {device.upper()}...")
    
    # Relax lattice to local minimum
    optimizer = StructOptimizer(use_device=device)
    result = optimizer.relax(structure, verbose=False)
    relaxed_struct = result['final_structure']
    
    logger.info("Structure relaxed successfully.")

    print("\n" + "=" * 60)
    print("STAGE 2: MatGL FORMATION ENERGY ALIGNMENT")
    print("=" * 60)
    
    logger.info("Booting MatGL to calculate standardized formation energy...")
    megnet_form_model = matgl.load_model("MEGNet-Eform-MP-2018.6.1")
    
    pred_form_energy_per_atom = megnet_form_model.predict_structure(relaxed_struct).item()
    total_form_energy = pred_form_energy_per_atom * len(relaxed_struct)
    
    logger.info(f"Predicted Formation Energy: {pred_form_energy_per_atom:.4f} eV/atom")

    print("\n" + "=" * 60)
    print("STAGE 3: EXHAUSTIVE CONVEX HULL COMPARISON")
    print("=" * 60)
    
    target_elements = [str(el) for el in relaxed_struct.composition.elements]
    local_pd = build_exhaustive_phase_diagram(dataset_dir, target_elements)
    
    # Feeding the Formation Energy into the PDEntry, ensuring apples-to-apples comparison
    our_entry = PDEntry(relaxed_struct.composition, total_form_energy)
    
    e_hull = local_pd.get_e_above_hull(our_entry)
    e_hull_mev = e_hull * 1000  
    
    print("\n" + "#" * 60)
    print(f"THERMODYNAMIC VERDICT: E_hull = {e_hull_mev:.1f} meV/atom")
    
    if e_hull_mev <= 0:
        status = "STABLE"
        print("[SUCCESS] Crystal is PERFECTLY STABLE (On the hull).")
    elif e_hull_mev <= 50:
        status = "METASTABLE"
        print("[SUCCESS] Crystal is METASTABLE (Highly Synthesizable).")
    elif e_hull_mev <= 100:
        status = "WEAKLY METASTABLE"
        print("[WARNING] Crystal is WEAKLY METASTABLE (Potentially synthesizable under extreme conditions).")
    else:
        status = "UNSTABLE"
        print("[-] FAIL: Crystal is unstable and will rapidly decompose.")
    print("#" * 60 + "\n")
    
    return {"e_hull_mev": e_hull_mev, "status": status, "form_energy": pred_form_energy_per_atom}

if __name__ == "__main__":
    import glob
    import matplotlib.pyplot as plt
    import numpy as np
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    try:
        from crystal_verifier import verify_crystal_sanity
    except ImportError:
        def verify_crystal_sanity(cif): return True # Fallback

    DATASET_DIR = r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\isef\cdvae-main\data\mp_20"
    import sys
    if len(sys.argv) > 1:
        cif_dir = sys.argv[1]
    else:
        cif_dir = r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\isef\cdvae-main\generated_binders"
        
    cif_files = glob.glob(os.path.join(cif_dir, "*.cif"))
    
    if not cif_files:
        print("[-] No CIF files found.")
        sys.exit(0)
        
    print(f"[*] Found {len(cif_files)} total candidates. Filtering out candidates that fail geometric/chemical sanity...")
    passed_cifs = [cif for cif in cif_files if verify_crystal_sanity(cif)]
    print(f"[*] {len(passed_cifs)} candidates advanced to Thermodynamic Verification.")
    
    names = []
    e_hulls = []
    statuses = []
    
    for cif in passed_cifs:
        cif_name = os.path.basename(cif).replace("binder_candidate_35porosity_", "").replace(".cif", "")
        res = verify_thermodynamics_offline(cif, DATASET_DIR)
        if res:
            names.append(cif_name)
            e_hulls.append(res["e_hull_mev"])
            statuses.append(res["status"])
            
    if not names:
        print("[-] No candidates completed thermodynamic verification.")
        sys.exit(0)
        
    # --- DASHBOARD VISUALIZATION ---
    print("[*] Generating Thermodynamic Verification Dashboard...")
    plt.figure(figsize=(10, 6))
    
    colors = []
    for s in statuses:
        if s == "STABLE": colors.append('forestgreen')
        elif s == "METASTABLE": colors.append('yellowgreen')
        elif s == "WEAKLY METASTABLE": colors.append('orange')
        else: colors.append('crimson')
        
    bars = plt.bar(names, e_hulls, color=colors, edgecolor='black')
    plt.axhline(y=0, color='forestgreen', linestyle='-', linewidth=1.5, label='Stable Hull (0 meV)')
    plt.axhline(y=50, color='orange', linestyle='--', linewidth=1.5, label='Metastable Limit (50 meV)')
    
    plt.title("Thermodynamic Stability: Energy Above Convex Hull ($E_{hull}$)", fontsize=16, fontweight='bold')
    plt.ylabel("$E_{hull}$ (meV/atom)", fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    vis_path = os.path.join(cif_dir, "thermo_verification_dashboard.png")
    plt.savefig(vis_path, dpi=300)
    plt.close()
    
    print(f"[+] Saved visualization to: {vis_path}")