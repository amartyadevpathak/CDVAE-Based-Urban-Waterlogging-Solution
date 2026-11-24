"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Verification Pipeline
File: crystal_verifier.py
Description: Checks structural validity, valency, and distances of the crystal lattice.
===============================================================================
"""

"""
Module 3 (Step 1): Geometric & Chemical Sanity Verification
Evaluates AI-generated .cif files against atomic overlap rules 
and Pauling electroneutrality principles.
Author: Amartya Dev Pathak (Optimized for Scientific Computing)
"""

import os
import math
import logging
import numpy as np
from pymatgen.core.structure import Structure
from smact.screening import smact_validity

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def verify_crystal_sanity(cif_path: str, min_distance_angstroms: float = 0.75) -> bool:
    """Runs geometric and chemical sanity checks on a generated crystal. Returns True if passed."""
    
    if not os.path.exists(cif_path):
        logger.error(f"Could not find {cif_path}")
        return False

    logger.info(f"Loading Candidate Blueprint: {cif_path}")
    try:
        structure = Structure.from_file(cif_path)
    except Exception as e:
        logger.error(f"Invalid CIF file format: {e}")
        return False
    
    print("-" * 60)
    print("TEST 1: GEOMETRIC SANITY (HARD-SPHERE CLASH CHECK)")
    print("-" * 60)
    
    dist_mat = structure.distance_matrix
    np.fill_diagonal(dist_mat, np.inf)
    min_dist_found = np.min(dist_mat)
    
    overlap_passed = min_dist_found >= min_distance_angstroms
    
    if overlap_passed:
        print(f"[+] PASS: No atomic overlaps. Minimum interatomic distance is {min_dist_found:.3f} Å.")
    else:
        print(f"[-] FAIL: Impossible geometry. Atoms are overlapping at {min_dist_found:.3f} Å. (Threshold: {min_distance_angstroms} Å).")

    print("\n" + "-" * 60)
    print("TEST 2: CHEMICAL SANITY (PAULING ELECTRONEUTRALITY)")
    print("-" * 60)
    
    composition = structure.composition.get_el_amt_dict()
    elements = list(composition.keys())
    counts = [int(c) for c in composition.values()]
    
    # Lowest common denominator for SMACT
    common_divisor = math.gcd(*counts)
    reduced_stoich = [c // common_divisor for c in counts]
    
    formula = structure.composition.reduced_formula
    print(f"[*] Chemical Formula: {formula}")
    print(f"[*] Elements: {elements}")
    print(f"[*] Reduced Stoichiometry: {reduced_stoich}")
    
    # Query SMACT oxidation state constraints using Pauling rules
    try:
        validity_passed = smact_validity(formula, use_pauling_test=True, include_alloys=True)
    except Exception as e:
        logger.warning(f"SMACT check encountered a soft failure: {e}. Defaulting to False.")
        validity_passed = False
    
    if validity_passed:
        print(f"[+] PASS: {formula} satisfies Pauling electroneutrality rules.")
    else:
        print(f"[-] FAIL: {formula} violates fundamental charge neutrality or electronegativity.")
        
    print("\n" + "=" * 60)
    if overlap_passed and validity_passed:
        print("[SUCCESS] Crystal candidate passed basic physical and chemical laws.")
        print("          Proceed to Thermodynamic Validation (Step 2).")
        print("=" * 60 + "\n")
        return True
    else:
        print("[REJECT] Crystal candidate violated fundamental laws. Discard and re-run optimization.")
        print("=" * 60 + "\n")
        return False

if __name__ == "__main__":
    import glob
    
    # Path to the exported CIF files
    import sys
    if len(sys.argv) > 1:
        cif_dir = sys.argv[1]
    else:
        cif_dir = r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\isef\cdvae-main\generated_binders"
        
    cif_files = glob.glob(os.path.join(cif_dir, "*.cif"))
    
    if not cif_files:
        print(f"[-] No .cif files found in {cif_dir}. Please run optimize_binder.py first.")
    else:
        print(f" Found {len(cif_files)} generated crystals. Running verification...\n")
        
        import matplotlib.pyplot as plt
        import numpy as np
        
        passed_crystals = []
        
        # Data for visualization
        crystal_names = []
        min_distances = []
        pauling_results = []
        
        for cif in cif_files:
            cif_name = os.path.basename(cif).replace("binder_candidate_35porosity_", "").replace(".cif", "")
            crystal_names.append(cif_name)
            
            #  Extractig  Data Manually for Plotting 
            try:
                struct = Structure.from_file(cif)
                dist_mat = struct.distance_matrix
                np.fill_diagonal(dist_mat, np.inf)
                min_dist = np.min(dist_mat)
                
                formula = struct.composition.reduced_formula
                try:
                    p_pass = smact_validity(formula, use_pauling_test=True, include_alloys=True)
                except:
                    p_pass = False
                    
            except Exception as e:
                min_dist = 0
                p_pass = False
                
            min_distances.append(min_dist)
            pauling_results.append(p_pass)
            
            # --- Run Standard Output ---
            if verify_crystal_sanity(cif):
                passed_crystals.append(cif)
                
        print(f" SUMMARY: {len(passed_crystals)}/{len(cif_files)} crystals passed Sanity Verification.")
        
        # --- GENERATE DASHBOARD VISUALIZATION ---
        print("Generating Verification Dashboard Visualization...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Geometric Sanity (Distances)
        colors_dist = ['mediumseagreen' if d >= 0.75 else 'crimson' for d in min_distances]
        ax1.bar(crystal_names, min_distances, color=colors_dist, edgecolor='black')
        ax1.axhline(y=0.75, color='red', linestyle='--', linewidth=2, label='Clash Threshold (0.75 A)')
        ax1.set_title("Geometric Sanity: Minimum Interatomic Distance", fontsize=14, fontweight='bold')
        ax1.set_ylabel("Distance (Angstroms)", fontsize=12)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_xticklabels(crystal_names, rotation=45, ha='right')
        
        # Plot 2: Chemical Sanity (Pauling Rule)
        colors_chem = ['mediumseagreen' if p else 'crimson' for p in pauling_results]
        labels_chem = ['PASS (Neutral)' if p else 'FAIL (Unstable)' for p in pauling_results]
        ax2.bar(crystal_names, [1]*len(crystal_names), color=colors_chem, edgecolor='black')
        for i, (name, label) in enumerate(zip(crystal_names, labels_chem)):
            ax2.text(i, 0.5, label, ha='center', va='center', color='white', fontweight='bold', fontsize=12, rotation=90)
        ax2.set_title("Chemical Sanity: Pauling Electroneutrality", fontsize=14, fontweight='bold')
        ax2.set_yticks([])
        ax2.set_xticklabels(crystal_names, rotation=45, ha='right')
        
        plt.tight_layout()
        vis_path = os.path.join(cif_dir, "verification_dashboard.png")
        plt.savefig(vis_path, dpi=300)
        plt.close()
        print(f"Saved visualization to: {vis_path}")
        
        if passed_crystals:
            print("[*] Ready to move to Step 2: Thermodynamic Stability Verifier.")
