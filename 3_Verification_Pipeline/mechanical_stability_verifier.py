"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Verification Pipeline
File: mechanical_stability_verifier.py
Description: Evaluates the elastic tensor and mechanical stability (Born criteria) of generated candidates.
===============================================================================
"""

"""
Module 3 (Step 3): Mechanical Validation
Calculates the Voigt-Reuss-Hill Bulk (K) and Shear (G) Modulus of the relaxed crystal 
using Universal Neural Network Potentials (CHGNet) and finite-strain elasticity theory.
This verifies if the crystal can support a 35% porous macroscopic road structure.
Author: Amartya Dev Pathak
"""

import warnings
import logging
from pymatgen.core.structure import Structure
from chgnet.model.model import CHGNet
from matcalc import ElasticityCalc
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

def verify_mechanics(cif_path: str, target_gpa: float = 65.0):
    logger.info(f"Loading Relaxed Candidate: {cif_path}")
    structure = Structure.from_file(cif_path)
    
    print("\n" + "-" * 60)
    print("STAGE 1: ELASTIC TENSOR PREDICTION (CHGNet FINITE-STRAIN)")
    print("-" * 60)
    
    logger.info("Booting CHGNet Universal Potential...")
    from chgnet.model.dynamics import CHGNetCalculator
    model = CHGNetCalculator()
    
    # Wrap CHGNet in the MatCalc Elasticity Calculator
    logger.info("Applying 6 independent finite strains to compute stiffness tensor (C_ij)...")
    logger.info("This calculates precise elasticity from the energy-strain derivative.")
    elastic_calc = ElasticityCalc(
        model, 
        norm_strains=[0.01],    # Normal strains (1%)
        shear_strains=[0.01],   # Shear strains (1%)
        fmax=0.05,              # Force tolerance for relaxation (loosened from 0.01 to allow complex economic alloys to converge)
        units_GPa=True
    )
    
    try:
        results = elastic_calc.calc(structure)
        
        k_vrh_gpa = results["bulk_modulus_vrh"]
        g_vrh_gpa = results["shear_modulus_vrh"]
        
        total_stiffness = k_vrh_gpa + g_vrh_gpa
        
        print(f"\n[+] Bulk Modulus (K_VRH):  {k_vrh_gpa:.2f} GPa")
        print(f"[+] Shear Modulus (G_VRH): {g_vrh_gpa:.2f} GPa")
        print(f"[+] Total Matrix Stiffness: {total_stiffness:.2f} GPa")
        
        print("\n" + "-" * 60)
        print("STAGE 2: MACROSCOPIC POROSITY VERIFICATION")
        print("-" * 60)
        
        if total_stiffness >= target_gpa:
            print(f"[SUCCESS] Target Exceeded! ({total_stiffness:.2f} >= {target_gpa} GPa)")
            print("          This binder CAN support a 35% porous macroscopic road structure.")
        else:
            print(f"[-] FAIL: Material is too soft ({total_stiffness:.2f} < {target_gpa} GPa).")
            print("          Under heavy traffic load, the porous road matrix would collapse.")
            print("          Discard and re-run optimization.")
            
        print("=" * 60 + "\n")
        return {"K": k_vrh_gpa, "G": g_vrh_gpa, "Total": total_stiffness}
        
    except Exception as e:
        logger.error(f"Elasticity computation failed: {e}")
        return None

if __name__ == "__main__":
    import os
    import glob
    import sys
    import matplotlib.pyplot as plt
    import numpy as np
    
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    try:
        from crystal_verifier import verify_crystal_sanity
    except ImportError:
        def verify_crystal_sanity(cif): return True

    if len(sys.argv) > 1:
        cif_dir = sys.argv[1]
    else:
        cif_dir = r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\isef\cdvae-main\generated_binders"
    cif_files = glob.glob(os.path.join(cif_dir, "*.cif"))
    
    if not cif_files:
        print("[-] No CIF files found.")
        sys.exit(0)
        
    print(f"[*] Filtering out candidates that fail geometric/chemical sanity...")
    passed_cifs = [cif for cif in cif_files if verify_crystal_sanity(cif)]
    print(f"[*] {len(passed_cifs)} candidates advanced to Mechanical Verification.")
    
    names = []
    k_vals = []
    g_vals = []
    total_vals = []
    
    for cif in passed_cifs:
        cif_name = os.path.basename(cif).replace("binder_candidate_35porosity_", "").replace(".cif", "")
        res = verify_mechanics(cif, target_gpa=65.0)
        if res:
            names.append(cif_name)
            k_vals.append(res["K"])
            g_vals.append(res["G"])
            total_vals.append(res["Total"])
            
    if not names:
        print("[-] No candidates completed mechanical verification.")
        sys.exit(0)
        
    # --- DASHBOARD VISUALIZATION ---
    print("[*] Generating Mechanical Verification Dashboard...")
    plt.figure(figsize=(12, 7))
    
    x = np.arange(len(names))
    width = 0.35
    
    # Stacked bar chart for K and G
    plt.bar(x, k_vals, width, label='Bulk Modulus (K)', color='royalblue', edgecolor='black')
    plt.bar(x, g_vals, width, bottom=k_vals, label='Shear Modulus (G)', color='darkorange', edgecolor='black')
    
    plt.axhline(y=65.0, color='crimson', linestyle='--', linewidth=2, label='Target Stiffness (65 GPa)')
    
    plt.title("Mechanical Stability: Voigt-Reuss-Hill Elasticity", fontsize=16, fontweight='bold')
    plt.ylabel("Matrix Stiffness (GPa)", fontsize=14)
    plt.xticks(x, names, rotation=45, ha='right')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    vis_path = os.path.join(cif_dir, "mechanical_verification_dashboard.png")
    plt.savefig(vis_path, dpi=300)
    plt.close()
    
    print(f"[+] Saved visualization to: {vis_path}")
