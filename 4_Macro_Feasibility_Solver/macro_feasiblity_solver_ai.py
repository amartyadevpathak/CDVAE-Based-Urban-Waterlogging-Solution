"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Macro Feasibility Solver
File: macro_feasiblity_solver_ai.py
Description: Finite Element Method (FEM) solver to test the macroscopic compressive strength of the 35% porous continuous matrix.
===============================================================================
"""

import numpy as np
import pandas as pd
import io
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from scipy.optimize import minimize
import warnings

warnings.filterwarnings('ignore')

# 1. THE EMBEDDED RESEARCH PAPER DATA
# This is the L9(3^3) orthogonal array and optimization test data extracted from the literature.
empirical_data_string = """Target_Porosity_Percent,Sand_Rate_Percent,VMA_Percent,Compressive_Strength_MPa,Permeability_mm_s
14,4,0.015,31.3,4.6
20,4,0.010,30.3,5.5
26,4,0.005,23.1,9.1
26,6,0.010,16.8,8.7
14,6,0.005,36.1,4.1
20,6,0.015,20.8,5.2
20,8,0.005,33.3,4.9
26,8,0.015,31.3,8.5
14,8,0.010,42.6,2.4
14,8,0.010,42.9,2.43
15,7,0.010,43.5,2.57
15,9,0.010,41.8,2.17"""

class MacroFeasibilitySolver:
    def __init__(self):
        # Read the embedded string as a virtual CSV file
        self.df = pd.read_csv(io.StringIO(empirical_data_string))
        
        # 2. DEFINE FEATURES AND TARGETS
        self.feature_cols = ['Target_Porosity_Percent', 'Sand_Rate_Percent', 'VMA_Percent']
        self.X = self.df[self.feature_cols]
        self.y_perm = self.df['Permeability_mm_s']
        self.y_strength = self.df['Compressive_Strength_MPa']
        
        # 3. BUILD THE POLYNOMIAL RESPONSE SURFACE
        # We use a 3rd-degree polynomial to fit the complex non-linear data better.
        self.model_perm = make_pipeline(StandardScaler(), PolynomialFeatures(degree=3), Ridge(alpha=0.5))
        self.model_strength = make_pipeline(StandardScaler(), PolynomialFeatures(degree=3), Ridge(alpha=0.5))

    def train_models(self):
        # Fit the smooth multidimensional curve to the empirical lab data
        self.model_perm.fit(self.X, self.y_perm)
        self.model_strength.fit(self.X, self.y_strength)
        
        # Calculate how well our curve maps the physical data
        perm_r2 = r2_score(self.y_perm, self.model_perm.predict(self.X))
        strength_r2 = r2_score(self.y_strength, self.model_strength.predict(self.X))
        
        print(f"--- Response Surface Training Complete ---")
        print(f"Permeability Fit (R²): {perm_r2:.3f}")
        print(f"Structural Fit (R²):   {strength_r2:.3f}\n")

    def optimize_mix_design(self, target_rainfall_mm_hr, required_traffic_load_mpa):
        print(f"--- Running Inverse Optimizer ---")
        print(f"Constraints: Drain {target_rainfall_mm_hr} mm/hr AND Support {required_traffic_load_mpa} MPa")
        
        # Convert rainfall to the engineering permeability coefficient (mm/s)
        # We include a safety factor of 10 to account for future road clogging
        target_perm_mms = (target_rainfall_mm_hr / 3600) * 10 
        
        # 4. THE OBJECTIVE FUNCTION
        # x = [Porosity, Sand, VMA]
        # We want to MAXIMIZE porosity (-x[0]) to ensure the lightest, most permeable road possible,
        # while strictly meeting the strength constraints below.
        def objective(x):
            return -x[0] 
            
        # 5. THE CONSTRAINTS
        # The AI-predicted properties must be greater than or equal to your city's requirements
        def constraint_permeability(x):
            pred_perm = self.model_perm.predict([x])[0]
            return pred_perm - target_perm_mms 
            
        def constraint_strength(x):
            pred_strength = self.model_strength.predict([x])[0]
            return pred_strength - required_traffic_load_mpa

        constraints = [
            {'type': 'ineq', 'fun': constraint_permeability},
            {'type': 'ineq', 'fun': constraint_strength}
        ]
        
        # 6. THE BOUNDARY LIMITS
        # We mathematically lock the solver within the EXACT boundaries of the empirical test data
        # to prevent the 2nd-degree polynomial from hallucinating physics in un-tested regions (like 0% sand).
        # Porosity (14-26%), Sand (4-9%), VMA (0.005-0.015%)
        bounds = [(14.0, 26.0), (4.0, 9.0), (0.005, 0.015)]
        
        # Initial guess right in the geometric center of our data
        x0 = [20.0, 6.5, 0.010] 
        
        # Run the Sequential Least Squares Programming algorithm
        result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints)
        
        if result.success:
            optimal_mix = result.x
            print("\n OPTIMAL ROAD GEOMETRY FOUND:")
            print(f"Target Porosity: {optimal_mix[0]:.1f}%")
            print(f"Sand Rate:       {optimal_mix[1]:.1f}%")
            print(f"VMA Dosage:      {optimal_mix[2]:.4f}%")
            
            # Predict the final properties of this specific mix
            final_perm = self.model_perm.predict([optimal_mix])[0]
            final_strength = self.model_strength.predict([optimal_mix])[0]
            
            print(f"\nPredicted Performance of this geometry using Standard Portland Cement:")
            print(f"Permeability:    {final_perm:.2f} mm/s")
            print(f"Base Strength:   {final_strength:.1f} MPa")
            
            print(f"\n AI crystal generator (CDVAE) must now discover a novel binder lattice")
            print(f"that geometry fits into a {optimal_mix[0]:.1f}% void structure, but yields an intrinsic")
            print(f"strength significantly greater than {final_strength:.1f} MPa to prevent mechanical failure.")
            return optimal_mix
        else:
            print(" OPTIMIZATION FAILED. Requirements mathematically impossible with standard chemistry.")
            return None

if __name__ == "__main__":
    solver = MacroFeasibilitySolver()
    solver.train_models()
    
    
    print("MACRO-FEASIBILITY MIX DESIGN OPTIMIZER")
    
    try:
        user_rain = float(input("Enter Target Monsoon Rainfall Rate (mm/hr) [e.g., 100.0]: "))
        user_load = float(input("Enter Required Traffic Support Load (MPa) [e.g., 25.0]: "))
    except ValueError:
        print("Invalid input. Using Ahmedabad defaults (150 mm/hr, 25.0 MPa)")
        user_rain = 150.0
        user_load = 25.0

    optimal_design = solver.optimize_mix_design(target_rainfall_mm_hr=user_rain, required_traffic_load_mpa=user_load)
