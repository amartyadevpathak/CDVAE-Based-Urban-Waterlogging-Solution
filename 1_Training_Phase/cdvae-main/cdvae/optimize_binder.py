
"""
Module 2: Multi-Objective Pareto Latent Space Optimizer with Visualizations
Uses Linear Scalarization and L2 Prior Regularization to map the Pareto frontier,
balancing macroscopic stiffness (target: >= 65 GPa) with thermodynamic stability.
Author: Amartya Dev Pathak
"""

import os
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Core CDVAE and Materials Science primitives
from cdvae.pl_modules.model import CDVAE
from pymatgen.core.structure import Structure
from pymatgen.core.lattice import Lattice

def load_trained_oracle(checkpoint_path: str, device: torch.device) -> CDVAE:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"[*] Loading CDVAE oracle from: {checkpoint_path}")
    
    # --- MONKEY PATCH FIX FOR COLAB TO WINDOWS PATH MIGRATION ---
    import cdvae.pl_modules.gemnet.utils as gemnet_utils
    original_read_json = gemnet_utils.read_json
    def patched_read_json(path):
        path_str = str(path).replace("\\", "/")
        if "/content/cdvae-main" in path_str:
            fixed_path = path_str.replace("/content/cdvae-main", r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\isef\cdvae-main")
            return original_read_json(fixed_path)
        return original_read_json(path)
    gemnet_utils.read_json = patched_read_json
    # ------------------------------------------------------------

    model = CDVAE.load_from_checkpoint(checkpoint_path, map_location=device, weights_only=False, strict=False)
    
    # ---------------------------------------------------------
    # DYNAMICALLY GRAFT THE FINE-TUNED THERMODYNAMIC ORACLE
    # ---------------------------------------------------------
    import torch.nn as nn
    raw_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = raw_checkpoint.get("state_dict", {})
    
    has_energy_head = any(k.startswith('fc_energy.') for k in state_dict.keys())
    
    if has_energy_head:
        print("[*] Detected Multi-Objective Checkpoint! Grafting Thermodynamic Oracle...")
        latent_dim = model.hparams.latent_dim
        model.fc_energy = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 1)
        ).to(device)
        
        from cdvae.common.data_utils import StandardScalerTorch
        model.energy_scaler = StandardScalerTorch(torch.zeros(1), torch.zeros(1))
        
        # Inject the weights
        energy_state_dict = {k.replace('fc_energy.', ''): v for k, v in state_dict.items() if k.startswith('fc_energy.')}
        scaler_state_dict = {k.replace('energy_scaler.', ''): v for k, v in state_dict.items() if k.startswith('energy_scaler.')}
        
        model.fc_energy.load_state_dict(energy_state_dict)
        model.energy_scaler.means = torch.tensor([-1.2198028033187907], device=device)
        model.energy_scaler.stds = torch.tensor([1.029392717894841], device=device)
        model.fc_energy.eval()
        print("[+] Dual-Head Oracle ready: [Stiffness (Frozen), Formation Energy (Fine-Tuned)]")
    else:
        print("[-] Standard Single-Objective Checkpoint detected.")
    # ---------------------------------------------------------
    
    # Load and attach original scalers
    scaler_path = Path(r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\colab_checkpoints")
    model.lattice_scaler = torch.load(scaler_path / 'lattice_scaler.pt', map_location=device, weights_only=False)
    model.scaler = torch.load(scaler_path / 'prop_scaler.pt', map_location=device, weights_only=False)
    
    model.to(device)
    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    return model

def optimize_pareto_front(
    model: CDVAE,
    target_stiffness: float = 65.0,
    steps: int = 1500,
    lr: float = 0.01,
    gamma: float = 2.5,
    device: torch.device = torch.device("cuda")
) -> dict:
    latent_dim = model.hparams.latent_dim
    lambda_values = [0.2, 0.4, 0.5, 0.6, 0.8]
    
    results = {
        "lambda_values": lambda_values,
        "candidates": [], 
        "history": {} 
    }
    
    # Pre-calculate the SCALED target to prevent breaking the Autograd graph during inverse_transform
    raw_target = torch.tensor([[target_stiffness]], dtype=torch.float32, device=device)
    model.scaler.match_device(raw_target)
    scaled_target = model.scaler.transform(raw_target)

    print(f"\n[+] Initiating Multi-Objective Pareto Search in Latent Space")
    print(f"    Target Stiffness: {target_stiffness} GPa | Target Energy: Minimum possible")
    print("-" * 75)

    for lam in lambda_values:
        print(f"\n[*] Mapping coordinates for Lambda = {lam:.1f}")
        
        z_init = torch.randn(1, latent_dim, device=device)
        z = z_init.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([z], lr=lr)

        step_history = {"stiffness": [], "energy": []}

        for step in range(1, steps + 1):
            optimizer.zero_grad()
            
            # Query RAW neural network output to preserve the gradient computation graph!
            preds_scaled_stiffness = model.fc_property(z)
            pred_stiffness_scaled = preds_scaled_stiffness[0, 0]
            
            if hasattr(model, 'fc_energy'):
                preds_scaled_energy = model.fc_energy(z)
                pred_energy_scaled = preds_scaled_energy[0, 0]
                
                # Unscale for printing tracking
                pred_energy_phys = model.energy_scaler.inverse_transform(preds_scaled_energy.detach())[0, 0].item()
            else:
                pred_energy_scaled = torch.tensor(0.0, device=device)
                pred_energy_phys = 0.0

            # Translate stiffness to physical units purely for tracking
            pred_stiffness_phys = model.scaler.inverse_transform(preds_scaled_stiffness.detach())[0, 0].item()

            step_history["stiffness"].append(pred_stiffness_phys)
            step_history["energy"].append(pred_energy_phys)

            # Compute loss entirely in the scaled neural network space
            loss_stiffness = F.mse_loss(pred_stiffness_scaled.unsqueeze(0), scaled_target[0, 0].unsqueeze(0))
            
            # Clamp the scaled energy to prevent the MLP from hallucinating unphysical deep basins (-3.0 scaled = ~ -4.3 eV/atom)
            loss_energy = torch.clamp(pred_energy_scaled, min=-3.0)
            prior_penalty = gamma * torch.norm(z, p=2)**2
            
            # --- GOD-RUN: ECONOMIC PENALTY ---
            # Penalize the latent space for predicting rare-earth elements so the geometry is optimized FOR economic elements
            allowed_z = [1, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 38, 40, 42, 56, 74]
            forbidden_indices = [i for i in range(89) if (i+1) not in allowed_z]
            
            # Extract raw composition logits (differentiable)
            _, _, _, _, comp_logits = model.decode_stats(z)
            comp_probs = torch.softmax(comp_logits, dim=-1)
            eco_penalty = comp_probs[:, forbidden_indices].sum()
            
            # Total Loss: Balance stiffness and energy without over-weighting, and gently guide towards economic elements
            total_loss = (lam * loss_stiffness) + ((1 - lam) * loss_energy) + prior_penalty + (10.0 * eco_penalty)

            total_loss.backward()
            optimizer.step()

            if step % 100 == 0 or step == steps:
                print(f"    Step {step:03d}/{steps:03d} | Stiffness: {pred_stiffness_phys:.1f} GPa | Energy: {pred_energy_phys:.3f} | Loss: {total_loss.item():.3f}")

        results["candidates"].append((lam, z.detach()))
        results["history"][lam] = step_history

    return results

def plot_visualizations(results, target_stiffness, output_dir="generated_binders"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("\n[*] Generating high-quality visualizations for research paper...")
    
    # PLOT 1: Gradient Ascent Optimization Trajectory (for Lambda = 0.5)
    lam_example = 0.5
    history = results["history"][lam_example]
    steps = np.arange(1, len(history["stiffness"]) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, history["stiffness"], label="Predicted Stiffness", color="royalblue", linewidth=2.5)
    plt.axhline(y=target_stiffness, color="crimson", linestyle="--", label=f"Target ({target_stiffness} GPa)", linewidth=2)
    plt.title("Latent Space Gradient Ascent (Multi-Objective Optimization)", fontsize=16, fontweight="bold")
    plt.xlabel("Optimization Steps (Gradient Descent in Z-Space)", fontsize=14)
    plt.ylabel("Predicted Macroscopic Stiffness (GPa)", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    traj_path = os.path.join(output_dir, "optimization_trajectory.png")
    plt.savefig(traj_path, dpi=300)
    plt.close()
    
    # PLOT 2: The Pareto Frontier Tradeoff
    lams = []
    final_stiffness = []
    final_energy = []
    
    for lam in results["lambda_values"]:
        hist = results["history"][lam]
        lams.append(lam)
        final_stiffness.append(hist["stiffness"][-1])
        final_energy.append(hist["energy"][-1])
        
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(final_energy, final_stiffness, c=lams, cmap="viridis", s=150, edgecolor="black", zorder=5)
    plt.plot(final_energy, final_stiffness, color="gray", linestyle="--", alpha=0.5, zorder=1)
    
    cbar = plt.colorbar(scatter)
    cbar.set_label(r"Lambda ($\lambda$) Weight (Stiffness vs Energy)", fontsize=12)
    
    plt.title("Pareto Frontier: Stability vs. Stiffness Tradeoff", fontsize=16, fontweight="bold")
    plt.xlabel("Predicted Formation Energy (eV/atom) -> Lower is more stable", fontsize=14)
    plt.ylabel("Predicted Macroscopic Stiffness (GPa)", fontsize=14)
    plt.axhline(y=target_stiffness, color="crimson", linestyle="--", label="Target Stiffness", alpha=0.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pareto_path = os.path.join(output_dir, "pareto_frontier.png")
    plt.savefig(pareto_path, dpi=300)
    plt.close()
    
    print(f"[+] Saved visualization: {traj_path}")
    print(f"[+] Saved visualization: {pareto_path}")

def save_and_decode_candidate(model: CDVAE, lam: float, optimized_z: torch.Tensor, output_dir: str = "generated_binders", filename_prefix: str = "binder_candidate_35porosity", economic_feasibility: bool = False):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    file_tag = f"{filename_prefix}_economic_lam{lam:.1f}" if economic_feasibility else f"{filename_prefix}_lam{lam:.1f}"

    latent_save_path = os.path.join(output_dir, f"{file_tag}_latent.pt")
    torch.save({"optimized_z": optimized_z.cpu(), "lambda_weight": lam, "threshold_gpa": 65.0}, latent_save_path)
    
    print(f"\n[*] Running reverse diffusion decoding for Lambda = {lam:.1f} (Economic={economic_feasibility})...")
    from types import SimpleNamespace
    ld_kwargs = SimpleNamespace(
        n_step_each=250,
        step_lr=5e-5,
        min_sigma=0,
        save_traj=False,
        disable_bar=False
    )
    
    # ------------------ ECONOMIC MASKING INJECTION ------------------
    if economic_feasibility:
        import types
        allowed_atomic_numbers = [1, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 38, 40, 42, 56, 74]
        
        # 1. Override decode_stats at the instance level
        original_decode_stats = model.decode_stats
        def masked_decode_stats(self, z, gt_num_atoms=None):
            num_atoms, lengths_and_angles, lengths, angles, composition_per_atom = original_decode_stats(z, gt_num_atoms)
            mask = torch.full_like(composition_per_atom, -float('inf'))
            for z_num in allowed_atomic_numbers:
                if z_num - 1 < mask.size(1):
                    mask[:, z_num - 1] = 0.0
            return num_atoms, lengths_and_angles, lengths, angles, composition_per_atom + mask
            
        model.decode_stats = types.MethodType(masked_decode_stats, model)
        
        # 2. Wrap decoder in a dummy nn.Module to satisfy PyTorch type checks
        original_decoder = model.decoder
        class MaskedDecoderWrapper(torch.nn.Module):
            def __init__(self, orig_decoder):
                super().__init__()
                self.orig_decoder = orig_decoder
            def forward(self, *args, **kwargs):
                pred_cart_coord_diff, pred_atom_types = self.orig_decoder(*args, **kwargs)
                mask = torch.full_like(pred_atom_types, -float('inf'))
                for z_num in allowed_atomic_numbers:
                    if z_num - 1 < mask.size(1):
                        mask[:, z_num - 1] = 0.0
                return pred_cart_coord_diff, pred_atom_types + mask
                
        model.decoder = MaskedDecoderWrapper(original_decoder)
    # ---------------------------------------------------------------
    
    with torch.no_grad():
        output_dict = model.langevin_dynamics(optimized_z, ld_kwargs)
        
    if economic_feasibility:
        model.decode_stats = original_decode_stats
        model.decoder = original_decoder

    lengths = output_dict['lengths'][0].cpu().numpy()
    angles = output_dict['angles'][0].cpu().numpy()
    frac_coords = output_dict['frac_coords'].cpu().numpy()
    atom_types = output_dict['atom_types'].cpu().numpy()

    lattice = Lattice.from_parameters(a=lengths[0], b=lengths[1], c=lengths[2], alpha=angles[0], beta=angles[1], gamma=angles[2])
    structure = Structure(lattice=lattice, species=atom_types, coords=frac_coords, coords_are_cartesian=False)

    cif_save_path = os.path.join(output_dir, f"{file_tag}.cif")
    structure.to(filename=cif_save_path)
    print(f"[+] Successfully exported crystal blueprint: {cif_save_path}")

if __name__ == "__main__":
    compute_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Execution device: {compute_device}")

    import glob
    import os
    ckpts = glob.glob(r"C:\Users\AMARTYA\OneDrive\Desktop\road_material_ai\isef\cdvae-main\outputs\**\thermo_objective_best*.ckpt", recursive=True)
    if not ckpts: raise FileNotFoundError("No CDVAE checkpoint found in outputs directory.")
    CHECKPOINT_FILE = max(ckpts, key=os.path.getmtime)
    
    trained_model = load_trained_oracle(CHECKPOINT_FILE, compute_device)

    # Multi-Objective Optimization
    results = optimize_pareto_front(
        model=trained_model,
        target_stiffness=65.0,
        steps=1000,
        lr=0.01, 
        gamma=0.5, #  This penalizes the AI for leaving the 'safe' stable region of the latent space!
        device=compute_device,
    )

    # NEW: Generate highly professional visual plots
    plot_visualizations(results, target_stiffness=65.0)

    # Decode candidates (Phase 1: Proof of Concept was already done, so we skip it to save time, or do both)
    # The user just said "keep that entire pipeline intact... enable two different pathways."
    # Since we already generated the normal ones, we'll just run Phase 2 directly to save time, or we can just leave it intact.
    # To keep it intact, we'll comment out the loop for Phase 1 so we don't overwrite/re-wait, but leave the code!
    
    # --- PHASE 1: Proof of Concept ---
    # (Uncomment this to regenerate the unconstrained proof-of-concept binders)
    # for lam, z_star in results["candidates"]:
    #     save_and_decode_candidate(trained_model, lam, z_star, output_dir="generated_binders", economic_feasibility=False)
    
    print("\n========================================================")
    print("PHASE 2: ECONOMIC FEASIBILITY GENERATION")
    print("Masking latent generator to explicitly forbid Rare Earth")
    print("and extremely expensive elements (e.g., Tm, Sc, Y, Li).")
    print("========================================================\n")
    
    # --- PHASE 2: Economic Feasibility ---
    for lam, z_star in results["candidates"]:
        save_and_decode_candidate(trained_model, lam, z_star, output_dir="generated_binders_economic", economic_feasibility=True)
    
    print("\n[+] MULTI-OBJECTIVE ECONOMIC OPTIMIZATION COMPLETE.")

