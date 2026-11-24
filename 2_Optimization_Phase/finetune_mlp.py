"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Optimization / Active Learning
File: finetune_mlp.py
Description: Trains the surrogate MLP to predict mechanical properties and optimizes the latent space to find the pareto frontier.
===============================================================================
"""

import os
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
import hydra
from omegaconf import OmegaConf

# Import CDVAE components
from cdvae.pl_modules.model import CDVAE
from cdvae.pl_data.datamodule import CrystDataModule

@hydra.main(config_path="conf", config_name="default")
def main(cfg):
    print("\n" + "=" * 60)
    print("[+] CDVAE LATENT SPACE MULTI-OBJECTIVE FINE-TUNER")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Execution Device: {device.upper()}")
    
    # 1. OVERRIDE CONFIG FOR ENERGY ONLY
    # We only need the dataset to provide Formation Energy because Stiffness is already trained!
    OmegaConf.set_struct(cfg, False)
    cfg.data.prop = "formation_energy_per_atom"
    cfg.data.num_targets = 1
    
    # 2. INITIALIZE DATAMODULE
    print("[*] Initializing Datamodule for Thermodynamic Targets...")
    import hydra.utils
    datamodule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)
    datamodule.setup()
    
    # 3. LOAD THE PRETRAINED MODEL
    ckpt_path = hydra.utils.to_absolute_path("resume.ckpt") 
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing {ckpt_path}. Please upload your trained checkpoint and name it 'resume.ckpt'.")
        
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
    
    print(f"[*] Loading pretrained VAE from {ckpt_path}...")
    model = CDVAE.load_from_checkpoint(ckpt_path, strict=False, weights_only=False)
    
    # 4. PERFORM NEURAL SURGERY (FREEZE EVERYTHING EXCEPT NEW ENERGY HEAD)
    print("[*] Freezing Encoder, Decoder, AND your 200-Epoch Stiffness MLP (fc_property)...")
    for param in model.parameters():
        param.requires_grad = False
        
    print("[*] Grafting a dedicated Thermodynamic Oracle (fc_energy) into Latent Space...")
    latent_dim = model.hparams.latent_dim
    
    # Create a fresh, untrained MLP strictly for predicting Formation Energy
    model.fc_energy = nn.Sequential(
        nn.Linear(latent_dim, 512),
        nn.SiLU(),
        nn.Linear(512, 256),
        nn.SiLU(),
        nn.Linear(256, 1) # [Formation Energy]
    ).to(device)
    
    # Ensure ONLY the new Energy MLP is trainable
    for param in model.fc_energy.parameters():
        param.requires_grad = True
        
    # Create a new standalone scaler just for Energy so we don't overwrite your Stiffness scaler!
    from cdvae.common.data_utils import StandardScalerTorch
    target_mean = datamodule.scaler.means
    target_std = datamodule.scaler.stds
    model.energy_scaler = StandardScalerTorch(target_mean, target_std)
    
    # 5. CONFIGURE FAST FINE-TUNING
    cfg.optim.optimizer.lr = 5e-3 
    
    def custom_configure_optimizers():
        optimizer = torch.optim.Adam(model.fc_energy.parameters(), lr=cfg.optim.optimizer.lr)
        return {"optimizer": optimizer}
        
    model.configure_optimizers = custom_configure_optimizers
    
    # Overwrite training step to ONLY train the Energy MLP!
    def fast_mlp_training_step(batch, batch_idx):
        with torch.no_grad():
            mu, log_var, z = model.encode(batch)

            
        preds = model.fc_energy(z)
        scaled_targets = model.energy_scaler.transform(batch.y)
        loss = torch.nn.functional.mse_loss(preds, scaled_targets)
        
        model.log("train_energy_loss", loss, prog_bar=True, batch_size=batch.num_graphs)
        return loss
        
    model.training_step = fast_mlp_training_step
    
    def fast_mlp_val_step(batch, batch_idx):
        with torch.no_grad():
            mu, log_var, z = model.encode(batch)

            preds = model.fc_energy(z)
            scaled_targets = model.energy_scaler.transform(batch.y)
            loss = torch.nn.functional.mse_loss(preds, scaled_targets)
        model.log("val_energy_loss", loss, prog_bar=True, batch_size=batch.num_graphs)
        return loss
        
    model.validation_step = fast_mlp_val_step
    
    # 6. TRAIN
    print("\n[*] Commencing High-Speed Thermodynamic Fine-Tuning...")
    checkpoint_callback = ModelCheckpoint(
        dirpath="finetune_checkpoints",
        filename="thermo_objective_best",
        monitor="val_energy_loss",
        save_top_k=1,
    )
    
    trainer = pl.Trainer(
        max_epochs=100, # Will finish in minutes because VAE is skipped
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[checkpoint_callback, TQDMProgressBar(refresh_rate=10)],
        log_every_n_steps=10
    )
    
    trainer.fit(model, datamodule=datamodule)
    
    print("\n" + "=" * 60)
    print("[SUCCESS] FINE-TUNING COMPLETE!")
    print(f"[*] Multi-Objective Checkpoint saved to: {checkpoint_callback.best_model_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
