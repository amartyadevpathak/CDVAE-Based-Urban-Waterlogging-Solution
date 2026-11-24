"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Visualization
File: asset5_water_seepage.py
Description: Simulates realistic 2D fluid dynamics seeping through the 35% porous matrix.
===============================================================================
"""

from manim import *
import numpy as np
import scipy.ndimage as ndi
from asset1_porous_core import make_porous
import random

class PermeabilitySimulation(Scene):
    def construct(self):
        self.camera.background_color = "#0a0c10"
        
        # 1. Generate EXACT 35% continuous porous matrix
        # Scaled parameters correctly for 360x600 resolution (4x the 90x150 original)
        # This completely prevents the "Mega Blob" generation and preserves fine pore details!
        H_base, W_base = 360, 600
        solid_base = make_porous(H_base, W_base, 0.35, seed=5, r_lo=26.0, r_hi=38.0, bridge_w=10.4, bridge_gap=12.8)
        
        # 2. Upscale to 720x1200 using SDF for cinematic anti-aliased rendering
        dist_void_b = ndi.distance_transform_edt(solid_base)
        dist_solid_b = ndi.distance_transform_edt(~solid_base)
        SDF_base = dist_solid_b - dist_void_b
        
        H, W = H_base * 2, W_base * 2
        SDF = ndi.zoom(SDF_base, 2.0, order=1) * 2.0 
        
        dy, dx = np.gradient(SDF)
        mag = np.sqrt(dx**2 + dy**2)
        mag[mag == 0] = 1.0
        nx = dx / mag
        ny = -dy / mag # Invert Y because array Y is down, Manim Y is up
        
        # 3. Create Road Visual with Sub-pixel Anti-Aliased Edges
        img_data = np.zeros((H, W, 4), dtype=np.float32)
        
        img_data[:, :, 0] = 138
        img_data[:, :, 1] = 147
        img_data[:, :, 2] = 160
        
        edges = (SDF < 0) & (SDF > -8)
        img_data[edges, 0] = 110
        img_data[edges, 1] = 120
        img_data[edges, 2] = 130
        
        # Sub-pixel smooth alpha
        alpha = np.clip((1.0 - SDF) * 255, 0, 255)
        img_data[:, :, 3] = alpha
        
        road_img = ImageMobject(img_data.astype(np.uint8))
        road_img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        road_img.set_height(7.0) 
        self.add(road_img)
        
        W_m = road_img.width
        H_m = road_img.height
        
        # UI
        title = Text("MACRO-VIEW: CONTINUOUS 35% POROUS MATRIX", font_size=28, color=WHITE, weight=BOLD).to_corner(UP + LEFT)
        rate = Text("PRECIPITATION: 80 mm/hr", font_size=20, color="#00d2ff").next_to(title, DOWN, buff=0.2, aligned_edge=LEFT)
        ui_bg = Rectangle(width=16, height=2, fill_color="#0a0c10", fill_opacity=0.8, stroke_width=0).to_corner(UP)
        self.add(ui_bg, title, rate)

        # 4. Realistic Fluid Particle System
        N_DROPS = 1200
        drops = VGroup()
        drop_pos = np.zeros((N_DROPS, 2))
        
        colors = ["#00d2ff", "#33e0ff", "#00a2ff"]
        for i in range(N_DROPS):
            d = Dot(radius=random.uniform(0.015, 0.035), color=random.choice(colors), fill_opacity=0.9)
            drop_pos[i, 0] = random.uniform(-W_m/2, W_m/2)
            drop_pos[i, 1] = random.uniform(H_m/2, H_m/2 + 7)
            d.move_to([drop_pos[i,0], drop_pos[i,1], 0])
            drops.add(d)
            
        self.add(drops)
        
        # 5. SDF Projected Physics Engine
        def update_water(mob, dt):
            gravity = 5.0
            
            vx = np.zeros(N_DROPS)
            vy = np.full(N_DROPS, -gravity)
            
            raw_px = ((drop_pos[:, 0] + W_m/2) / W_m * W)
            raw_py = ((-drop_pos[:, 1] + H_m/2) / H_m * H)
            
            valid = (raw_py >= 0) & (raw_py < H) & (raw_px >= 0) & (raw_px < W)
            px = np.clip(raw_px.astype(int), 0, W-1)
            py = np.clip(raw_py.astype(int), 0, H-1)
            
            sdf_vals = SDF[py, px].copy()
            sdf_vals[~valid] = 100.0 # Bypasses abyss physics
            
            norm_x = nx[py, px]
            norm_y = ny[py, px]
            
            touching = sdf_vals < 2.5
            dot_gn = -gravity * norm_y
            redirect = touching & (dot_gn < 0)
            
            vx[redirect] -= dot_gn[redirect] * norm_x[redirect]
            vy[redirect] -= dot_gn[redirect] * norm_y[redirect]
            
            inside = sdf_vals < 0
            push_force = -sdf_vals[inside] * 12.0 
            vx[inside] += norm_x[inside] * push_force
            vy[inside] += norm_y[inside] * push_force
            
            # Massive jitter on upward facing ledges prevents any pooling/hanging
            upward = touching & (norm_y > 0.1)
            vx[upward] += np.random.uniform(-1, 1, np.sum(upward)) * 3.5
            
            drop_pos[:, 0] += vx * dt
            drop_pos[:, 1] += vy * dt
            
            fallen = drop_pos[:, 1] < -H_m/2
            drop_pos[fallen, 0] = np.random.uniform(-W_m/2, W_m/2, np.sum(fallen))
            drop_pos[fallen, 1] = np.random.uniform(H_m/2, H_m/2 + 2, np.sum(fallen))
            
            for i, drop in enumerate(mob):
                drop.move_to([drop_pos[i,0], drop_pos[i,1], 0])

        drops.add_updater(update_water)
        self.wait(10)
