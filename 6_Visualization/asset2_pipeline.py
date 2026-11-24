"""
===============================================================================
IRIS SCIENCE FAIR SUBMISSION
Project: AI-Driven Design of FeMo5 Pervious Concrete
Phase: Visualization
File: asset2_pipeline.py
Description: Manim animation of the AI data pipeline.
===============================================================================
"""

from manim import *
import numpy as np

BG_HEX, INK = "#04070D", "#0B1424"
TEAL, BLUE, CYAN, RED, MUTED = "#19E6D1", "#2D9CFF", "#00E5FF", "#FF2D3D", "#8FA3BF"

NODES = [
    dict(num="01", title="Problem",                         sub="35% porosity / 40 MPa",        accent=RED),
    dict(num="02", title="CDVAE\nLatent Space",             sub="256-D latent vector",           accent=BLUE),
    dict(num="03", title="Earth-Abundant\nRestriction",     sub="economic weight \u03bb",        accent=TEAL),
    dict(num="04", title="Pareto\nOptimization",            sub="\u03bb sweep 0.2\u20130.8\n65 GPa target", accent=CYAN),
    dict(num="05", title="FeMo<sub>5</sub>\nDiscovery",     sub="best candidate",                accent=TEAL),
]

CARD_W, CARD_H, SPACING = 2.4, 1.9, 2.9

def glow_outline(mob_fn, color, widths=(20, 10, 5), opacities=(0.08, 0.15, 0.3)):
    g = VGroup()
    for w, o in zip(widths, opacities):
        g.add(mob_fn().set_fill(opacity=0).set_stroke(color=color, width=w, opacity=o))
    return g

def make_card(spec):
    box = RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.15, fill_color=INK, fill_opacity=0.95,
                           stroke_color=spec["accent"], stroke_width=2.8)
    glow = glow_outline(lambda: RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.15), spec["accent"])
    num = Text(spec["num"], font_size=16, color=spec["accent"], weight=BOLD).move_to(box.get_corner(UL) + DR * 0.25)
    title = MarkupText(spec["title"], font_size=22, color=WHITE, weight=BOLD, line_spacing=0.9)
    sub = Text(spec["sub"], font_size=14, color=MUTED, line_spacing=0.9)
    body = VGroup(title, sub).arrange(DOWN, buff=0.18).move_to(box.get_center() + DOWN * 0.1)
    return VGroup(glow, box, num, body)

def make_link(a_card, b_card, color):
    start, end = a_card[1].get_right(), b_card[1].get_left()
    line_glow = VGroup(*[Line(start, end, stroke_color=color, stroke_width=w, stroke_opacity=o)
                         for w, o in ((15, 0.1), (8, 0.2), (3, 0.9))])
    tip = Triangle(fill_opacity=1, stroke_width=0, color=color).scale(0.12).rotate(-PI / 2).move_to(end + LEFT * 0.05)
    return VGroup(line_glow, tip), Line(start, end)

class Asset2Pipeline(MovingCameraScene):
    def construct(self):
        self.camera.background_color = BG_HEX

        # Futuristic Grid
        grid = NumberPlane(x_range=[-15, 15, 1], y_range=[-10, 10, 1], faded_line_ratio=0,
                           background_line_style=dict(stroke_color=BLUE, stroke_width=1.5, stroke_opacity=0.08),
                           axis_config=dict(stroke_opacity=0)).set_z_index(-10)
        self.add(grid)

        # Title
        title = Text("COMPUTATIONAL PIPELINE: AI ROAD DISCOVERY", font_size=32, color=WHITE, weight=BOLD).move_to(UP * 3.2)
        rule = Line(LEFT * 4, RIGHT * 4, stroke_color=TEAL, stroke_width=2).next_to(title, DOWN, buff=0.2)
        rule_glow = Line(LEFT * 4, RIGHT * 4, stroke_color=TEAL, stroke_width=10, stroke_opacity=0.2).move_to(rule)
        self.play(FadeIn(title, shift=DOWN * 0.3), Create(rule), FadeIn(rule_glow), run_time=1.5)

        xs = [(i - 2) * SPACING for i in range(len(NODES))]
        cards = [make_card(n).move_to(RIGHT * x + DOWN * 0.3) for n, x in zip(NODES, xs)]

        # Camera setup
        self.camera.frame.set_width(12)
        self.camera.frame.move_to(cards[0].get_center())

        self.play(FadeIn(cards[0], shift=UP * 0.5, scale=0.9), run_time=1.0)
        
        for i in range(1, len(cards)):
            # Smoothly pan camera to next node
            self.play(self.camera.frame.animate.move_to(cards[i].get_center() + UP*0.5).set_width(14), run_time=1.0, rate_func=smooth)
            
            link, path = make_link(cards[i - 1], cards[i], NODES[i]["accent"])
            
            # Data pulses
            pulses = VGroup(*[Dot(radius=0.08, color=WHITE) for _ in range(3)])
            for p in pulses: p.move_to(path.get_start())
            
            self.play(Create(link[0]), run_time=0.6)
            self.add(link[1])
            
            # Staggered pulses for data stream effect
            self.play(
                MoveAlongPath(pulses[0], path),
                MoveAlongPath(pulses[1], path, rate_func=squish_rate_func(smooth, 0.2, 1.0)),
                MoveAlongPath(pulses[2], path, rate_func=squish_rate_func(smooth, 0.4, 1.0)),
                run_time=0.8
            )
            self.remove(*pulses)
            self.play(FadeIn(cards[i], shift=LEFT * 0.5, scale=0.9), run_time=0.8)

        # Final zoom out to show whole pipeline
        self.play(self.camera.frame.animate.move_to(DOWN*0.3).set_width(18), run_time=2.0, rate_func=smooth)

        final = cards[-1]
        self.play(final.animate.scale(1.1), rate_func=there_and_back, run_time=1.0)
        halo = glow_outline(lambda: RoundedRectangle(width=CARD_W + 0.3, height=CARD_H + 0.3, corner_radius=0.2),
                            TEAL, widths=(30, 18, 9), opacities=(0.1, 0.2, 0.4)).move_to(final)
        self.play(FadeIn(halo), run_time=0.8)
        self.play(*[g.animate.scale(1.05) for g in halo], rate_func=there_and_back, run_time=1.5)
        self.wait(2.0)
