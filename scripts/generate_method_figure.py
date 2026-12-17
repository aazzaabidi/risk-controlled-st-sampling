"""Generate a publication-grade 100% vector PDF methodology figure for Overleaf.

Creates an inline SVG with procedural H&E histology illustrations and crisp vector
diagrams for the finalized 4-stage adaptive noisy-OR + RCPS/CRC framework, then
prints it to a tight-margin vector PDF using Microsoft Edge headless (or Chrome).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"
HTML_PATH = OUT_DIR / "fig1_method.html"
SVG_PATH = OUT_DIR / "fig1_method.svg"
PDF_PATH = OUT_DIR / "fig1_method.pdf"


def _make_he_tissue_svg(
    cx: float,
    cy: float,
    scale: float = 1.0,
    seed: int = 42,
    include_rare: bool = True,
    simple_uniform: bool = False,
) -> str:
    """Procedural vector H&E histology tissue slice (eosin pink + hematoxylin violet nuclei)."""
    rng = random.Random(seed)
    parts: list[str] = []

    # Organic outer tissue boundary (smooth closed polygon via cubic-like radial wobble)
    n_pts = 24
    pts = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        rx = 88.0 * scale * (1.0 + 0.10 * math.sin(3 * ang + seed) + 0.06 * math.cos(5 * ang - seed))
        ry = 76.0 * scale * (1.0 + 0.09 * math.cos(2 * ang + seed * 0.7) + 0.06 * math.sin(4 * ang))
        pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))

    # Build smooth closed path via midpoint quadratic Beziers
    d_outer = []
    for i in range(n_pts):
        p0 = pts[i]
        p1 = pts[(i + 1) % n_pts]
        mx = 0.5 * (p0[0] + p1[0])
        my = 0.5 * (p0[1] + p1[1])
        if i == 0:
            p_prev = pts[-1]
            d_outer.append(f"M {0.5*(p_prev[0]+p0[0]):.1f} {0.5*(p_prev[1]+p0[1]):.1f}")
        d_outer.append(f"Q {p0[0]:.1f} {p0[1]:.1f} {mx:.1f} {my:.1f}")
    d_outer.append("Z")
    outer_path = " ".join(d_outer)

    clip_id = f"clip_tissue_{seed}_{int(cx)}_{int(cy)}"
    parts.append(f'<defs><clipPath id="{clip_id}"><path d="{outer_path}"/></clipPath></defs>')

    # Base eosin-stained tissue stroma
    parts.append(
        f'<path d="{outer_path}" fill="#F3D1E0" stroke="#B5658A" stroke-width="{1.2*scale:.2f}"/>'
    )

    # Inside clipped tissue: tumor lobules + nuclei stippling
    parts.append(f'<g clip-path="url(#{clip_id})">')

    if simple_uniform:
        # Uniform pale tumor region
        for _ in range(10):
            lx = cx + rng.uniform(-65, 65) * scale
            ly = cy + rng.uniform(-55, 55) * scale
            lrx = rng.uniform(16, 30) * scale
            lry = rng.uniform(12, 24) * scale
            parts.append(
                f'<ellipse cx="{lx:.1f}" cy="{ly:.1f}" rx="{lrx:.1f}" ry="{lry:.1f}" '
                f'fill="#DF9EBE" opacity="0.55"/>'
            )
    else:
        # Heterogeneous tumor sub-regions (stroma, dense epithelial nests, necrotic/vascular)
        lobe_colors = ["#D98BB5", "#C471A8", "#B3629E", "#E6AAC7", "#A95A9D"]
        for _ in range(18):
            lx = cx + rng.uniform(-70, 70) * scale
            ly = cy + rng.uniform(-60, 60) * scale
            lrx = rng.uniform(14, 34) * scale
            lry = rng.uniform(11, 26) * scale
            rot = rng.uniform(0, 180)
            col = rng.choice(lobe_colors)
            parts.append(
                f'<ellipse cx="{lx:.1f}" cy="{ly:.1f}" rx="{lrx:.1f}" ry="{lry:.1f}" '
                f'transform="rotate({rot:.0f} {lx:.1f} {ly:.1f})" fill="{col}" opacity="0.52"/>'
            )

    # Hematoxylin cell nuclei stippling
    n_nuclei = int(115 * scale) if scale >= 0.6 else int(35 * scale)
    for _ in range(n_nuclei):
        nx = cx + rng.uniform(-82, 82) * scale
        ny = cy + rng.uniform(-70, 70) * scale
        nr = rng.uniform(0.9, 2.0) * max(scale, 0.55)
        col = "#6B2D75" if rng.random() < 0.65 else "#8E4B94"
        parts.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{nr:.2f}" fill="{col}" opacity="0.58"/>')

    # Rare molecular niche (e.g., TLS immune cluster highlighted in warm amber)
    if include_rare:
        rx_n = cx + 34 * scale
        ry_n = cy + 6 * scale
        parts.append(
            f'<ellipse cx="{rx_n:.1f}" cy="{ry_n:.1f}" rx="{24*scale:.1f}" ry="{20*scale:.1f}" '
            f'fill="#FDE68A" stroke="#D97706" stroke-width="{1.5*scale:.2f}" opacity="0.88"/>'
        )
        for _ in range(int(18 * scale)):
            ax = rx_n + rng.uniform(-16, 16) * scale
            ay = ry_n + rng.uniform(-13, 13) * scale
            parts.append(
                f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="{1.3*scale:.2f}" fill="#92400E" opacity="0.65"/>'
            )

    parts.append("</g>")
    return "\n".join(parts)


def build_svg() -> str:
    W, H = 1600, 680

    # --- Panel 1 H&E slide + candidate grid ---
    p1_cx, p1_cy = 200, 224
    tissue1 = _make_he_tissue_svg(p1_cx, p1_cy, scale=1.08, seed=11, include_rare=True)

    # Candidate core circles on grid inside Panel 1
    cand_rings = []
    grid_coords = [
        (138, 166), (186, 166), (234, 166),
        (114, 214), (162, 214), (210, 214), (258, 214),
        (138, 262), (186, 262), (234, 262),
    ]
    for gx, gy in grid_coords:
        cand_rings.append(
            f'<circle cx="{gx}" cy="{gy}" r="20" fill="#FFFFFF" fill-opacity="0.16" '
            f'stroke="#334155" stroke-width="1.5" stroke-dasharray="3,2"/>'
        )
    # Highlight one core for zoom-in (138, 262)
    cand_rings.append(
        '<circle cx="138" cy="262" r="20" fill="#0EA5E9" fill-opacity="0.18" '
        'stroke="#0284C7" stroke-width="2.3"/>'
    )

    # Magnified 3x3 H&E patch grid in Panel 1 bottom-left
    patch_tiles = []
    p_rng = random.Random(7)
    tile_cols = ["#E9B5CE", "#D78BB2", "#C778AA", "#E5A4C4", "#BD6A9E", "#DDA0BE", "#CE80B0", "#E8B1CC", "#C472A4"]
    for row in range(3):
        for col in range(3):
            tx = 53 + col * 24
            ty = 468 + row * 24
            c_fill = tile_cols[row * 3 + col]
            patch_tiles.append(
                f'<rect x="{tx}" y="{ty}" width="21" height="21" rx="2.5" fill="{c_fill}" '
                f'stroke="#7C3A6B" stroke-width="0.9"/>'
            )
            for _ in range(5):
                dx = tx + p_rng.uniform(3, 18)
                dy = ty + p_rng.uniform(3, 18)
                patch_tiles.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="1.4" fill="#581C66" opacity="0.65"/>')

    # --- Panel 3 H&E slide + 4 numbered selected teal cores ---
    p3_cx, p3_cy = 1000, 286
    tissue3 = _make_he_tissue_svg(p3_cx, p3_cy, scale=1.08, seed=11, include_rare=True)
    selected_cores_p3 = [
        (938, 228, "1"),
        (1018, 218, "2"),
        (1038, 294, "3"),  # Captures amber Rare Niche!
        (946, 326, "4"),
    ]
    sel_svg_p3 = []
    for sx, sy, num in selected_cores_p3:
        sel_svg_p3.append(
            f'<circle cx="{sx}" cy="{sy}" r="22" fill="#14B8A6" fill-opacity="0.22" '
            f'stroke="#0F766E" stroke-width="3.0"/>'
            f'<circle cx="{sx+17}" cy="{sy-17}" r="10.5" fill="#0F766E" stroke="#FFFFFF" stroke-width="1.8"/>'
            f'<text x="{sx+17}" y="{sy-13.2}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">{num}</text>'
        )

    # Panel 3 bottom mini slides: Simple Tumor (2 cores) vs Complex Tumor (4 cores)
    mini_simple = _make_he_tissue_svg(895, 560, scale=0.33, seed=21, include_rare=False, simple_uniform=True)
    mini_complex = _make_he_tissue_svg(1082, 560, scale=0.33, seed=11, include_rare=True, simple_uniform=False)

    # Panel 4 top 4 calibration patient slides
    cal_slides = []
    for idx, (cx_c, sd_c, has_r) in enumerate([
        (1272, 31, True), (1356, 37, False), (1440, 43, True), (1524, 51, True)
    ]):
        cal_slides.append(
            f'<rect x="{cx_c-34}" y="138" width="68" height="58" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>'
        )
        cal_slides.append(_make_he_tissue_svg(cx_c, 167, scale=0.28, seed=sd_c, include_rare=has_r))

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      text {{
        font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
      }}
      .panel-title {{ font-size: 18px; font-weight: 700; fill: #0F172A; }}
      .card-title {{ font-size: 13.5px; font-weight: 700; fill: #1E293B; }}
      .label {{ font-size: 12px; font-weight: 500; fill: #334155; }}
      .label-bold {{ font-size: 12px; font-weight: 700; fill: #1E293B; }}
      .small {{ font-size: 10.8px; font-weight: 500; fill: #475569; }}
      .white-bold {{ font-weight: 700; fill: #FFFFFF; }}
      .white-sub {{ fill: #E2E8F0; }}
    </style>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#475569"/>
    </marker>
    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0F766E"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#2563EB"/>
    </marker>
    <filter id="shadow" x="-4%" y="-4%" width="108%" height="108%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
  </defs>

  <!-- Pure White Background -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ================= PANEL 1: Candidate Cores & Softmax Ensemble ================= -->
  <g filter="url(#shadow)">
    <rect x="18" y="18" width="364" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 32 18 H 368 Q 382 18 382 32 V 36 H 18 V 32 Q 18 18 32 18 Z" fill="#3B5B8A"/>
  </g>
  <text x="200" y="66" text-anchor="middle" class="panel-title">1. Candidate Cores &amp; Ensemble</text>

  <!-- H&E Glass Slide -->
  <rect x="44" y="88" width="312" height="270" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.4"/>
  {tissue1}
  {"".join(cand_rings)}

  <!-- Rare Niche callout -->
  <text x="237" y="226" text-anchor="middle" font-size="10.5" font-weight="700" fill="#78350F">Rare</text>
  <text x="237" y="238" text-anchor="middle" font-size="10.5" font-weight="700" fill="#78350F">Niche</text>

  <!-- Non-overlap spacing d + delta_margin -->
  <line x1="186" y1="141" x2="186" y2="164" stroke="#1E293B" stroke-width="1.2"/>
  <line x1="234" y1="141" x2="234" y2="164" stroke="#1E293B" stroke-width="1.2"/>
  <line x1="189" y1="144" x2="231" y2="144" stroke="#1E293B" stroke-width="1.5" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <rect x="172" y="116" width="76" height="20" rx="4" fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD5E1" stroke-width="1"/>
  <text x="210" y="130" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">d + &#948;<tspan dy="2.5" font-size="8.5">margin</tspan></text>

  <!-- Purity & Coverage Filter Pill -->
  <rect x="176" y="330" width="170" height="22" rx="11" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1"/>
  <text x="261" y="345" text-anchor="middle" font-size="10.8" font-weight="600" fill="#1E40AF">H&amp;E Purity &amp; Coverage Filter</text>

  <!-- Zoom cone from core (138, 262) to magnified 3x3 patches -->
  <line x1="120" y1="274" x2="45" y2="458" stroke="#0284C7" stroke-width="1.4" stroke-dasharray="4,3"/>
  <line x1="156" y1="274" x2="130" y2="458" stroke="#0284C7" stroke-width="1.4" stroke-dasharray="4,3"/>

  <!-- Magnified patch grid card -->
  <rect x="44" y="458" width="88" height="88" rx="8" fill="#FFFFFF" stroke="#0284C7" stroke-width="1.8"/>
  {"".join(patch_tiles)}
  <text x="88" y="563" text-anchor="middle" class="small">Patches u &#8712; P<tspan dy="2" font-size="8.5">s</tspan></text>

  <!-- Arrow Patches -> Frozen Encoder -->
  <line x1="134" y1="502" x2="156" y2="502" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Frozen Encoder Box -->
  <rect x="160" y="466" width="84" height="72" rx="8" fill="#1E3A5F" stroke="#0F172A" stroke-width="1.2"/>
  <text x="202" y="492" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">Frozen</text>
  <text x="202" y="508" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">Encoder</text>
  <text x="202" y="525" text-anchor="middle" font-size="11" fill="#BFDBFE">x<tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> = &#966;(I</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2">)</tspan></text>

  <!-- Arrow Encoder -> Ensemble -->
  <line x1="244" y1="502" x2="266" y2="502" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Ensemble M Softmax Heads -->
  <rect x="270" y="456" width="88" height="24" rx="5" fill="#DBEAFE" stroke="#3B82F6" stroke-width="1.2"/>
  <text x="314" y="472" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1E3A8A">Head f<tspan dy="2" font-size="8">1</tspan></text>
  <rect x="270" y="486" width="88" height="24" rx="5" fill="#DBEAFE" stroke="#3B82F6" stroke-width="1.2"/>
  <text x="314" y="502" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1E3A8A">Head f<tspan dy="2" font-size="8">2</tspan></text>
  <text x="314" y="522" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">&#8942;</text>
  <rect x="270" y="528" width="88" height="24" rx="5" fill="#DBEAFE" stroke="#3B82F6" stroke-width="1.2"/>
  <text x="314" y="544" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1E3A8A">Head f<tspan dy="2" font-size="8">M</tspan></text>

  <!-- Categorical Softmax Output Pill -->
  <rect x="44" y="588" width="314" height="54" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="201" y="608" text-anchor="middle" class="label-bold">Categorical Softmax Archetype Probs  p<tspan dy="-4" font-size="8.5">(m)</tspan><tspan dy="6" font-size="8.5">u,a</tspan></text>
  <!-- Stacked Probability Bar -->
  <rect x="74" y="618" width="102" height="14" rx="3" fill="#3B82F6"/>
  <rect x="178" y="618" width="76" height="14" rx="3" fill="#14B8A6"/>
  <rect x="256" y="618" width="46" height="14" rx="3" fill="#F59E0B"/>
  <rect x="304" y="618" width="24" height="14" rx="3" fill="#94A3B8"/>
  <text x="201" y="629" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">&#8721;<tspan dy="2" font-size="7.5">a</tspan><tspan dy="-2"> p = 1</tspan></text>

  <!-- ================= ARROW PANEL 1 -> PANEL 2 ================= -->
  <path d="M 382 340 H 398 V 210 H 412" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>
  <path d="M 398 340 V 468 H 412" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>

  <!-- ================= PANEL 2: Spatial & Noisy-OR Capture ================= -->
  <g filter="url(#shadow)">
    <rect x="415" y="18" width="365" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 429 18 H 766 Q 780 18 780 32 V 36 H 415 V 32 Q 415 18 429 18 Z" fill="#0D9488"/>
  </g>
  <text x="597" y="66" text-anchor="middle" class="panel-title">2. Spatial &amp; Noisy-OR Capture</text>

  <!-- Sub-card 2A: Spatial Coverage -->
  <rect x="437" y="94" width="321" height="218" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
  <rect x="437" y="94" width="321" height="32" rx="10" fill="#F1F5F9"/>
  <text x="597" y="115" text-anchor="middle" class="card-title">Spatial Coverage Objective  F<tspan dy="2.5" font-size="9.5">spatial</tspan><tspan dy="-2.5">(S)</tspan></text>

  <!-- Mini Core covering weighted patches illustration -->
  <circle cx="510" cy="196" r="46" fill="#F0FDFA" stroke="#0D9488" stroke-width="2.2"/>
  <rect x="480" y="168" width="18" height="18" rx="2" fill="#99F6E4" stroke="#0F766E" stroke-width="1"/>
  <rect x="502" y="168" width="18" height="18" rx="2" fill="#2DD4BF" stroke="#0F766E" stroke-width="1"/>
  <rect x="524" y="168" width="18" height="18" rx="2" fill="#5EEAD4" stroke="#0F766E" stroke-width="1"/>
  <rect x="480" y="190" width="18" height="18" rx="2" fill="#14B8A6" stroke="#0F766E" stroke-width="1"/>
  <rect x="502" y="190" width="18" height="18" rx="2" fill="#0D9488" stroke="#0F766E" stroke-width="1"/>
  <rect x="524" y="190" width="18" height="18" rx="2" fill="#5EEAD4" stroke="#0F766E" stroke-width="1"/>
  <rect x="491" y="212" width="18" height="18" rx="2" fill="#2DD4BF" stroke="#0F766E" stroke-width="1"/>
  <rect x="513" y="212" width="18" height="18" rx="2" fill="#99F6E4" stroke="#0F766E" stroke-width="1"/>

  <text x="656" y="166" text-anchor="middle" class="label-bold">Tumor-Spot Weights</text>
  <rect x="580" y="176" width="152" height="28" rx="6" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.1"/>
  <text x="656" y="194" text-anchor="middle" font-size="12" font-weight="600" fill="#115E59">w<tspan dy="2" font-size="9">u</tspan><tspan dy="-2"> = &#957;</tspan><tspan dy="2" font-size="9">u</tspan><tspan dy="-2"> t</tspan><tspan dy="2" font-size="9">u</tspan><tspan dy="-2"> ,  w&#771;</tspan><tspan dy="2" font-size="9">u</tspan><tspan dy="-2"> = w</tspan><tspan dy="2" font-size="9">u</tspan><tspan dy="-2">/W</tspan><tspan dy="2" font-size="9">i</tspan></text>
  <text x="656" y="224" text-anchor="middle" class="small">Each patch counted at most once</text>
  <text x="656" y="241" text-anchor="middle" class="small">Non-overlapping cores &#8658; additive</text>

  <rect x="462" y="264" width="270" height="32" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="597" y="285" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">F<tspan dy="2.5" font-size="9">spatial</tspan><tspan dy="-2.5">(S) = &#8721;</tspan><tspan dy="2.5" font-size="9">u</tspan><tspan dy="-2.5"> w&#771;</tspan><tspan dy="2.5" font-size="9">u</tspan><tspan dy="-2.5"> &#120128;[u covered by S]</tspan></text>

  <!-- Sub-card 2B: Noisy-OR Molecular Capture -->
  <rect x="437" y="334" width="321" height="308" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
  <rect x="437" y="334" width="321" height="32" rx="10" fill="#F1F5F9"/>
  <text x="597" y="355" text-anchor="middle" class="card-title">Molecular Capture  F<tspan dy="2.5" font-size="9.5">molecular</tspan><tspan dy="-2.5">(S)</tspan></text>

  <!-- Step 2B.1: Core-level capture -->
  <rect x="456" y="380" width="283" height="48" rx="7" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.2"/>
  <text x="597" y="399" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1E3A8A">1. Core-Level Noisy-OR Capture (Member m)</text>
  <text x="597" y="418" text-anchor="middle" font-size="11.5" fill="#1E40AF">c<tspan dy="-4" font-size="8.5">(m)</tspan><tspan dy="6" font-size="8.5">s,a</tspan><tspan dy="-2"> = 1 &#8722; &#8719;</tspan><tspan dy="2" font-size="8.5">u&#8712;P_s</tspan><tspan dy="-2"> (1 &#8722; p</tspan><tspan dy="-4" font-size="8.5">(m)</tspan><tspan dy="6" font-size="8.5">u,a</tspan><tspan dy="-2">)</tspan><tspan dy="-4" font-size="8.5">w_u</tspan></text>

  <line x1="597" y1="428" x2="597" y2="446" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- Step 2B.2: Set-level Noisy-OR + Ensemble Average -->
  <rect x="456" y="450" width="283" height="52" rx="7" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.2"/>
  <text x="597" y="470" text-anchor="middle" font-size="11.5" font-weight="700" fill="#115E59">2. Set Capture &amp; Ensemble Epistemic Average</text>
  <text x="597" y="490" text-anchor="middle" font-size="11.5" fill="#0F766E">C&#772;<tspan dy="2.5" font-size="8.5">a</tspan><tspan dy="-2.5">(S) = (1/M) &#8721;</tspan><tspan dy="2.5" font-size="8.5">m</tspan><tspan dy="-2.5"> [ 1 &#8722; &#8719;</tspan><tspan dy="2.5" font-size="8.5">s&#8712;S</tspan><tspan dy="-2.5"> (1 &#8722; c</tspan><tspan dy="-4" font-size="8.5">(m)</tspan><tspan dy="6" font-size="8.5">s,a</tspan><tspan dy="-2">) ]</tspan></text>

  <line x1="540" y1="502" x2="540" y2="520" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- Step 2B.3: Presence Weighting P_a^+ -->
  <rect x="456" y="520" width="136" height="42" rx="7" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1.2"/>
  <text x="524" y="538" text-anchor="middle" font-size="11" font-weight="700" fill="#92400E">OOF Presence P<tspan dy="-3.5" font-size="8">+</tspan><tspan dy="5.5" font-size="8">i,a</tspan></text>
  <text x="524" y="553" text-anchor="middle" font-size="9.8" fill="#B45309">Logistic Calibrator</text>

  <rect x="603" y="520" width="136" height="42" rx="7" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.2"/>
  <text x="671" y="538" text-anchor="middle" font-size="11" font-weight="700" fill="#1E293B">Archetype Weights</text>
  <text x="671" y="553" text-anchor="middle" font-size="10" fill="#475569">&#969;<tspan dy="2" font-size="8">a</tspan><tspan dy="-2"> &gt; 0 , Z</tspan><tspan dy="2" font-size="8">i</tspan><tspan dy="-2"> = &#8721;&#969;</tspan><tspan dy="2" font-size="8">a</tspan><tspan dy="-2">P</tspan><tspan dy="-3" font-size="7.5">+</tspan></text>

  <line x1="524" y1="562" x2="524" y2="579" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow)"/>
  <line x1="671" y1="562" x2="671" y2="579" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow)"/>

  <!-- Final F_molecular pill -->
  <rect x="456" y="582" width="283" height="44" rx="7" fill="#0F766E"/>
  <text x="597" y="601" text-anchor="middle" font-size="11.8" font-weight="700" fill="#FFFFFF">F<tspan dy="2.5" font-size="8.8">molecular</tspan><tspan dy="-2.5">(S) = C&#770;</tspan><tspan dy="2.5" font-size="8.8">i</tspan><tspan dy="-2.5">(S) = (1/Z</tspan><tspan dy="2.5" font-size="8.8">i</tspan><tspan dy="-2.5">) &#8721; &#969;</tspan><tspan dy="2.5" font-size="8.8">a</tspan><tspan dy="-2.5"> P</tspan><tspan dy="-3.5" font-size="8.2">+</tspan><tspan dy="5.5" font-size="8.2">i,a</tspan><tspan dy="-2"> C&#772;</tspan><tspan dy="2.5" font-size="8.8">a</tspan><tspan dy="-2.5">(S)</tspan></text>
  <text x="597" y="618" text-anchor="middle" font-size="9.8" fill="#CCFBF1">Uncertainty enters per-archetype via ensemble average</text>

  <!-- ================= ARROW PANEL 2 -> PANEL 3 ================= -->
  <path d="M 780 210 H 796 V 340 H 809" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>
  <path d="M 780 488 H 796 V 340" fill="none" stroke="#475569" stroke-width="2.2"/>

  <!-- ================= PANEL 3: Constrained Greedy & Adaptive Stopping ================= -->
  <g filter="url(#shadow)">
    <rect x="812" y="18" width="376" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 826 18 H 1174 Q 1188 18 1188 32 V 36 H 812 V 32 Q 812 18 826 18 Z" fill="#0F766E"/>
  </g>
  <text x="1000" y="66" text-anchor="middle" class="panel-title">3. Greedy &amp; Adaptive Stopping</text>

  <!-- Combined Objective Formula Banner -->
  <rect x="834" y="88" width="332" height="46" rx="8" fill="#1E293B"/>
  <text x="1000" y="108" text-anchor="middle" font-size="11.5" font-weight="700" fill="#94A3B8">Monotone Submodular Objective (Constrained Greedy)</text>
  <text x="1000" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">F<tspan dy="2.5" font-size="9.5">i</tspan><tspan dy="-2.5">(S) = &#955; F</tspan><tspan dy="2.5" font-size="9.5">spatial</tspan><tspan dy="-2.5">(S) + (1 &#8722; &#955;) F</tspan><tspan dy="2.5" font-size="9.5">molecular</tspan><tspan dy="-2.5">(S)</tspan></text>

  <!-- Selected Cores H&E Slide -->
  <rect x="844" y="148" width="312" height="266" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.4"/>
  {tissue3}
  {"".join(sel_svg_p3)}
  <text x="1038" y="294" text-anchor="middle" font-size="10.2" font-weight="700" fill="#78350F">Rare</text>
  <text x="1038" y="305" text-anchor="middle" font-size="10.2" font-weight="700" fill="#78350F">Niche</text>

  <!-- Nested Sets Strip -->
  <rect x="844" y="424" width="312" height="34" rx="7" fill="#CCFBF1" stroke="#14B8A6" stroke-width="1.2"/>
  <text x="1000" y="445.5" text-anchor="middle" font-size="12.5" font-weight="700" fill="#115E59">Nested Sets:  S<tspan dy="2" font-size="9">1</tspan><tspan dy="-2"> &#8838; S</tspan><tspan dy="2" font-size="9">2</tspan><tspan dy="-2"> &#8838; S</tspan><tspan dy="2" font-size="9">3</tspan><tspan dy="-2"> &#8838; S</tspan><tspan dy="2" font-size="9">4</tspan><tspan dy="-2"> &#8838; &#8230; &#8838; S</tspan><tspan dy="2" font-size="9">K_i</tspan></text>

  <!-- Patient-Adaptive Stopping Box -->
  <rect x="834" y="472" width="332" height="170" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
  <rect x="834" y="472" width="332" height="30" rx="10" fill="#F1F5F9"/>
  <text x="1000" y="491.5" text-anchor="middle" class="card-title">Patient-Adaptive Stopping:  stop when C&#770;<tspan dy="2" font-size="9">i</tspan><tspan dy="-2">(S</tspan><tspan dy="2" font-size="9">k</tspan><tspan dy="-2">) &#8805; &#952;</tspan></text>

  <!-- Mini slide 1: Simple tumor -> 2 cores -->
  <rect x="848" y="514" width="144" height="92" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>
  {mini_simple}
  <circle cx="882" cy="555" r="7" fill="#14B8A6" fill-opacity="0.35" stroke="#0F766E" stroke-width="2"/>
  <circle cx="908" cy="566" r="7" fill="#14B8A6" fill-opacity="0.35" stroke="#0F766E" stroke-width="2"/>
  <text x="920" y="530" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">Simple Tumor</text>
  <text x="920" y="598" text-anchor="middle" font-size="11" font-weight="700" fill="#0F766E">Stops early &#8594; 2 Cores</text>

  <!-- Mini slide 2: Complex tumor -> 4 cores -->
  <rect x="1008" y="514" width="144" height="92" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>
  {mini_complex}
  <circle cx="1064" cy="548" r="6.5" fill="#14B8A6" fill-opacity="0.35" stroke="#0F766E" stroke-width="2"/>
  <circle cx="1090" cy="544" r="6.5" fill="#14B8A6" fill-opacity="0.35" stroke="#0F766E" stroke-width="2"/>
  <circle cx="1095" cy="564" r="6.5" fill="#14B8A6" fill-opacity="0.35" stroke="#0F766E" stroke-width="2"/>
  <circle cx="1068" cy="570" r="6.5" fill="#14B8A6" fill-opacity="0.35" stroke="#0F766E" stroke-width="2"/>
  <text x="1080" y="530" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">Complex Tumor</text>
  <text x="1080" y="598" text-anchor="middle" font-size="11" font-weight="700" fill="#B45309">More cores &#8594; 4 Cores</text>

  <text x="1000" y="628" text-anchor="middle" class="small">Abstention floor (H&amp;E-only): if Z<tspan dy="2" font-size="8.5">i</tspan><tspan dy="-2"> &lt; &#949;, assign full budget S</tspan><tspan dy="2" font-size="8.5">K_i</tspan></text>

  <!-- ================= ARROW PANEL 3 -> PANEL 4 ================= -->
  <path d="M 1188 300 H 1204 V 168 H 1216" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>
  <path d="M 1188 556 H 1204 V 440 H 1216" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>

  <!-- ================= PANEL 4: Statistical Calibration (RCPS / CRC) ================= -->
  <g filter="url(#shadow)">
    <rect x="1219" y="18" width="363" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 1233 18 H 1568 Q 1582 18 1582 32 V 36 H 1219 V 32 Q 1219 18 1233 18 Z" fill="#15803D"/>
  </g>
  <text x="1400" y="66" text-anchor="middle" class="panel-title">4. Risk Calibration (RCPS / CRC)</text>

  <!-- Calibration Cohort Box -->
  <rect x="1235" y="92" width="330" height="120" rx="10" fill="#FFFFFF" stroke="#64748B" stroke-width="1.3" stroke-dasharray="5,3"/>
  <text x="1400" y="114" text-anchor="middle" class="card-title">Eligible Calibration Patients  (N<tspan dy="2.5" font-size="9.5">cal</tspan><tspan dy="-2.5">, E</tspan><tspan dy="2.5" font-size="9.5">i</tspan><tspan dy="-2.5">=1)</tspan></text>
  <text x="1400" y="129" text-anchor="middle" class="small">Frozen selection policy evaluated against ST ground truth</text>
  {"".join(cal_slides)}

  <!-- Down arrow from calibration cohort to plot -->
  <line x1="1400" y1="212" x2="1400" y2="240" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>

  <!-- 2D Monotone Loss Plot Card -->
  <rect x="1235" y="246" width="330" height="278" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>

  <!-- Plot axes -->
  <line x1="1292" y1="470" x2="1544" y2="470" stroke="#1E293B" stroke-width="1.8" marker-end="url(#arrow)"/>
  <line x1="1292" y1="470" x2="1292" y2="274" stroke="#1E293B" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- Axis Labels -->
  <text x="1418" y="510" text-anchor="middle" class="label-bold">Stopping Threshold  &#952;  (0 &#8594; 1)</text>
  <text x="1256" y="374" text-anchor="middle" class="label-bold" transform="rotate(-90 1256 374)">Missed-Archetype Loss  L(&#952;)</text>

  <!-- X-axis ticks -->
  <text x="1296" y="486" text-anchor="middle" font-size="10.5" fill="#475569">0.0</text>
  <text x="1354" y="486" text-anchor="middle" font-size="10.5" fill="#475569">0.25</text>
  <text x="1412" y="486" text-anchor="middle" font-size="10.5" fill="#475569">0.50</text>
  <text x="1470" y="486" text-anchor="middle" font-size="10.5" fill="#15803D" font-weight="700">&#952;&#770;</text>
  <text x="1528" y="486" text-anchor="middle" font-size="10.5" fill="#475569">1.0</text>

  <!-- Y-axis ticks -->
  <text x="1285" y="473" text-anchor="end" font-size="10" fill="#475569">0</text>
  <text x="1285" y="418" text-anchor="end" font-size="10" font-weight="700" fill="#EA580C">&#945;</text>
  <text x="1285" y="302" text-anchor="end" font-size="10" fill="#475569">1</text>

  <!-- Shaded Hoeffding-Bentkus upper confidence band (Upper Bound passes EXACTLY through (1470, 414)!) -->
  <path d="M 1298 302 C 1345 348, 1405 384, 1470 414 C 1495 424, 1515 430, 1528 434
           L 1528 456 C 1510 453, 1490 449, 1470 442 C 1405 420, 1345 384, 1298 328 Z"
        fill="#DBEAFE" opacity="0.72"/>

  <!-- Empirical Loss Curve L_hat(theta) -->
  <path d="M 1298 328 C 1345 384, 1405 420, 1470 442 C 1490 449, 1510 453, 1528 456"
        fill="none" stroke="#1E3A8A" stroke-width="3.0" stroke-linecap="round"/>
  <!-- Upper Bound Curve (HB / CRC) intersecting Target Risk alpha at (1470, 414) -->
  <path d="M 1298 302 C 1345 348, 1405 384, 1470 414 C 1495 424, 1515 430, 1528 434"
        fill="none" stroke="#2563EB" stroke-width="1.8" stroke-dasharray="4,3"/>

  <!-- Target Risk alpha horizontal dashed line (at y=414) -->
  <line x1="1292" y1="414" x2="1540" y2="414" stroke="#EA580C" stroke-width="2.0" stroke-dasharray="6,4"/>
  <rect x="1474" y="391" width="76" height="19" rx="4" fill="#FFF7ED" stroke="#FDBA74" stroke-width="0.9"/>
  <text x="1512" y="404" text-anchor="middle" font-size="10.5" font-weight="700" fill="#C2410C">Target Risk &#945;</text>

  <!-- Fixed-Sequence Testing descending arrow (theta = 1 -> theta_hat) -->
  <path d="M 1526 322 Q 1498 304 1472 322" fill="none" stroke="#2563EB" stroke-width="2.0" marker-end="url(#arrow-blue)"/>
  <text x="1486" y="294" text-anchor="middle" font-size="10.2" font-weight="700" fill="#1D4ED8">Fixed-Sequence Test</text>
  <text x="1486" y="307" text-anchor="middle" font-size="9.8" fill="#1D4ED8">(&#952; = 1 &#8594; &#952;&#770;)</text>

  <!-- Certified Intersection Dot & Vertical Drop -->
  <line x1="1470" y1="414" x2="1470" y2="470" stroke="#15803D" stroke-width="2.2" stroke-dasharray="4,3"/>
  <circle cx="1470" cy="414" r="6" fill="#16A34A" stroke="#FFFFFF" stroke-width="2"/>

  <!-- Legend micro-tags -->
  <line x1="1306" y1="274" x2="1324" y2="274" stroke="#1E3A8A" stroke-width="2.6"/>
  <text x="1329" y="278" font-size="9.8" fill="#334155">Empirical L&#770;(&#952;)</text>
  <line x1="1306" y1="290" x2="1324" y2="290" stroke="#2563EB" stroke-width="1.6" stroke-dasharray="3,2"/>
  <text x="1329" y="294" font-size="9.8" fill="#334155">Risk Upper Bound</text>

  <!-- Certified Output Badge -->
  <rect x="1235" y="540" width="330" height="102" rx="10" fill="#DCFCE7" stroke="#16A34A" stroke-width="1.8"/>
  <text x="1400" y="566" text-anchor="middle" font-size="14" font-weight="700" fill="#14532D">Certified Threshold &#952;&#770;  (or Abstain)</text>
  <text x="1400" y="590" text-anchor="middle" font-size="11.5" font-weight="600" fill="#166534">Hoeffding&#8211;Bentkus RCPS:  Pr[ R(&#952;&#770;<tspan dy="2" font-size="8.5">&#948;</tspan><tspan dy="-2">) &#8804; &#945; ] &#8805; 1 &#8722; &#948;</tspan></text>
  <text x="1400" y="611" text-anchor="middle" font-size="11.5" font-weight="600" fill="#166534">Marginal CRC:  E[ L<tspan dy="2" font-size="8.5">test</tspan><tspan dy="-2">(&#952;&#770;) ] &#8804; &#945;</tspan></text>
  <text x="1400" y="631" text-anchor="middle" font-size="9.8" fill="#15803D">Patient-level finite-sample guarantee over eligible population</text>
</svg>'''
    return svg


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_str = build_svg()
    SVG_PATH.write_text(svg_str, encoding="utf-8")

    html_str = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: 16in 6.8in;
    margin: 0;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    width: 16in;
    height: 6.8in;
    overflow: hidden;
    background: #FFFFFF;
  }}
  svg {{
    display: block;
    width: 16in;
    height: 6.8in;
  }}
</style>
</head>
<body>
{svg_str}
</body>
</html>
"""
    HTML_PATH.write_text(html_str, encoding="utf-8")

    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge_exe = next((p for p in edge_candidates if p.exists()), None)
    if edge_exe is None:
        print(f"SVG written to {SVG_PATH}, but Microsoft Edge not found for PDF export.", file=sys.stderr)
        sys.exit(1)

    cmd = [
        str(edge_exe),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH.resolve()}",
        HTML_PATH.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.exists():
        # Fallback to classic --headless flag
        cmd[1] = "--headless"
        subprocess.run(cmd, capture_output=True, text=True, check=True)

    # Remove intermediate HTML file so paper/figures stays clean
    if HTML_PATH.exists():
        HTML_PATH.unlink()

    print(f"Generated crisp vector PDF: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")
    print(f"Source vector SVG saved to: {SVG_PATH}")


if __name__ == "__main__":
    main()
