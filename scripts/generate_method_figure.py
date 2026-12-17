"""Generate a 100% vector PDF methodology figure matched 1-to-1 to the finalized Methods section.

Exact symbol & section alignment:
  Panel 1 (Sec 2.2-2.3): Candidate cores S_i (radius r, separation d + delta_margin),
                         patches u in U_{i,s}, softmax ensemble p^{(m)}_{u,a}, weights w_u = nu_u t_u.
  Panel 2 (Sec 2.4-2.5): Spatial coverage F_i^{spatial}(S) + Noisy-OR molecular capture F_i^{molecular}(S)
                         -> Combined objective F_i(S) = lambda F_i^{spatial} + (1 - lambda) F_i^{molecular}.
  Panel 3 (Sec 2.5.4-2.6): Constrained greedy S_{i,0} <= ... <= S_{i,K_i} + Patient-adaptive stopping
                           k_i(theta) = min{k : C_hat_i(S_{i,k}) >= theta} + abstention floor Z_i < eps.
  Panel 4 (Sec 2.7-2.9): Eligible calibration cohort (N_cal, E_i=1), ST missed-archetype loss L_i(theta),
                         fixed-sequence Hoeffding-Bentkus test (p(theta) <= delta from theta=1 -> 0)
                         -> Certified theta_hat_delta with Pr[R(theta_hat_delta) <= alpha] >= 1 - delta.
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
    heterogeneous: bool = True,
) -> str:
    """Procedural vector H&E tumor tissue section (eosin pink + hematoxylin violet nests)."""
    rng = random.Random(seed)
    parts: list[str] = []

    n_pts = 24
    pts = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        rx = 88.0 * scale * (1.0 + 0.10 * math.sin(3 * ang + seed) + 0.06 * math.cos(5 * ang - seed))
        ry = 76.0 * scale * (1.0 + 0.09 * math.cos(2 * ang + seed * 0.7) + 0.06 * math.sin(4 * ang))
        pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))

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
    parts.append(
        f'<path d="{outer_path}" fill="#F3D1E0" stroke="#B5658A" stroke-width="{1.2*scale:.2f}"/>'
    )
    parts.append(f'<g clip-path="url(#{clip_id})">')

    lobe_colors = (
        ["#D98BB5", "#C471A8", "#B3629E", "#E6AAC7", "#A95A9D"]
        if heterogeneous
        else ["#E4A8C6", "#DDA0BE"]
    )
    n_lobes = 18 if heterogeneous else 9
    for _ in range(n_lobes):
        lx = cx + rng.uniform(-70, 70) * scale
        ly = cy + rng.uniform(-60, 60) * scale
        lrx = rng.uniform(14, 32) * scale
        lry = rng.uniform(11, 25) * scale
        rot = rng.uniform(0, 180)
        col = rng.choice(lobe_colors)
        parts.append(
            f'<ellipse cx="{lx:.1f}" cy="{ly:.1f}" rx="{lrx:.1f}" ry="{lry:.1f}" '
            f'transform="rotate({rot:.0f} {lx:.1f} {ly:.1f})" fill="{col}" opacity="0.54"/>'
        )

    n_nuclei = int(115 * scale) if scale >= 0.6 else int(36 * scale)
    for _ in range(n_nuclei):
        nx = cx + rng.uniform(-82, 82) * scale
        ny = cy + rng.uniform(-70, 70) * scale
        nr = rng.uniform(0.9, 2.0) * max(scale, 0.55)
        col = "#6B2D75" if rng.random() < 0.65 else "#8E4B94"
        parts.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{nr:.2f}" fill="{col}" opacity="0.58"/>')

    parts.append("</g>")
    return "\n".join(parts)


def build_svg() -> str:
    W, H = 1600, 680

    # --- Panel 1: H&E slide + eligible candidate cores S_i ---
    p1_cx, p1_cy = 200, 224
    tissue1 = _make_he_tissue_svg(p1_cx, p1_cy, scale=1.06, seed=11, heterogeneous=True)

    grid_coords = [
        (138, 166), (186, 166), (234, 166),
        (114, 214), (162, 214), (210, 214), (258, 214),
        (138, 262), (186, 262), (234, 262),
    ]
    cand_rings = []
    for gx, gy in grid_coords:
        cand_rings.append(
            f'<circle cx="{gx}" cy="{gy}" r="20" fill="#FFFFFF" fill-opacity="0.16" '
            f'stroke="#334155" stroke-width="1.5" stroke-dasharray="3,2"/>'
        )
    # Highlight one candidate core s for zoom-in
    cand_rings.append(
        '<circle cx="138" cy="262" r="20" fill="#0EA5E9" fill-opacity="0.18" '
        'stroke="#0284C7" stroke-width="2.3"/>'
    )

    # Magnified 3x3 patches u in U_{i,s}
    patch_tiles = []
    p_rng = random.Random(7)
    tile_cols = ["#E9B5CE", "#D78BB2", "#C778AA", "#E5A4C4", "#BD6A9E", "#DDA0BE", "#CE80B0", "#E8B1CC", "#C472A4"]
    for row in range(3):
        for col in range(3):
            tx = 53 + col * 24
            ty = 466 + row * 24
            c_fill = tile_cols[row * 3 + col]
            patch_tiles.append(
                f'<rect x="{tx}" y="{ty}" width="21" height="21" rx="2.5" fill="{c_fill}" '
                f'stroke="#7C3A6B" stroke-width="0.9"/>'
            )
            for _ in range(5):
                dx = tx + p_rng.uniform(3, 18)
                dy = ty + p_rng.uniform(3, 18)
                patch_tiles.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="1.4" fill="#581C66" opacity="0.65"/>')

    # --- Panel 3: H&E slide with ordered non-overlapping greedy sequence ---
    p3_cx, p3_cy = 1000, 260
    tissue3 = _make_he_tissue_svg(p3_cx, p3_cy, scale=1.02, seed=11, heterogeneous=True)
    selected_cores_p3 = [
        (938, 206, "1"),
        (1022, 202, "2"),
        (1042, 274, "3"),
        (952, 302, "4"),
    ]
    sel_svg_p3 = []
    for sx, sy, num in selected_cores_p3:
        sel_svg_p3.append(
            f'<circle cx="{sx}" cy="{sy}" r="21" fill="#14B8A6" fill-opacity="0.22" '
            f'stroke="#0F766E" stroke-width="3.0"/>'
            f'<circle cx="{sx+16}" cy="{sy-16}" r="10.5" fill="#0F766E" stroke="#FFFFFF" stroke-width="1.8"/>'
            f'<text x="{sx+16}" y="{sy-12.2}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">{num}</text>'
        )

    # --- Panel 4: 4 eligible calibration patient slides (E_i = 1) ---
    cal_slides = []
    for cx_c, sd_c in [(1272, 31), (1356, 37), (1440, 43), (1524, 51)]:
        cal_slides.append(
            f'<rect x="{cx_c-34}" y="138" width="68" height="58" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>'
        )
        cal_slides.append(_make_he_tissue_svg(cx_c, 167, scale=0.28, seed=sd_c, heterogeneous=True))

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      text {{
        font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
      }}
      .panel-title {{ font-size: 17.5px; font-weight: 700; fill: #0F172A; }}
      .card-title {{ font-size: 13px; font-weight: 700; fill: #1E293B; }}
      .label {{ font-size: 11.8px; font-weight: 500; fill: #334155; }}
      .label-bold {{ font-size: 11.8px; font-weight: 700; fill: #1E293B; }}
      .small {{ font-size: 10.6px; font-weight: 500; fill: #475569; }}
    </style>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#475569"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#2563EB"/>
    </marker>
    <filter id="shadow" x="-4%" y="-4%" width="108%" height="108%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ================= PANEL 1: Candidate Cores & Softmax Ensemble ================= -->
  <g filter="url(#shadow)">
    <rect x="18" y="18" width="364" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 32 18 H 368 Q 382 18 382 32 V 36 H 18 V 32 Q 18 18 32 18 Z" fill="#3B5B8A"/>
  </g>
  <text x="200" y="64" text-anchor="middle" class="panel-title">1. Candidate Cores &amp; Ensemble</text>

  <!-- H&E Slide -->
  <rect x="44" y="86" width="312" height="270" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.4"/>
  {tissue1}
  {"".join(cand_rings)}

  <!-- Radius r and separation d + delta_margin -->
  <line x1="186" y1="140" x2="186" y2="164" stroke="#1E293B" stroke-width="1.2"/>
  <line x1="234" y1="140" x2="234" y2="164" stroke="#1E293B" stroke-width="1.2"/>
  <line x1="189" y1="143" x2="231" y2="143" stroke="#1E293B" stroke-width="1.5" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
  <rect x="160" y="114" width="102" height="21" rx="4" fill="#FFFFFF" fill-opacity="0.94" stroke="#CBD5E1" stroke-width="1"/>
  <text x="211" y="129" text-anchor="middle" font-size="11.2" font-weight="700" fill="#0F172A">&#8805; d + &#948;<tspan dy="2.5" font-size="8.5">margin</tspan><tspan dy="-2.5"> (d=2r)</tspan></text>

  <!-- Eligible pool S_i pill -->
  <rect x="130" y="328" width="218" height="22" rx="11" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1"/>
  <text x="239" y="343" text-anchor="middle" font-size="10.4" font-weight="600" fill="#1E40AF">Eligible Cores S<tspan dy="2" font-size="7.8">i</tspan><tspan dy="-2"> (Coverage, Purity, Feasible)</tspan></text>

  <!-- Zoom cone to patches u in U_(i,s) -->
  <line x1="120" y1="274" x2="45" y2="456" stroke="#0284C7" stroke-width="1.4" stroke-dasharray="4,3"/>
  <line x1="156" y1="274" x2="130" y2="456" stroke="#0284C7" stroke-width="1.4" stroke-dasharray="4,3"/>

  <rect x="44" y="456" width="88" height="88" rx="8" fill="#FFFFFF" stroke="#0284C7" stroke-width="1.8"/>
  {"".join(patch_tiles)}
  <text x="88" y="561" text-anchor="middle" class="small">Patches u &#8712; U<tspan dy="2" font-size="8.5">i,s</tspan></text>

  <!-- Arrow Patches -> Categorical Softmax Ensemble -->
  <line x1="134" y1="500" x2="162" y2="500" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Ensemble M Softmax Classifiers -->
  <rect x="166" y="446" width="190" height="114" rx="9" fill="#FFFFFF" stroke="#3B82F6" stroke-width="1.3"/>
  <text x="261" y="466" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1E3A8A">Softmax Ensemble (m = 1,&#8230;,M)</text>
  <rect x="182" y="476" width="158" height="22" rx="5" fill="#DBEAFE" stroke="#60A5FA" stroke-width="1"/>
  <text x="261" y="491" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1E3A8A">Member 1 &#8594; p<tspan dy="-3.5" font-size="8">(1)</tspan><tspan dy="5.5" font-size="8">u,a</tspan></text>
  <text x="261" y="514" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">&#8942;</text>
  <rect x="182" y="522" width="158" height="22" rx="5" fill="#DBEAFE" stroke="#60A5FA" stroke-width="1"/>
  <text x="261" y="537" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1E3A8A">Member M &#8594; p<tspan dy="-3.5" font-size="8">(M)</tspan><tspan dy="5.5" font-size="8">u,a</tspan></text>

  <!-- Bottom summary pill -->
  <rect x="44" y="584" width="312" height="58" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="200" y="604" text-anchor="middle" class="label-bold">Categorical Archetype Probs:  &#8721;<tspan dy="2" font-size="8.5">a=1..A</tspan><tspan dy="-2"> p</tspan><tspan dy="-3.5" font-size="8">(m)</tspan><tspan dy="5.5" font-size="8">u,a</tspan><tspan dy="-2"> = 1</tspan></text>
  <text x="200" y="624" text-anchor="middle" class="small">Tumor-spot weights:  w<tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> = &#957;</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> t</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> ,  w&#771;</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> = w</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> / W</tspan><tspan dy="2" font-size="8">i</tspan></text>

  <!-- ================= ARROW PANEL 1 -> PANEL 2 ================= -->
  <path d="M 382 340 H 398 V 202 H 412" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>
  <path d="M 398 340 V 480 H 412" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>

  <!-- ================= PANEL 2: Spatial & Molecular Objectives ================= -->
  <g filter="url(#shadow)">
    <rect x="415" y="18" width="365" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 429 18 H 766 Q 780 18 780 32 V 36 H 415 V 32 Q 415 18 429 18 Z" fill="#0D9488"/>
  </g>
  <text x="597" y="64" text-anchor="middle" class="panel-title">2. Spatial &amp; Molecular Objectives</text>

  <!-- Sub-card 2A: Spatial Coverage -->
  <rect x="437" y="90" width="321" height="214" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
  <rect x="437" y="90" width="321" height="30" rx="10" fill="#F1F5F9"/>
  <text x="597" y="110" text-anchor="middle" class="card-title">Spatial Coverage  F<tspan dy="-3.5" font-size="8.5">spatial</tspan><tspan dy="5.5" font-size="8.5">i</tspan><tspan dy="-2">(S) &#8712; [0, 1]</tspan></text>

  <circle cx="508" cy="188" r="42" fill="#F0FDFA" stroke="#0D9488" stroke-width="2.2"/>
  <rect x="481" y="162" width="16" height="16" rx="2" fill="#99F6E4" stroke="#0F766E" stroke-width="1"/>
  <rect x="500" y="162" width="16" height="16" rx="2" fill="#2DD4BF" stroke="#0F766E" stroke-width="1"/>
  <rect x="519" y="162" width="16" height="16" rx="2" fill="#5EEAD4" stroke="#0F766E" stroke-width="1"/>
  <rect x="481" y="181" width="16" height="16" rx="2" fill="#14B8A6" stroke="#0F766E" stroke-width="1"/>
  <rect x="500" y="181" width="16" height="16" rx="2" fill="#0D9488" stroke="#0F766E" stroke-width="1"/>
  <rect x="519" y="181" width="16" height="16" rx="2" fill="#5EEAD4" stroke="#0F766E" stroke-width="1"/>
  <rect x="491" y="200" width="16" height="16" rx="2" fill="#2DD4BF" stroke="#0F766E" stroke-width="1"/>
  <rect x="510" y="200" width="16" height="16" rx="2" fill="#99F6E4" stroke="#0F766E" stroke-width="1"/>

  <text x="654" y="162" text-anchor="middle" class="label-bold">Patch-to-Core Membership</text>
  <rect x="576" y="172" width="156" height="26" rx="6" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.1"/>
  <text x="654" y="189" text-anchor="middle" font-size="11.2" font-weight="600" fill="#115E59">H<tspan dy="2" font-size="8.5">i,u,s</tspan><tspan dy="-2"> = &#120128;[ ||x</tspan><tspan dy="2" font-size="8.5">u</tspan><tspan dy="-2"> &#8722; c</tspan><tspan dy="2" font-size="8.5">s</tspan><tspan dy="-2">|| &#8804; r ]</tspan></text>
  <text x="654" y="217" text-anchor="middle" class="small">Weights w&#771;<tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> = &#957;</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2">t</tspan><tspan dy="2" font-size="8">u</tspan><tspan dy="-2"> / W</tspan><tspan dy="2" font-size="8">i</tspan></text>
  <text x="654" y="233" text-anchor="middle" class="small">Each patch counted at most once</text>

  <rect x="454" y="256" width="287" height="34" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="597" y="278" text-anchor="middle" font-size="11.8" font-weight="700" fill="#0F172A">F<tspan dy="-3.5" font-size="8.5">spatial</tspan><tspan dy="5.5" font-size="8.5">i</tspan><tspan dy="-2">(S) = &#8721;</tspan><tspan dy="2" font-size="8.5">u&#8712;U_i</tspan><tspan dy="-2"> w&#771;</tspan><tspan dy="2" font-size="8.5">u</tspan><tspan dy="-2"> &#120128;[ &#8721;</tspan><tspan dy="2" font-size="8.5">s&#8712;S</tspan><tspan dy="-2"> H</tspan><tspan dy="2" font-size="8.5">i,u,s</tspan><tspan dy="-2"> &gt; 0 ]</tspan></text>

  <!-- Sub-card 2B: Ensemble Noisy-OR Molecular Capture -->
  <rect x="437" y="324" width="321" height="318" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
  <rect x="437" y="324" width="321" height="30" rx="10" fill="#F1F5F9"/>
  <text x="597" y="344" text-anchor="middle" class="card-title">Molecular Capture  F<tspan dy="-3.5" font-size="8.5">molecular</tspan><tspan dy="5.5" font-size="8.5">i</tspan><tspan dy="-2">(S) &#8712; [0, 1]</tspan></text>

  <!-- 1. Core-level capture -->
  <rect x="454" y="368" width="287" height="48" rx="7" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.2"/>
  <text x="597" y="387" text-anchor="middle" font-size="11.2" font-weight="700" fill="#1E3A8A">1. Core-Level Capture (Member m)</text>
  <text x="597" y="406" text-anchor="middle" font-size="11.2" fill="#1E40AF">c<tspan dy="-3.5" font-size="8">(m)</tspan><tspan dy="5.5" font-size="8">i,s,a</tspan><tspan dy="-2"> = 1 &#8722; &#8719;</tspan><tspan dy="2" font-size="8">u&#8712;U_i,s</tspan><tspan dy="-2"> (1 &#8722; p</tspan><tspan dy="-3.5" font-size="8">(m)</tspan><tspan dy="5.5" font-size="8">u,a</tspan><tspan dy="-2">)</tspan><tspan dy="-3.5" font-size="8">&#957;_u t_u</tspan></text>

  <line x1="597" y1="416" x2="597" y2="434" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- 2. Noisy-OR across cores + ensemble mean -->
  <rect x="454" y="438" width="287" height="58" rx="7" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.2"/>
  <text x="597" y="456" text-anchor="middle" font-size="11.2" font-weight="700" fill="#115E59">2. Noisy-OR Set Capture &amp; Ensemble Average</text>
  <text x="597" y="473" text-anchor="middle" font-size="10.8" fill="#0F766E">C<tspan dy="-3.5" font-size="8">(m)</tspan><tspan dy="5.5" font-size="8">i,a</tspan><tspan dy="-2">(S) = 1 &#8722; &#8719;</tspan><tspan dy="2" font-size="8">s&#8712;S</tspan><tspan dy="-2"> (1 &#8722; c</tspan><tspan dy="-3.5" font-size="8">(m)</tspan><tspan dy="5.5" font-size="8">i,s,a</tspan><tspan dy="-2">)</tspan></text>
  <text x="597" y="489" text-anchor="middle" font-size="10.8" font-weight="600" fill="#0F766E">C&#772;<tspan dy="2" font-size="8">i,a</tspan><tspan dy="-2">(S) = (1/M) &#8721;</tspan><tspan dy="2" font-size="8">m=1..M</tspan><tspan dy="-2"> C</tspan><tspan dy="-3.5" font-size="8">(m)</tspan><tspan dy="5.5" font-size="8">i,a</tspan><tspan dy="-2">(S)</tspan></text>

  <line x1="524" y1="496" x2="524" y2="514" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow)"/>
  <line x1="671" y1="496" x2="671" y2="514" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow)"/>

  <!-- 3. Presence P_i,a^+ & Weights omega_a -->
  <rect x="454" y="518" width="138" height="40" rx="7" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1.2"/>
  <text x="523" y="535" text-anchor="middle" font-size="10.8" font-weight="700" fill="#92400E">Predicted Presence</text>
  <text x="523" y="550" text-anchor="middle" font-size="10.2" fill="#B45309">P<tspan dy="-3" font-size="7.5">+</tspan><tspan dy="5" font-size="7.5">i,a</tspan><tspan dy="-2"> &#8712; [0, 1] (H&amp;E)</tspan></text>

  <rect x="603" y="518" width="138" height="40" rx="7" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.2"/>
  <text x="672" y="535" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1E293B">Archetype Weights</text>
  <text x="672" y="550" text-anchor="middle" font-size="10.2" fill="#475569">&#969;<tspan dy="2" font-size="7.5">a</tspan><tspan dy="-2"> &gt; 0 , Z</tspan><tspan dy="2" font-size="7.5">i</tspan><tspan dy="-2"> = &#8721; &#969;</tspan><tspan dy="2" font-size="7.5">a</tspan><tspan dy="-2"> P</tspan><tspan dy="-3" font-size="7.5">+</tspan><tspan dy="5" font-size="7.5">i,a</tspan></text>

  <line x1="523" y1="558" x2="523" y2="576" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow)"/>
  <line x1="672" y1="558" x2="672" y2="576" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow)"/>

  <!-- Final F_molecular pill -->
  <rect x="454" y="580" width="287" height="48" rx="7" fill="#0F766E"/>
  <text x="597" y="601" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">F<tspan dy="-3.5" font-size="8.2">molecular</tspan><tspan dy="5.5" font-size="8.2">i</tspan><tspan dy="-2">(S) = C&#770;</tspan><tspan dy="2" font-size="8.5">i</tspan><tspan dy="-2">(S) = (1/Z</tspan><tspan dy="2" font-size="8.5">i</tspan><tspan dy="-2">) &#8721; &#969;</tspan><tspan dy="2" font-size="8.5">a</tspan><tspan dy="-2"> P</tspan><tspan dy="-3.5" font-size="8">+</tspan><tspan dy="5.5" font-size="8">i,a</tspan><tspan dy="-2"> C&#772;</tspan><tspan dy="2" font-size="8.5">i,a</tspan><tspan dy="-2">(S)</tspan></text>
  <text x="597" y="619" text-anchor="middle" font-size="9.8" fill="#CCFBF1">Defined for Z<tspan dy="2" font-size="7.5">i</tspan><tspan dy="-2"> &#8805; &#949; (else 0 for objective evaluation)</tspan></text>

  <!-- ================= ARROW PANEL 2 -> PANEL 3 ================= -->
  <path d="M 780 202 H 796 V 340 H 809" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>
  <path d="M 780 480 H 796 V 340" fill="none" stroke="#475569" stroke-width="2.2"/>

  <!-- ================= PANEL 3: Constrained Greedy & Adaptive Stopping ================= -->
  <g filter="url(#shadow)">
    <rect x="812" y="18" width="376" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 826 18 H 1174 Q 1188 18 1188 32 V 36 H 812 V 32 Q 812 18 826 18 Z" fill="#0F766E"/>
  </g>
  <text x="1000" y="64" text-anchor="middle" class="panel-title">3. Greedy &amp; Adaptive Stopping</text>

  <!-- Combined Objective Banner -->
  <rect x="832" y="86" width="336" height="50" rx="8" fill="#1E293B"/>
  <text x="1000" y="105" text-anchor="middle" font-size="11" font-weight="600" fill="#CBD5E1">Combined Monotone Submodular Objective</text>
  <text x="1000" y="125" text-anchor="middle" font-size="12.8" font-weight="700" fill="#FFFFFF">F<tspan dy="2" font-size="9">i</tspan><tspan dy="-2">(S) = &#955; F</tspan><tspan dy="-3.5" font-size="8.5">spatial</tspan><tspan dy="5.5" font-size="8.5">i</tspan><tspan dy="-2">(S) + (1 &#8722; &#955;) F</tspan><tspan dy="-3.5" font-size="8.5">molecular</tspan><tspan dy="5.5" font-size="8.5">i</tspan><tspan dy="-2">(S)</tspan></text>

  <!-- H&E Slide with ordered greedy cores -->
  <rect x="844" y="148" width="312" height="232" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.4"/>
  {tissue3}
  {"".join(sel_svg_p3)}
  <rect x="872" y="352" width="256" height="20" rx="10" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1"/>
  <text x="1000" y="366" text-anchor="middle" font-size="10.2" font-weight="600" fill="#115E59">Constrained Greedy over Feasible Cores F<tspan dy="2" font-size="7.8">i</tspan><tspan dy="-2">(S</tspan><tspan dy="2" font-size="7.8">i,k&#8722;1</tspan><tspan dy="-2">)</tspan></text>

  <!-- Nested Sequence Strip -->
  <rect x="844" y="390" width="312" height="34" rx="7" fill="#CCFBF1" stroke="#14B8A6" stroke-width="1.2"/>
  <text x="1000" y="411.5" text-anchor="middle" font-size="12.2" font-weight="700" fill="#115E59">Nested Sequence:  S<tspan dy="2" font-size="8.5">i,0</tspan><tspan dy="-2"> &#8838; S</tspan><tspan dy="2" font-size="8.5">i,1</tspan><tspan dy="-2"> &#8838; &#8230; &#8838; S</tspan><tspan dy="2" font-size="8.5">i,K_i</tspan><tspan dy="-2">  (K</tspan><tspan dy="2" font-size="8.5">i</tspan><tspan dy="-2"> &#8804; B</tspan><tspan dy="2" font-size="8.5">max</tspan><tspan dy="-2">)</tspan></text>

  <!-- Patient-Adaptive Stopping Rule Card -->
  <rect x="832" y="438" width="336" height="204" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
  <rect x="832" y="438" width="336" height="30" rx="10" fill="#F1F5F9"/>
  <text x="1000" y="458" text-anchor="middle" class="card-title">Patient-Adaptive Stopping Rule  S<tspan dy="2" font-size="9">i</tspan><tspan dy="-2">(&#952;)</tspan></text>

  <!-- Mini C_hat(S_k) vs k stepping chart showing adaptive stop -->
  <line x1="874" y1="564" x2="1134" y2="564" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
  <line x1="874" y1="564" x2="874" y2="480" stroke="#334155" stroke-width="1.5" marker-end="url(#arrow)"/>
  <text x="1004" y="582" text-anchor="middle" font-size="10.2" font-weight="600" fill="#334155">Greedy Iteration k  (1, 2, 3, 4, &#8230;, K<tspan dy="2" font-size="7.8">i</tspan><tspan dy="-2">)</tspan></text>
  <text x="853" y="524" text-anchor="middle" font-size="10.2" font-weight="600" fill="#334155" transform="rotate(-90 853 524)">C&#770;<tspan dy="2" font-size="7.8">i</tspan><tspan dy="-2">(S</tspan><tspan dy="2" font-size="7.8">i,k</tspan><tspan dy="-2">)</tspan></text>

  <!-- Threshold theta horizontal dashed line -->
  <line x1="874" y1="504" x2="1126" y2="504" stroke="#16A34A" stroke-width="1.8" stroke-dasharray="5,3"/>
  <text x="1130" y="508" font-size="10.5" font-weight="700" fill="#15803D">&#952;</text>

  <!-- Fast-rising patient curve (stops at k=2) -->
  <polyline points="874,564 918,522 962,494 1006,486 1050,483" fill="none" stroke="#0D9488" stroke-width="2.4"/>
  <circle cx="962" cy="494" r="4.5" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.4"/>
  <line x1="962" y1="494" x2="962" y2="564" stroke="#0D9488" stroke-width="1.3" stroke-dasharray="3,2"/>
  <text x="954" y="484" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0F766E">Stop k=2</text>

  <!-- Slow-rising patient curve (stops at k=4) -->
  <polyline points="874,564 918,546 962,530 1006,515 1050,498 1094,490" fill="none" stroke="#D97706" stroke-width="2.4"/>
  <circle cx="1050" cy="498" r="4.5" fill="#D97706" stroke="#FFFFFF" stroke-width="1.4"/>
  <line x1="1050" y1="498" x2="1050" y2="564" stroke="#D97706" stroke-width="1.3" stroke-dasharray="3,2"/>
  <text x="1064" y="489" text-anchor="middle" font-size="9.5" font-weight="700" fill="#B45309">Stop k=4</text>

  <!-- Exact rule + abstention floor -->
  <rect x="846" y="592" width="308" height="40" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="1000" y="608" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0F172A">k<tspan dy="2" font-size="7.8">i</tspan><tspan dy="-2">(&#952;) = min&#123; k : C&#770;</tspan><tspan dy="2" font-size="7.8">i</tspan><tspan dy="-2">(S</tspan><tspan dy="2" font-size="7.8">i,k</tspan><tspan dy="-2">) &#8805; &#952; &#125;  ;   S</tspan><tspan dy="2" font-size="7.8">i</tspan><tspan dy="-2">(1) = S</tspan><tspan dy="2" font-size="7.8">i,K_i</tspan></text>
  <text x="1000" y="624" text-anchor="middle" font-size="9.6" fill="#475569">Abstention floor (H&amp;E-only): if Z<tspan dy="1.8" font-size="7.5">i</tspan><tspan dy="-1.8"> &lt; &#949;, set S</tspan><tspan dy="1.8" font-size="7.5">i</tspan><tspan dy="-1.8">(&#952;) = S</tspan><tspan dy="1.8" font-size="7.5">i,K_i</tspan><tspan dy="-1.8"> &#8704;&#952;</tspan></text>

  <!-- ================= ARROW PANEL 3 -> PANEL 4 ================= -->
  <path d="M 1188 300 H 1204 V 166 H 1216" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>
  <path d="M 1188 530 H 1204 V 430 H 1216" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>

  <!-- ================= PANEL 4: High-Probability Risk Calibration ================= -->
  <g filter="url(#shadow)">
    <rect x="1219" y="18" width="363" height="644" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
    <path d="M 1233 18 H 1568 Q 1582 18 1582 32 V 36 H 1219 V 32 Q 1219 18 1233 18 Z" fill="#15803D"/>
  </g>
  <text x="1400" y="64" text-anchor="middle" class="panel-title">4. High-Probability Calibration</text>

  <!-- Eligible Calibration Cohort Box -->
  <rect x="1235" y="88" width="330" height="122" rx="10" fill="#FFFFFF" stroke="#64748B" stroke-width="1.3" stroke-dasharray="5,3"/>
  <text x="1400" y="110" text-anchor="middle" class="card-title">Eligible Calibration Patients  (N<tspan dy="2" font-size="9">cal</tspan><tspan dy="-2">, E</tspan><tspan dy="2" font-size="9">i</tspan><tspan dy="-2">=1)</tspan></text>
  <text x="1400" y="126" text-anchor="middle" class="small">Frozen policy; ST loss L<tspan dy="2" font-size="8">i</tspan><tspan dy="-2">(&#952;) = missed fraction of A</tspan><tspan dy="-3" font-size="7.5">+</tspan><tspan dy="5" font-size="7.5">i</tspan></text>
  {"".join(cal_slides)}

  <line x1="1400" y1="210" x2="1400" y2="236" stroke="#475569" stroke-width="2.2" marker-end="url(#arrow)"/>

  <!-- 2D Monotone Loss & Fixed-Sequence Hoeffding-Bentkus Testing Plot -->
  <rect x="1235" y="242" width="330" height="278" rx="10" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>

  <!-- Plot axes -->
  <line x1="1292" y1="466" x2="1544" y2="466" stroke="#1E293B" stroke-width="1.8" marker-end="url(#arrow)"/>
  <line x1="1292" y1="466" x2="1292" y2="270" stroke="#1E293B" stroke-width="1.8" marker-end="url(#arrow)"/>

  <text x="1418" y="506" text-anchor="middle" class="label-bold">Threshold Grid  &#952; &#8712; &#920;  (0 &#8594; 1)</text>
  <text x="1256" y="370" text-anchor="middle" class="label-bold" transform="rotate(-90 1256 370)">Empirical Loss  L&#770;<tspan dy="2" font-size="8.5">cal</tspan><tspan dy="-2">(&#952;)</tspan></text>

  <!-- X-axis ticks -->
  <text x="1296" y="482" text-anchor="middle" font-size="10.2" fill="#475569">0</text>
  <text x="1354" y="482" text-anchor="middle" font-size="10.2" fill="#475569">0.25</text>
  <text x="1412" y="482" text-anchor="middle" font-size="10.2" fill="#475569">0.50</text>
  <text x="1470" y="482" text-anchor="middle" font-size="10.8" fill="#15803D" font-weight="700">&#952;&#770;<tspan dy="2" font-size="8">&#948;</tspan></text>
  <text x="1528" y="482" text-anchor="middle" font-size="10.2" fill="#475569">1</text>

  <!-- Y-axis ticks -->
  <text x="1285" y="469" text-anchor="end" font-size="10" fill="#475569">0</text>
  <text x="1285" y="414" text-anchor="end" font-size="10" font-weight="700" fill="#EA580C">&#945;</text>
  <text x="1285" y="298" text-anchor="end" font-size="10" fill="#475569">1</text>

  <!-- Shaded Hoeffding-Bentkus region (upper bound crosses alpha EXACTLY at (1470, 410)) -->
  <path d="M 1298 298 C 1345 344, 1405 380, 1470 410 C 1495 420, 1515 426, 1528 430
           L 1528 452 C 1510 449, 1490 445, 1470 438 C 1405 416, 1345 380, 1298 324 Z"
        fill="#DBEAFE" opacity="0.72"/>

  <!-- Empirical Loss Curve L_hat_cal(theta) -->
  <path d="M 1298 324 C 1345 380, 1405 416, 1470 438 C 1490 445, 1510 449, 1528 452"
        fill="none" stroke="#1E3A8A" stroke-width="3.0" stroke-linecap="round"/>
  <!-- Hoeffding-Bentkus Upper Bound Curve -->
  <path d="M 1298 298 C 1345 344, 1405 380, 1470 410 C 1495 420, 1515 426, 1528 430"
        fill="none" stroke="#2563EB" stroke-width="1.8" stroke-dasharray="4,3"/>

  <!-- Target Risk alpha line (y = 410) -->
  <line x1="1292" y1="410" x2="1540" y2="410" stroke="#EA580C" stroke-width="2.0" stroke-dasharray="6,4"/>
  <rect x="1474" y="387" width="76" height="19" rx="4" fill="#FFF7ED" stroke="#FDBA74" stroke-width="0.9"/>
  <text x="1512" y="400" text-anchor="middle" font-size="10.2" font-weight="700" fill="#C2410C">Target Risk &#945;</text>

  <!-- Fixed-Sequence Testing arrow (theta_0=1 -> theta_hat_delta) -->
  <path d="M 1528 352 Q 1500 336 1474 352" fill="none" stroke="#2563EB" stroke-width="2.0" marker-end="url(#arrow-blue)"/>
  <text x="1500" y="318" text-anchor="middle" font-size="9.8" font-weight="700" fill="#1D4ED8">Fixed-Sequence Test</text>
  <text x="1500" y="331" text-anchor="middle" font-size="9.4" fill="#1D4ED8">Reject H<tspan dy="1.8" font-size="7.5">&#952;</tspan><tspan dy="-1.8"> if p(&#952;) &#8804; &#948;</tspan></text>

  <!-- Certified Intersection Dot -->
  <line x1="1470" y1="410" x2="1470" y2="466" stroke="#15803D" stroke-width="2.2" stroke-dasharray="4,3"/>
  <circle cx="1470" cy="410" r="6" fill="#16A34A" stroke="#FFFFFF" stroke-width="2"/>

  <!-- Legend -->
  <line x1="1304" y1="266" x2="1322" y2="266" stroke="#1E3A8A" stroke-width="2.6"/>
  <text x="1327" y="270" font-size="9.6" fill="#334155">Empirical L&#770;<tspan dy="1.8" font-size="7.5">cal</tspan><tspan dy="-1.8">(&#952;)</tspan></text>
  <line x1="1304" y1="283" x2="1322" y2="283" stroke="#2563EB" stroke-width="1.6" stroke-dasharray="3,2"/>
  <text x="1327" y="287" font-size="9.6" fill="#334155">HB Upper Bound</text>

  <!-- Certified Output Badge -->
  <rect x="1235" y="536" width="330" height="106" rx="10" fill="#DCFCE7" stroke="#16A34A" stroke-width="1.8"/>
  <text x="1400" y="560" text-anchor="middle" font-size="13.5" font-weight="700" fill="#14532D">Certified Threshold &#952;&#770;<tspan dy="2" font-size="9.5">&#948;</tspan><tspan dy="-2"> (Abstain if p(1) &gt; &#948;)</tspan></text>
  <text x="1400" y="585" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">Pr<tspan dy="2.5" font-size="8.5">D_cal</tspan><tspan dy="-2.5">[ R(&#952;&#770;</tspan><tspan dy="2.5" font-size="8.5">&#948;</tspan><tspan dy="-2.5">) &#8804; &#945; ] &#8805; 1 &#8722; &#948;</tspan></text>
  <text x="1400" y="608" text-anchor="middle" font-size="10.2" fill="#15803D">where R(&#952;) = E[ L<tspan dy="1.8" font-size="7.8">i</tspan><tspan dy="-1.8">(&#952;) | E</tspan><tspan dy="1.8" font-size="7.8">i</tspan><tspan dy="-1.8"> = 1 ]</tspan></text>
  <text x="1400" y="627" text-anchor="middle" font-size="9.8" fill="#166534">Zero-loss floor: p(&#952;) = (1 &#8722; &#945;)<tspan dy="-3" font-size="7.8">N_cal</tspan></text>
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
        cmd[1] = "--headless"
        subprocess.run(cmd, capture_output=True, text=True, check=True)

    if HTML_PATH.exists():
        HTML_PATH.unlink()

    print(f"Generated aligned vector PDF: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
