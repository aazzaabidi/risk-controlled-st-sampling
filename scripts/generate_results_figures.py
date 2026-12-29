"""Generate publication-grade 100% vector PDF result figures from verified real HEST-1k + UNI runs.

Produces:
  - paper/figures/fig2_results_comparison.pdf (3-panel Risk Control, Adaptive Efficiency & Ensemble M Ablation)
  - paper/figures/fig3_explainability_audit.pdf (3-panel Stage 5 Quantitative Audit, Shift Detection & Real Marker Case Studies)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"


def _export_svg_to_pdf(svg_str: str, stem: str, w_in: float, h_in: float) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / f"{stem}.svg"
    html_path = OUT_DIR / f"{stem}.html"
    pdf_path = OUT_DIR / f"{stem}.pdf"

    svg_path.write_text(svg_str, encoding="utf-8")
    html_str = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {w_in}in {h_in}in; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {w_in}in; height: {h_in}in; overflow: hidden; background: #FFFFFF; }}
  svg {{ display: block; width: {w_in}in; height: {h_in}in; }}
</style>
</head>
<body>
{svg_str}
</body>
</html>"""
    html_path.write_text(html_str, encoding="utf-8")

    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge_exe = next((p for p in edge_candidates if p.exists()), None)
    if edge_exe is None:
        raise RuntimeError("Microsoft Edge not found for vector PDF rendering.")

    cmd = [
        str(edge_exe),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        cmd[1] = "--headless"
        subprocess.run(cmd, capture_output=True, text=True, check=True)

    if html_path.exists():
        html_path.unlink()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    return pdf_path


def build_fig2_svg() -> str:
    """Figure 2: (A) Realized CRC Risk vs alpha=0.20, (B) Adaptive vs Fixed Core Savings, (C) Ensemble M Ablation."""
    W, H = 1560, 520

    # --- Panel A: Realized CRC Risk across 4 real benchmarks ---
    # Benchmarks: ccRCC (5-seed), IDC Int (5-seed), IDC LOCO, IDC External
    pA_x0, pA_y0, pA_w, pA_h = 72, 92, 430, 326
    y_max_a = 0.28

    def yA(v: float) -> float:
        return pA_y0 + pA_h - (v / y_max_a) * pA_h

    benchmarks_a = [
        ("ccRCC\n(5-seed)", [0.109, 0.084, 0.074, 0.053]),
        ("IDC Int.\n(5-seed)", [0.110, 0.146, 0.165, 0.098]),
        ("IDC LOCO\n(HER2ST)", [0.062, 0.240, 0.073, 0.094]),
        ("IDC Ext.\n(Visium)", [0.000, 0.067, 0.000, 0.117]),
    ]
    colors_a = ["#94A3B8", "#F59E0B", "#6366F1", "#0D9488"]
    names_a = ["Random", "Spatial-only", "S2-omics-style", "Proposed"]

    bars_a = []
    group_w = pA_w / 4.0
    bw = 20
    gap = 3
    for gi, (lbl, vals) in enumerate(benchmarks_a):
        gx = pA_x0 + gi * group_w + (group_w - (4 * bw + 3 * gap)) / 2.0
        for bi, val in enumerate(vals):
            bx = gx + bi * (bw + gap)
            bh = max((val / y_max_a) * pA_h, 2.5 if val == 0 else 2.5)
            by = pA_y0 + pA_h - bh
            col = "#DC2626" if val > 0.20 else colors_a[bi]
            bars_a.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
            # Value label for Proposed or violations
            if bi == 3 or val > 0.20:
                vtxt = f"{val:.3f}" if val > 0 else "0.00"
                tcol = "#DC2626" if val > 0.20 else "#0F766E"
                bars_a.append(
                    f'<text x="{bx + bw/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="9.0" font-weight="700" fill="{tcol}">{vtxt}</text>'
                )
        cx = pA_x0 + (gi + 0.5) * group_w
        l1, l2 = lbl.split("\n")
        bars_a.append(f'<text x="{cx:.1f}" y="{pA_y0 + pA_h + 18}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1E293B">{l1}</text>')
        bars_a.append(f'<text x="{cx:.1f}" y="{pA_y0 + pA_h + 32}" text-anchor="middle" font-size="9.6" fill="#64748B">{l2}</text>')

    grid_a = []
    for tick in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        yt = yA(tick)
        grid_a.append(f'<line x1="{pA_x0}" y1="{yt:.1f}" x2="{pA_x0 + pA_w}" y2="{yt:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        grid_a.append(f'<text x="{pA_x0 - 8}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{tick:.2f}</text>')

    # --- Panel B: 500-Split Stopping-Policy Comparison (ccRCC & IDC) ---
    pB_x0, pB_y0, pB_w, pB_h = 588, 92, 430, 326
    y_max_b = 3.5

    def yB(v: float) -> float:
        return pB_y0 + pB_h - (v / y_max_b) * pB_h

    # (Group label, [(val, color, risk_txt), ...])
    # Order: Adaptive Mol, Randomized Fixed B_rand, Spatial Gauge, Integer Fixed B*
    groups_b = [
        (
            "Kidney ccRCC\n(500 splits; fixed-k AUROC 0.56–0.62)",
            [
                (2.26, "#0D9488"),  # Proposed Adaptive Mol (risk 0.105)
                (2.29, "#6366F1"),  # Randomized Fixed B_rand (risk 0.124)
                (2.46, "#F59E0B"),  # Spatial Gauge (risk 0.103)
                (2.57, "#94A3B8"),  # Integer Fixed B* (risk 0.095)
            ],
        ),
        (
            "Breast IDC Int.\n(500 splits; fixed-k AUROC 0.32–0.38)",
            [
                (2.69, "#0D9488"),  # Proposed Adaptive Mol (risk 0.123)
                (2.45, "#6366F1"),  # Randomized Fixed B_rand (risk 0.131)
                (2.57, "#F59E0B"),  # Spatial Gauge (risk 0.119)
                (2.92, "#94A3B8"),  # Integer Fixed B* (risk 0.105)
            ],
        ),
    ]
    bars_b = []
    gw_b = pB_w / len(groups_b)
    bw_b = 34
    gap_b = 6
    for gi, (lbl, vals) in enumerate(groups_b):
        tot_w = len(vals) * bw_b + (len(vals) - 1) * gap_b
        gx0 = pB_x0 + gi * gw_b + (gw_b - tot_w) / 2.0
        for vi, (v, col) in enumerate(vals):
            bx = gx0 + vi * (bw_b + gap_b)
            h = (v / y_max_b) * pB_h
            by = pB_y0 + pB_h - h
            bars_b.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b}" height="{h:.1f}" rx="3" fill="{col}"/>')
            fw = "700" if vi == 0 else "600"
            tcol = "#0F766E" if vi == 0 else "#334155"
            bars_b.append(f'<text x="{bx + bw_b/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="9.6" font-weight="{fw}" fill="{tcol}">{v:.2f}</text>')
        cx = pB_x0 + (gi + 0.5) * gw_b
        l1, l2 = lbl.split("\n")
        bars_b.append(f'<text x="{cx:.1f}" y="{pB_y0 + pB_h + 18}" text-anchor="middle" font-size="10.6" font-weight="700" fill="#1E293B">{l1}</text>')
        bars_b.append(f'<text x="{cx:.1f}" y="{pB_y0 + pB_h + 32}" text-anchor="middle" font-size="9.2" fill="#64748B">{l2}</text>')

    grid_b = []
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        yt = yB(tick)
        grid_b.append(f'<line x1="{pB_x0}" y1="{yt:.1f}" x2="{pB_x0 + pB_w}" y2="{yt:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        grid_b.append(f'<text x="{pB_x0 - 8}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.6" fill="#475569">{tick:.1f}</text>')

    # --- Panel C: Multi-Seed (5-split) Ensemble Size M Ablation ---
    pC_x0, pC_y0, pC_w, pC_h = 1106, 92, 392, 326
    y_max_c = 0.40

    def yC(v: float) -> float:
        return pC_y0 + pC_h - (v / y_max_c) * pC_h

    m_vals = [1, 5, 10, 20]
    m_xs = [pC_x0 + 38 + i * 105 for i in range(4)]
    idc_risk_m = [0.104, 0.106, 0.098, 0.090]
    ccrcc_gene_m = [0.234, 0.307, 0.341, 0.322]

    grid_c = []
    for tick in (0.0, 0.10, 0.20, 0.30, 0.40):
        yt = yC(tick)
        grid_c.append(f'<line x1="{pC_x0}" y1="{yt:.1f}" x2="{pC_x0 + pC_w}" y2="{yt:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        grid_c.append(f'<text x="{pC_x0 - 8}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.8" fill="#475569">{tick:.2f}</text>')

    pts_risk = " ".join(f"{x:.1f},{yC(v):.1f}" for x, v in zip(m_xs, idc_risk_m))
    pts_gene = " ".join(f"{x:.1f},{yC(v):.1f}" for x, v in zip(m_xs, ccrcc_gene_m))

    dots_c = []
    for x, vr, vg, mv in zip(m_xs, idc_risk_m, ccrcc_gene_m, m_vals):
        dots_c.append(f'<circle cx="{x:.1f}" cy="{yC(vr):.1f}" r="5.5" fill="#EA580C" stroke="#FFFFFF" stroke-width="1.8"/>')
        dots_c.append(f'<text x="{x:.1f}" y="{yC(vr) + 17:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#C2410C">{vr:.3f}</text>')

        dots_c.append(f'<circle cx="{x:.1f}" cy="{yC(vg):.1f}" r="5.5" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.8"/>')
        dots_c.append(f'<text x="{x:.1f}" y="{yC(vg) - 11:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0F766E">{vg:.3f}</text>')

        dots_c.append(f'<text x="{x:.1f}" y="{pC_y0 + pC_h + 20}" text-anchor="middle" font-size="11.0" font-weight="700" fill="#1E293B">M = {mv}</text>')
        sub = "(det.)" if mv == 1 else ("(default)" if mv == 10 else "")
        if sub:
            dots_c.append(f'<text x="{x:.1f}" y="{pC_y0 + pC_h + 34}" text-anchor="middle" font-size="9.2" fill="#64748B">{sub}</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      text {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif; }}
      .ptitle {{ font-size: 14.5px; font-weight: 700; fill: #0F172A; }}
      .axlbl {{ font-size: 11.2px; font-weight: 700; fill: #334155; }}
    </style>
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- Card backgrounds -->
  <rect x="14" y="14" width="504" height="492" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="530" y="14" width="504" height="492" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="1046" y="14" width="500" height="492" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.3"/>

  <!-- ================= PANEL A ================= -->
  <text x="34" y="44" class="ptitle">A. Realized CRC Risk Across Real HEST-1k Tracks</text>
  <rect x="{pA_x0}" y="{pA_y0}" width="{pA_w}" height="{pA_h}" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(grid_a)}
  <!-- Target risk alpha=0.20 dashed line -->
  <line x1="{pA_x0}" y1="{yA(0.20):.1f}" x2="{pA_x0 + pA_w}" y2="{yA(0.20):.1f}" stroke="#EA580C" stroke-width="2.2" stroke-dasharray="6,4"/>
  <rect x="{pA_x0 + 8}" y="{yA(0.20) - 22:.1f}" width="116" height="18" rx="4" fill="#FFF7ED" stroke="#FDBA74" stroke-width="0.9"/>
  <text x="{pA_x0 + 66}" y="{yA(0.20) - 9.5:.1f}" text-anchor="middle" font-size="9.6" font-weight="700" fill="#C2410C">Target Risk &#945; = 0.20</text>
  {"".join(bars_a)}
  <line x1="{pA_x0}" y1="{pA_y0 + pA_h}" x2="{pA_x0 + pA_w}" y2="{pA_y0 + pA_h}" stroke="#1E293B" stroke-width="1.6"/>
  <line x1="{pA_x0}" y1="{pA_y0}" x2="{pA_x0}" y2="{pA_y0 + pA_h}" stroke="#1E293B" stroke-width="1.6"/>
  <text x="31" y="{pA_y0 + pA_h/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 31 {pA_y0 + pA_h/2:.1f})">Realized Missed-Archetype Risk</text>

  <!-- Legend A -->
  <rect x="76" y="468" width="11" height="11" rx="2" fill="#94A3B8"/>
  <text x="92" y="477.5" font-size="10.2" fill="#334155">Random</text>
  <rect x="150" y="468" width="11" height="11" rx="2" fill="#F59E0B"/>
  <text x="166" y="477.5" font-size="10.2" fill="#334155">Spatial-only</text>
  <rect x="242" y="468" width="11" height="11" rx="2" fill="#6366F1"/>
  <text x="258" y="477.5" font-size="10.2" fill="#334155">S2-omics-style</text>
  <rect x="350" y="468" width="11" height="11" rx="2" fill="#0D9488"/>
  <text x="366" y="477.5" font-size="10.2" font-weight="700" fill="#0F766E">Proposed</text>
  <rect x="428" y="468" width="11" height="11" rx="2" fill="#DC2626"/>
  <text x="444" y="477.5" font-size="10.2" fill="#B91C1C">&gt; &#945;</text>

  <!-- ================= PANEL B ================= -->
  <text x="550" y="44" class="ptitle">B. Stopping-Policy Cores (500 Re-Splits)</text>
  <rect x="{pB_x0}" y="{pB_y0}" width="{pB_w}" height="{pB_h}" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(grid_b)}
  {"".join(bars_b)}
  <line x1="{pB_x0}" y1="{pB_y0 + pB_h}" x2="{pB_x0 + pB_w}" y2="{pB_y0 + pB_h}" stroke="#1E293B" stroke-width="1.6"/>
  <line x1="{pB_x0}" y1="{pB_y0}" x2="{pB_x0}" y2="{pB_y0 + pB_h}" stroke="#1E293B" stroke-width="1.6"/>
  <text x="548" y="{pB_y0 + pB_h/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 548 {pB_y0 + pB_h/2:.1f})">Mean Cores Selected per Patient</text>

  <!-- Legend B -->
  <rect x="562" y="468" width="11" height="11" rx="2" fill="#0D9488"/>
  <text x="578" y="477.5" font-size="9.8" font-weight="700" fill="#0F766E">Adap. Mol.</text>
  <rect x="652" y="468" width="11" height="11" rx="2" fill="#6366F1"/>
  <text x="668" y="477.5" font-size="9.8" fill="#334155">Rand. Fixed B</text>
  <rect x="756" y="468" width="11" height="11" rx="2" fill="#F59E0B"/>
  <text x="772" y="477.5" font-size="9.8" fill="#334155">Spatial Gauge</text>
  <rect x="862" y="468" width="11" height="11" rx="2" fill="#94A3B8"/>
  <text x="878" y="477.5" font-size="9.8" fill="#334155">Integer Fixed B*</text>

  <!-- ================= PANEL C ================= -->
  <text x="1066" y="44" class="ptitle">C. Multi-Seed Ensemble Sensitivity (5 Splits)</text>
  <rect x="{pC_x0}" y="{pC_y0}" width="{pC_w}" height="{pC_h}" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(grid_c)}
  <line x1="{pC_x0}" y1="{yC(0.20):.1f}" x2="{pC_x0 + pC_w}" y2="{yC(0.20):.1f}" stroke="#EA580C" stroke-width="1.5" stroke-dasharray="5,4" opacity="0.65"/>
  <polyline points="{pts_risk}" fill="none" stroke="#EA580C" stroke-width="3.0" stroke-linecap="round"/>
  <polyline points="{pts_gene}" fill="none" stroke="#0D9488" stroke-width="3.0" stroke-linecap="round"/>
  {"".join(dots_c)}

  <!-- Callout badges -->
  <rect x="1120" y="102" width="194" height="22" rx="6" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1"/>
  <text x="1217" y="116.5" text-anchor="middle" font-size="9.4" font-weight="700" fill="#0F766E">ccRCC Gene r: 0.234 &#8594; 0.341</text>
  <rect x="1290" y="280" width="194" height="22" rx="6" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1"/>
  <text x="1387" y="294.5" text-anchor="middle" font-size="9.4" font-weight="700" fill="#C2410C">IDC Risk: 0.104 &#8594; 0.090</text>

  <line x1="{pC_x0}" y1="{pC_y0 + pC_h}" x2="{pC_x0 + pC_w}" y2="{pC_y0 + pC_h}" stroke="#1E293B" stroke-width="1.6"/>
  <line x1="{pC_x0}" y1="{pC_y0}" x2="{pC_x0}" y2="{pC_y0 + pC_h}" stroke="#1E293B" stroke-width="1.6"/>
  <text x="1064" y="{pC_y0 + pC_h/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 1064 {pC_y0 + pC_h/2:.1f})">Metric Value (Risk &#8595;  /  Gene r &#8593;)</text>

  <!-- Legend C -->
  <line x1="1096" y1="474" x2="1118" y2="474" stroke="#EA580C" stroke-width="3"/>
  <circle cx="1107" cy="474" r="4" fill="#EA580C"/>
  <text x="1125" y="477.5" font-size="10.2" font-weight="600" fill="#C2410C">IDC CRC Risk (&#8595;)</text>
  <line x1="1248" y1="474" x2="1270" y2="474" stroke="#0D9488" stroke-width="3"/>
  <circle cx="1259" cy="474" r="4" fill="#0D9488"/>
  <text x="1277" y="477.5" font-size="10.2" font-weight="600" fill="#0F766E">ccRCC Gene Pearson r (&#8593;)</text>
</svg>'''
    return svg


def build_fig3_svg() -> str:
    """Figure 3: (A) Stage 5 Quantitative Audit on ccRCC, (B) External Shift Detection, (C) Real Marker Genes Case Studies."""
    W, H = 1560, 520

    # --- Panel A: Stage 5 Quantitative Explainability Audit (ccRCC: Proposed vs S2-omics) ---
    pA_x0, pA_y0, pA_w, pA_h = 166, 94, 326, 332
    metrics_a = [
        ("ccRCC Diff-Gene r", 0.181, 0.100, 0.50),
        ("ccRCC Top-20 Recall", 0.055, 0.028, 0.50),
        ("ccRCC Stability (J)", 0.407, 0.338, 0.50),
        ("ccRCC Disagr.-Err r", 0.282, 0.182, 0.50),
        ("IDC Top-20 Recall", 0.077, 0.069, 0.50),
        ("IDC Stability (J)", 0.411, 0.397, 0.50),
    ]
    rows_a = []
    rh = pA_h / len(metrics_a)
    for i, (lbl, vp, vs, vmax) in enumerate(metrics_a):
        ry = pA_y0 + i * rh + 12
        w1 = max((vp / vmax) * pA_w, 3.0)
        w2 = max((vs / vmax) * pA_w, 3.0)
        rows_a.append(f'<text x="{pA_x0 - 10}" y="{ry + 16}" text-anchor="end" font-size="10.5" font-weight="600" fill="#1E293B">{lbl}</text>')
        rows_a.append(f'<rect x="{pA_x0}" y="{ry}" width="{w1:.1f}" height="13" rx="3" fill="#0D9488"/>')
        rows_a.append(f'<text x="{pA_x0 + w1 + 6:.1f}" y="{ry + 10.5}" font-size="9.6" font-weight="700" fill="#0F766E">{vp:.3f}</text>')
        rows_a.append(f'<rect x="{pA_x0}" y="{ry + 16}" width="{w2:.1f}" height="11" rx="3" fill="#818CF8"/>')
        rows_a.append(f'<text x="{pA_x0 + w2 + 6:.1f}" y="{ry + 25}" font-size="9.2" font-weight="600" fill="#4F46E5">{vs:.3f}</text>')

    grid_a = []
    for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        xt = pA_x0 + (t / 0.5) * pA_w
        grid_a.append(f'<line x1="{xt:.1f}" y1="{pA_y0}" x2="{xt:.1f}" y2="{pA_y0 + pA_h}" stroke="#E2E8F0" stroke-width="1"/>')
        grid_a.append(f'<text x="{xt:.1f}" y="{pA_y0 + pA_h + 16}" text-anchor="middle" font-size="9.5" fill="#475569">{t:.1f}</text>')

    # --- Panel B: External Cross-Platform Shift Detection (Legacy ST -> Visium) ---
    pB_x0, pB_y0, pB_w, pB_h = 588, 94, 424, 332
    y_min_b, y_max_b = -0.40, 0.80

    def yB(v: float) -> float:
        return pB_y0 + pB_h - ((v - y_min_b) / (y_max_b - y_min_b)) * pB_h

    y_zero_b = yB(0.0)
    shift_metrics = [
        ("Gene Proj.\nPearson r", 0.040, -0.033),
        ("Swap\nFaithfulness r", 0.362, -0.306),
        ("Disagreement\nvs. Error r", 0.696, 0.676),
    ]
    bars_b = []
    gw_b = pB_w / len(shift_metrics)
    bw_b = 34
    for gi, (lbl, vp, vs) in enumerate(shift_metrics):
        gx = pB_x0 + gi * gw_b + (gw_b - (2 * bw_b + 10)) / 2.0
        for bi, (val, col, tcol) in enumerate([(vp, "#0D9488", "#0F766E"), (vs, "#6366F1", "#4338CA")]):
            bx = gx + bi * (bw_b + 10)
            yv = yB(val)
            by = min(y_zero_b, yv)
            bh = max(abs(yv - y_zero_b), 2.5)
            bars_b.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_b}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            ty = by - 6 if val >= 0 else by + bh + 12
            bars_b.append(f'<text x="{bx + bw_b/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="9.8" font-weight="700" fill="{tcol}">{val:+.3f}</text>')
        cx = pB_x0 + (gi + 0.5) * gw_b
        l1, l2 = lbl.split("\n")
        bars_b.append(f'<text x="{cx:.1f}" y="{pB_y0 + pB_h + 18}" text-anchor="middle" font-size="10.6" font-weight="700" fill="#1E293B">{l1}</text>')
        bars_b.append(f'<text x="{cx:.1f}" y="{pB_y0 + pB_h + 32}" text-anchor="middle" font-size="9.6" fill="#64748B">{l2}</text>')

    grid_b = []
    for tick in (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8):
        yt = yB(tick)
        sw = "1.6" if abs(tick) < 1e-6 else "1"
        sc = "#475569" if abs(tick) < 1e-6 else "#E2E8F0"
        grid_b.append(f'<line x1="{pB_x0}" y1="{yt:.1f}" x2="{pB_x0 + pB_w}" y2="{yt:.1f}" stroke="{sc}" stroke-width="{sw}"/>')
        grid_b.append(f'<text x="{pB_x0 - 8}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{tick:+.1f}</text>')

    # --- Panel C: Real Biological Differential Marker Case Studies (H&E-Only) ---
    # Top half: Kidney ccRCC (Patient 11, Core 448 vs 425)
    # Bottom half: Breast IDC (STNet BC23287, Core 139 vs 130 & 90 vs 108)
    ccrcc_markers = [
        ("IGFBP1", +0.174, "Tumor / Hypoxia"),
        ("CTHRC1", +0.162, "Invasion / ECM"),
        ("MMP7", +0.160, "Matrix Remod."),
        ("IGKV4-1*", +0.050, "TLS / Plasma"),
        ("HLA-DRB1", -0.127, "MHC-II Immune"),
        ("HLA-C", -0.148, "MHC-I Immune"),
    ]
    idc_markers = [
        ("FASN", +0.274, "Lipogenic / HER2+"),
        ("LLGL2", +0.265, "Epithelial Pol."),
        ("SCD", +0.228, "Metabolic"),
        ("PSMD3", +0.223, "ERBB2 Amplicon"),
        ("FN1*", -0.077, "Stromal ECM"),
        ("COX6C*", -0.099, "Mito. Resp."),
    ]

    def _draw_diverging(markers, y_start: float, max_abs: float, cx_axis: float, half_w: float) -> list[str]:
        out = []
        row_step = 24
        y_end = y_start + len(markers) * row_step
        out.append(f'<line x1="{cx_axis}" y1="{y_start - 4}" x2="{cx_axis}" y2="{y_end - 4}" stroke="#475569" stroke-width="1.3"/>')
        for idx, (gene, score, tag) in enumerate(markers):
            ry = y_start + idx * row_step
            bw = (abs(score) / max_abs) * half_w
            if score >= 0:
                out.append(f'<rect x="{cx_axis}" y="{ry}" width="{bw:.1f}" height="13" rx="2.5" fill="#0D9488"/>')
                out.append(f'<text x="{cx_axis - 7}" y="{ry + 10.5}" text-anchor="end" font-size="9.8" font-weight="700" fill="#0F172A">{gene}</text>')
                out.append(f'<text x="{cx_axis + bw + 5:.1f}" y="{ry + 10.5}" font-size="8.8" font-weight="600" fill="#0F766E">{score:+.3f} ({tag})</text>')
            else:
                out.append(f'<rect x="{cx_axis - bw:.1f}" y="{ry}" width="{bw:.1f}" height="13" rx="2.5" fill="#F97316"/>')
                out.append(f'<text x="{cx_axis + 7}" y="{ry + 10.5}" text-anchor="start" font-size="9.8" font-weight="700" fill="#0F172A">{gene} <tspan font-size="8.6" font-weight="500" fill="#64748B">({tag})</tspan></text>')
                out.append(f'<text x="{cx_axis - bw - 5:.1f}" y="{ry + 10.5}" text-anchor="end" font-size="8.8" font-weight="700" fill="#C2410C">{score:+.3f}</text>')
        return out

    div_ccrcc = _draw_diverging(ccrcc_markers, y_start=114, max_abs=0.22, cx_axis=1252, half_w=120)
    div_idc = _draw_diverging(idc_markers, y_start=304, max_abs=0.32, cx_axis=1252, half_w=120)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      text {{ font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif; }}
      .ptitle {{ font-size: 14.2px; font-weight: 700; fill: #0F172A; }}
      .axlbl {{ font-size: 11.0px; font-weight: 700; fill: #334155; }}
    </style>
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <rect x="14" y="14" width="504" height="492" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="530" y="14" width="504" height="492" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.3"/>
  <rect x="1046" y="14" width="500" height="492" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.3"/>

  <!-- ================= PANEL A ================= -->
  <text x="34" y="44" class="ptitle">A. Stage 5 Quantitative Audit (Internal Tracks)</text>
  <text x="34" y="62" font-size="10.2" fill="#64748B">Exploratory Stage 5 readouts audited against held-out ST ground truth</text>
  <rect x="{pA_x0}" y="{pA_y0}" width="{pA_w}" height="{pA_h}" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(grid_a)}
  {"".join(rows_a)}
  <line x1="{pA_x0}" y1="{pA_y0}" x2="{pA_x0}" y2="{pA_y0 + pA_h}" stroke="#1E293B" stroke-width="1.6"/>
  <line x1="{pA_x0}" y1="{pA_y0 + pA_h}" x2="{pA_x0 + pA_w}" y2="{pA_y0 + pA_h}" stroke="#1E293B" stroke-width="1.6"/>
  <text x="{pA_x0 + pA_w/2:.1f}" y="458" text-anchor="middle" class="axlbl">Audit Score (higher is better &#8593;)</text>

  <rect x="132" y="476" width="12" height="10" rx="2" fill="#0D9488"/>
  <text x="149" y="484.5" font-size="10.2" font-weight="700" fill="#0F766E">Proposed (Combined Adaptive)</text>
  <rect x="330" y="476" width="12" height="10" rx="2" fill="#818CF8"/>
  <text x="347" y="484.5" font-size="10.2" fill="#4338CA">S2-omics-style</text>

  <!-- ================= PANEL B ================= -->
  <text x="550" y="44" class="ptitle">B. Cross-Platform Shift Audit (Legacy ST &#8594; Visium)</text>
  <text x="550" y="62" font-size="10.2" fill="#64748B">n = 5 external patients; comparable disagreement r (+0.696 vs. +0.676)</text>
  <rect x="{pB_x0}" y="{pB_y0}" width="{pB_w}" height="{pB_h}" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>
  {"".join(grid_b)}
  {"".join(bars_b)}
  <line x1="{pB_x0}" y1="{pB_y0}" x2="{pB_x0}" y2="{pB_y0 + pB_h}" stroke="#1E293B" stroke-width="1.6"/>
  <line x1="{pB_x0}" y1="{pB_y0 + pB_h}" x2="{pB_x0 + pB_w}" y2="{pB_y0 + pB_h}" stroke="#1E293B" stroke-width="1.6"/>
  <text x="548" y="{pB_y0 + pB_h/2:.1f}" text-anchor="middle" class="axlbl" transform="rotate(-90 548 {pB_y0 + pB_h/2:.1f})">Correlation with True ST</text>

  <rect x="650" y="476" width="12" height="10" rx="2" fill="#0D9488"/>
  <text x="667" y="484.5" font-size="10.2" font-weight="700" fill="#0F766E">Proposed</text>
  <rect x="756" y="476" width="12" height="10" rx="2" fill="#6366F1"/>
  <text x="773" y="484.5" font-size="10.2" fill="#4338CA">S2-omics-style</text>

  <!-- ================= PANEL C ================= -->
  <text x="1066" y="44" class="ptitle">C. Real H&amp;E Contrastive Markers (g&#770;<tspan dy="2" font-size="10">x</tspan><tspan dy="-2"> &#8722; g&#770;</tspan><tspan dy="2" font-size="10">z</tspan><tspan dy="-2">)</tspan></text>
  <text x="1066" y="62" font-size="10.2" fill="#64748B">Selected core x vs. nearest rejected neighbor z (zero ST input)</text>

  <!-- Sub-card C1: ccRCC -->
  <rect x="1064" y="80" width="464" height="184" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.1"/>
  <rect x="1064" y="80" width="464" height="24" rx="8" fill="#F1F5F9"/>
  <text x="1296" y="96" text-anchor="middle" font-size="10.6" font-weight="700" fill="#1E293B">Track 1 &#8212; Kidney ccRCC (Patient 11: Core 448 vs. 425; *Core 511)</text>
  {"".join(div_ccrcc)}

  <!-- Sub-card C2: Breast IDC -->
  <rect x="1064" y="274" width="464" height="184" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.1"/>
  <rect x="1064" y="274" width="464" height="24" rx="8" fill="#F1F5F9"/>
  <text x="1296" y="290" text-anchor="middle" font-size="10.6" font-weight="700" fill="#1E293B">Track 2 &#8212; Breast IDC (BC23287: Core 139 vs. 130; *Core 90)</text>
  {"".join(div_idc)}

  <rect x="1116" y="476" width="12" height="10" rx="2" fill="#0D9488"/>
  <text x="1133" y="484.5" font-size="10.0" font-weight="600" fill="#0F766E">Enriched in Selected Core x (+)</text>
  <rect x="1318" y="476" width="12" height="10" rx="2" fill="#F97316"/>
  <text x="1335" y="484.5" font-size="10.0" font-weight="600" fill="#C2410C">Higher in Rejected Neighbor z (&#8722;)</text>
</svg>'''
    return svg


def main() -> None:
    _export_svg_to_pdf(build_fig2_svg(), "fig2_results_comparison", 15.6, 5.2)
    _export_svg_to_pdf(build_fig3_svg(), "fig3_explainability_audit", 15.6, 5.2)


if __name__ == "__main__":
    main()
