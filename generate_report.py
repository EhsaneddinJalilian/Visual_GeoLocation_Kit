#!/usr/bin/env python3
"""
generate_report.py

Reads results_detailed.xlsx and results_summary.xlsx (as produced by
evaluate_pipeline.py) and builds a single self-contained HTML dashboard:
  1. summary stat cards (median/mean/threshold hits per method)
  2. cumulative accuracy curve (built from exact per-image errors, not
     fixed distance buckets -- avoids methods tying on coarse buckets)
  3. map of ground truth vs. predictions per method
  4. per-image error comparison (log scale)
  5. error spread (box plot, log scale)

Usage:
    # Option A -- command line
    python generate_report.py \
        --detailed results/results_detailed.xlsx \
        --summary results/results_summary.xlsx \
        --output report.html

    # Option B -- edit the CONFIG dict near the top of this file with your
    # paths, then just run it directly (e.g. Run/F5 in VS Code), no args
    # needed. Any CLI arg given still overrides the matching CONFIG value.

If summary is omitted (either via --summary or CONFIG["summary"] = None),
summary stats (mean/median/threshold %) are recomputed directly from the
detailed file, so this also works on a detailed-only export.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------------------
# CONFIG -- edit these and just run the script (e.g. hit Run/F5 in VS Code)
# with no command-line arguments. Command-line args, if given, always
# override these values -- see main() below.
# ---------------------------------------------------------------------------
CONFIG = {
    "detailed": "./results/results_detailed.xlsx",   # required
    "summary": "./results/results_summary.xlsx",     # optional -- set to None to recompute from detailed
    "output": "./results/report.html",
}
# ---------------------------------------------------------------------------
 
METHOD_COLORS = {
    "geoclip": "#4fd1c5",
    "streetclip": "#f6ad55",
    "gaea": "#f56565",
    "globe": "#7f9cf5",
}
TRUTH_COLOR = "#ffffff"
DEFAULT_COLOR = "#a0aec0"  # fallback for any method not in the palette above
 
LAYOUT_KW = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Mono, monospace", color="#c6cedb", size=12),
    margin=dict(t=10, r=20, b=50, l=55),
    legend=dict(orientation="h", y=-0.22, font=dict(size=11)),
)
GRID_COLOR = "#263140"
 
 
def method_color(m):
    return METHOD_COLORS.get(m, DEFAULT_COLOR)
 
 
def load_data(detailed_path, summary_path):
    detailed = pd.read_excel(detailed_path)
    required = {"image_name", "method", "gt_lat", "gt_lon", "pred_lat", "pred_lon", "error_km"}
    missing = required - set(detailed.columns)
    if missing:
        sys.exit(f"results_detailed file is missing expected columns: {missing}")
 
    # only keep rows with a real prediction + error to plot
    detailed_ok = detailed[detailed["error_km"].notna()].copy()
 
    if summary_path and Path(summary_path).exists():
        summary = pd.read_excel(summary_path)
    else:
        summary = recompute_summary(detailed_ok)
 
    return detailed_ok, summary
 
 
def recompute_summary(detailed_ok):
    rows = []
    for method, g in detailed_ok.groupby("method"):
        errs = g["error_km"]
        n = len(errs)
        rows.append({
            "method": method,
            "mean_error_km": errs.mean(),
            "median_error_km": errs.median(),
            "pct_within_25km": (errs <= 25).mean() * 100,
            "pct_within_200km": (errs <= 200).mean() * 100,
            "pct_within_750km": (errs <= 750).mean() * 100,
            "pct_within_2500km": (errs <= 2500).mean() * 100,
        })
    return pd.DataFrame(rows)
 
 
def build_cdf_figure(detailed_ok, methods):
    all_errs = detailed_ok["error_km"].values
    x_min = max(3, all_errs.min() * 0.6)
    x_max = all_errs.max() * 1.3
 
    fig = go.Figure()
    for m in methods:
        errs = sorted(detailed_ok.loc[detailed_ok["method"] == m, "error_km"].tolist())
        n = len(errs)
        if n == 0:
            continue
        xs, ys = [x_min], [0]
        for i, e in enumerate(errs):
            xs += [e, e]
            ys += [(i / n) * 100, ((i + 1) / n) * 100]
        xs.append(x_max)
        ys.append(100)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, name=m, mode="lines",
            line=dict(color=method_color(m), width=2.5, shape="hv"),
            hovertemplate=f"{m}<br>error ≤ %{{x:.0f}} km → %{{y:.0f}}% of predictions<extra></extra>",
        ))
 
    fig.update_layout(
        **LAYOUT_KW,
        yaxis=dict(title="% of predictions", range=[0, 105], gridcolor=GRID_COLOR),
        xaxis=dict(title="error ≤ x (km, log scale)", type="log", gridcolor=GRID_COLOR),
        hovermode="closest",
        height=380,
    )
    return fig
 
 
def build_map_figure(detailed_ok, methods):
    fig = go.Figure()
 
    for m in methods:
        rows = detailed_ok[detailed_ok["method"] == m]
        for _, r in rows.iterrows():
            fig.add_trace(go.Scattergeo(
                lon=[r["gt_lon"], r["pred_lon"]],
                lat=[r["gt_lat"], r["pred_lat"]],
                mode="lines",
                line=dict(color=method_color(m), width=1.2),
                opacity=0.55,
                hoverinfo="skip",
                showlegend=False,
            ))
        fig.add_trace(go.Scattergeo(
            lon=rows["pred_lon"], lat=rows["pred_lat"],
            mode="markers", name=m,
            text=[f"{m} on {row.image_name}<br>error: {row.error_km:.0f} km" for row in rows.itertuples()],
            hoverinfo="text",
            marker=dict(color=method_color(m), size=8, line=dict(width=1, color="#0f1318")),
        ))
 
    truth_pts = detailed_ok.drop_duplicates("image_name")
    fig.add_trace(go.Scattergeo(
        lon=truth_pts["gt_lon"], lat=truth_pts["gt_lat"],
        mode="markers", name="ground truth",
        text=truth_pts["image_name"],
        hoverinfo="text",
        marker=dict(color=TRUTH_COLOR, size=11, symbol="diamond", line=dict(width=1.5, color="#0f1318")),
    ))
 
    fig.update_geos(
        scope="world",
        showland=True, landcolor="#1b2430",
        showocean=True, oceancolor="#0f1318",
        showcountries=True, countrycolor="#2c3847",
        coastlinecolor="#2c3847", lakecolor="#0f1318",
        bgcolor="rgba(0,0,0,0)",
        projection_type="natural earth",
        fitbounds="locations",
    )
    fig.update_layout(**{**LAYOUT_KW, "margin": dict(t=10, r=10, b=10, l=10)}, height=560)
    return fig
 
 
def build_per_image_figure(detailed_ok, methods):
    images = list(dict.fromkeys(detailed_ok["image_name"]))  # preserve order, dedupe
    short_names = [n.replace("compressed_", "").rsplit(".", 1)[0] for n in images]
 
    fig = go.Figure()
    for m in methods:
        sub = detailed_ok[detailed_ok["method"] == m].set_index("image_name")["error_km"]
        ys = [sub.get(img) for img in images]
        fig.add_trace(go.Bar(x=short_names, y=ys, name=m, marker=dict(color=method_color(m))))
 
    fig.update_layout(
        **LAYOUT_KW,
        barmode="group",
        yaxis=dict(title="error (km, log scale)", type="log", gridcolor=GRID_COLOR),
        xaxis=dict(tickangle=-20),
        height=420,
    )
    return fig
 
 
def build_box_figure(detailed_ok, methods):
    fig = go.Figure()
    for m in methods:
        errs = detailed_ok.loc[detailed_ok["method"] == m, "error_km"]
        fig.add_trace(go.Box(
            y=errs, name=m, marker=dict(color=method_color(m)),
            boxpoints="all", jitter=0.5, pointpos=0,
        ))
    fig.update_layout(
        **LAYOUT_KW,
        yaxis=dict(title="error (km, log scale)", type="log", gridcolor=GRID_COLOR),
        showlegend=False,
        height=420,
    )
    return fig
 
 
def build_stat_cards_html(summary):
    cards = []
    for _, s in summary.iterrows():
        m = s["method"]
        cards.append(f"""
        <div class="stat-card" style="--m-color:{method_color(m)}">
          <div class="method-name">{m}</div>
          <div class="stat-line"><span>median error</span><b>{s['median_error_km']:.0f} km</b></div>
          <div class="stat-line"><span>mean error</span><b>{s['mean_error_km']:.0f} km</b></div>
          <div class="stat-line"><span>within 200 km</span><b>{s['pct_within_200km']:.0f}%</b></div>
          <div class="stat-line"><span>within 750 km</span><b>{s['pct_within_750km']:.0f}%</b></div>
        </div>""")
    return "\n".join(cards)
 
 
def build_legend_html(methods):
    chips = [
        f'<div class="legend-chip"><span class="dot" style="background:{method_color(m)}"></span>{m}</div>'
        for m in methods
    ]
    chips.append(
        f'<div class="legend-chip"><span class="dot" style="background:{TRUTH_COLOR}; '
        f'border:1px solid #555"></span>ground truth</div>'
    )
    return "\n".join(chips)
 
 
PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Geolocation Benchmark Results</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
{plotly_js}
<style>
  :root{{
    --bg: #0f1318; --panel: #161c24; --panel-border: #232b36;
    --text: #e7ecf2; --muted: #8a96a6; --accent: #d9f169;
  }}
  *{{box-sizing:border-box;}}
  body{{
    margin:0;
    background:
      radial-gradient(1200px 600px at 15% -10%, #1a2230 0%, transparent 60%),
      radial-gradient(900px 500px at 100% 0%, #17202b 0%, transparent 55%),
      var(--bg);
    color:var(--text); font-family:'IBM Plex Mono', monospace;
    padding: 40px 6vw 80px;
  }}
  header{{
    display:flex; justify-content:space-between; align-items:flex-end;
    flex-wrap:wrap; gap:20px; margin-bottom:36px;
    border-bottom:1px solid var(--panel-border); padding-bottom:24px;
  }}
  h1{{font-family:'Space Grotesk', sans-serif; font-weight:700; font-size:2.1rem; margin:0 0 6px; letter-spacing:-0.02em;}}
  .subtitle{{color:var(--muted); font-size:0.85rem; margin:0;}}
  .legend-row{{display:flex; gap:18px; flex-wrap:wrap; font-size:0.78rem;}}
  .legend-chip{{display:flex; align-items:center; gap:7px; padding:5px 12px 5px 8px; border-radius:20px; background:var(--panel); border:1px solid var(--panel-border);}}
  .dot{{width:9px; height:9px; border-radius:50%; display:inline-block;}}
  section{{margin-bottom:44px;}}
  .section-head{{display:flex; align-items:baseline; gap:12px; margin-bottom:14px;}}
  .section-num{{font-family:'Space Grotesk',sans-serif; font-size:0.75rem; color:var(--accent); letter-spacing:0.08em;}}
  h2{{font-family:'Space Grotesk', sans-serif; font-size:1.15rem; margin:0; font-weight:600;}}
  .section-desc{{color:var(--muted); font-size:0.8rem; margin:4px 0 18px; max-width:640px; line-height:1.5;}}
  .panel{{background:var(--panel); border:1px solid var(--panel-border); border-radius:14px; padding:20px 22px 12px;}}
  .stat-row{{display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap:14px; margin-bottom:20px;}}
  .stat-card{{background:var(--panel); border:1px solid var(--panel-border); border-radius:12px; padding:16px 18px; border-top:3px solid var(--m-color);}}
  .stat-card .method-name{{font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:0.95rem; text-transform:lowercase;}}
  .stat-card .stat-line{{display:flex; justify-content:space-between; font-size:0.78rem; color:var(--muted); margin-top:8px;}}
  .stat-card .stat-line b{{color:var(--text); font-weight:600;}}
  footer{{color:var(--muted); font-size:0.72rem; margin-top:60px; border-top:1px solid var(--panel-border); padding-top:18px; line-height:1.6;}}
</style>
</head>
<body>
 
<header>
  <div>
    <h1>Geolocation Benchmark</h1>
    <p class="subtitle">Predicted vs. ground-truth coordinates &mdash; {n_methods} methods, {n_images} test images</p>
  </div>
  <div class="legend-row">{legend_html}</div>
</header>
 
<section>
  <div class="section-head"><span class="section-num">01</span><h2>Summary</h2></div>
  <p class="section-desc">Mean error is easily skewed by a single bad outlier &mdash; median and threshold accuracy tell you more about typical performance.</p>
  <div class="stat-row">{stat_cards_html}</div>
</section>
 
<section>
  <div class="section-head"><span class="section-num">02</span><h2>Accuracy at distance thresholds</h2></div>
  <p class="section-desc">Cumulative share of predictions within any given radius, built from exact per-image errors rather than a few fixed buckets &mdash; avoids methods tying just because they all clear the same bucket edge. Log x-axis; further right/lower is worse.</p>
  <div class="panel">{cdf_html}</div>
</section>
 
<section>
  <div class="section-head"><span class="section-num">03</span><h2>Where methods point</h2></div>
  <p class="section-desc">White diamonds are ground truth. Lines run from truth to each method's guess &mdash; longer lines mean bigger misses. Zoom / pan / click legend items to isolate a method.</p>
  <div class="panel">{map_html}</div>
</section>
 
<section>
  <div class="section-head"><span class="section-num">04</span><h2>Error by image</h2></div>
  <p class="section-desc">Same images, every method side by side. Log scale.</p>
  <div class="panel">{per_image_html}</div>
</section>
 
<section>
  <div class="section-head"><span class="section-num">05</span><h2>Error spread</h2></div>
  <p class="section-desc">Distribution of errors per method, log scale, all points shown.</p>
  <div class="panel">{box_html}</div>
</section>
 
<footer>
  Generated by generate_report.py from {detailed_name}{summary_note} &middot;
  {n_images} images &middot; distances in km
</footer>
 
</body>
</html>
"""
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detailed", default=None, help="Path to results_detailed.xlsx (falls back to CONFIG['detailed'] if omitted)")
    ap.add_argument("--summary", default=None, help="Path to results_summary.xlsx (falls back to CONFIG['summary']; omit/None to recompute from detailed)")
    ap.add_argument("--output", default=None, help="Output HTML file path (falls back to CONFIG['output'])")
    args = ap.parse_args()
 
    # command-line args win if given; otherwise fall back to CONFIG above
    detailed_path = args.detailed or CONFIG["detailed"]
    summary_path = args.summary or CONFIG["summary"]
    output_path = args.output or CONFIG["output"]
 
    if not detailed_path:
        sys.exit("No detailed results file given -- pass --detailed or set CONFIG['detailed'] at the top of this script.")
    if not Path(detailed_path).exists():
        sys.exit(f"Detailed results file not found: {detailed_path}")
 
    detailed_ok, summary = load_data(detailed_path, summary_path)
    methods = list(dict.fromkeys(detailed_ok["method"]))  # preserve first-seen order
    n_images = detailed_ok["image_name"].nunique()
 
    cdf_fig = build_cdf_figure(detailed_ok, methods)
    map_fig = build_map_figure(detailed_ok, methods)
    per_image_fig = build_per_image_figure(detailed_ok, methods)
    box_fig = build_box_figure(detailed_ok, methods)
 
    # Embed plotly.js directly in the file instead of loading it from a CDN,
    # so the report has zero external network dependencies -- opens fine
    # offline, behind a firewall, off a USB stick, wherever. It's only
    # embedded once (on the first chart, ~4.5MB of inline JS); every later
    # chart reuses that same global Plotly object.
    first_chart = True

    def render(fig):
        nonlocal first_chart
        # pio.to_html defaults the chart div to height:100% of its parent,
        # which collapses to zero since the .panel wrapper has no fixed
        # height of its own -- pass the figure's own layout.height as an
        # explicit pixel value so the div actually has something to render at.
        px_height = fig.layout.height or 420
        html_out = pio.to_html(
            fig, full_html=False,
            include_plotlyjs=("inline" if first_chart else False),
            config={"displayModeBar": False, "responsive": True},
            default_width="100%", default_height=f"{px_height}px",
        )
        first_chart = False
        return html_out
 
    html = PAGE_TEMPLATE.format(
        plotly_js="",
        n_methods=len(methods),
        n_images=n_images,
        legend_html=build_legend_html(methods),
        stat_cards_html=build_stat_cards_html(summary),
        cdf_html=render(cdf_fig),
        map_html=render(map_fig),
        per_image_html=render(per_image_fig),
        box_html=render(box_fig),
        detailed_name=Path(detailed_path).name,
        summary_note=(f" / {Path(summary_path).name}" if summary_path else " (summary recomputed from detailed)"),
    )
 
    Path(output_path).write_text(html, encoding="utf-8")
    print(f"Wrote {output_path} ({len(methods)} methods, {n_images} images)")
 
 
if __name__ == "__main__":
    main()