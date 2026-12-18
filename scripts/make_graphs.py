"""Build interactive 3D graphs of the ratings into results/graphs/.

Usage:  python scripts/make_graphs.py   (run scripts/run_ratings.py first)
Open results/graphs/index.html in a browser. Drag to rotate, scroll to zoom.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1rating import formulas as fx  # noqa: E402

RES = ROOT / "results"
OUT = RES / "graphs"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Diverging around 0.5 (as expected): orange below, gray at par, blue above.
DIVERGING = [[0, "#c4501a"], [0.25, "#f6a77a"], [0.5, "#d4d4d4"], [0.75, "#6aabf1"], [1, "#1757ac"]]


def axis(title, **kw):
    return dict(title=dict(text=title, font=dict(color=MUTED, size=12)), gridcolor=GRID,
                zerolinecolor=GRID, backgroundcolor="#ffffff", tickfont=dict(color=MUTED, size=11), **kw)


def layout(title, subtitle, x, y, z):
    return go.Layout(
        title=dict(text=f"{title}<br><sup style='color:{MUTED}'>{subtitle}</sup>",
                   font=dict(color=TEXT, size=18), x=0.02),
        paper_bgcolor="#ffffff", font=dict(family="system-ui, sans-serif", color=TEXT),
        scene=dict(xaxis=axis(x), yaxis=axis(y), zaxis=axis(z)),
        margin=dict(l=0, r=0, t=80, b=0), height=640,
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=GRID, font=dict(color=TEXT)),
    )


def season_cloud(s: pd.DataFrame, label: str) -> go.Figure:
    hover = ("<b>%{customdata[0]}</b> %{x}<br>%{customdata[1]}<br>"
             "Car strength %{y:.2f}<br>Rating %{z:.3f}<br>Avg finish %{customdata[2]:.1f}<extra></extra>")
    fig = go.Figure(go.Scatter3d(
        x=s.year, y=s.K, z=s.D, mode="markers",
        customdata=np.stack([s.name, s.constructorId, s.avg_finish], axis=1),
        hovertemplate=hover,
        marker=dict(size=4, color=s.D, colorscale=DIVERGING, cmin=0, cmid=0.5, cmax=1,
                    line=dict(width=0), opacity=0.85,
                    colorbar=dict(title=dict(text="Rating", font=dict(color=MUTED)), thickness=12,
                                  tickvals=[0, 0.25, 0.5, 0.75, 1],
                                  ticktext=["0", "0.25", "0.5 par", "0.75", "1"])),
    ))
    fig.update_layout(layout(f"Every rated season, 1950 to 2026 ({label})",
                             "Each dot is one driver season. Blue beat the car's expectation, orange fell short.",
                             "Season", "Car strength K", "Rating D"))
    fig.update_scenes(yaxis_range=[0, 1], zaxis_range=[0, 1])
    return fig


def formula_surface() -> go.Figure:
    g, etop = 20, 2.3
    k = np.linspace(0, 1, 61)
    sp = np.linspace(0, 1, 61)
    z = np.empty((len(sp), len(k)))
    for j, kk in enumerate(k):
        f = fx.floor(kk)
        se = fx.expected_score(fx.expected_position(etop, g, kk), g)
        gm = fx.gamma(f, se)
        z[:, j] = [fx.rating(v, f, gm) for v in sp]
    fig = go.Figure(go.Surface(
        x=k, y=sp, z=z, colorscale=[[i / 6, c] for i, c in enumerate(BLUES)], cmin=0, cmax=1,
        contours=dict(z=dict(show=True, start=0.1, end=0.9, size=0.1, color="#ffffff", width=2)),
        colorbar=dict(title=dict(text="Rating", font=dict(color=MUTED)), thickness=12),
        hovertemplate="Car strength %{x:.2f}<br>Performance s %{y:.2f}<br>Rating %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(layout("How the original formula turns performance into a rating",
                             f"Rating for every car strength and performance score (G = {g}, E_top = {etop}). "
                             "Contour lines every 0.1; 0.5 means exactly as expected.",
                             "Car strength K", "Performance s", "Rating D"))
    fig.update_scenes(camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)))
    return fig


def career_paths(s: pd.DataFrame, c: pd.DataFrame) -> go.Figure:
    top = c[c.seasons >= 5].head(len(SERIES))
    fig = go.Figure()
    for i, (did, name) in enumerate(zip(top.driverId, top.name)):
        d = s[s.driverId == did].sort_values("year")
        fig.add_trace(go.Scatter3d(
            x=d.year, y=[i] * len(d), z=d.D, mode="lines+markers", name=name,
            line=dict(color=SERIES[i], width=4), marker=dict(size=4, color=SERIES[i]),
            customdata=d.constructorId,
            hovertemplate=f"<b>{name}</b> %{{x}}<br>%{{customdata}}<br>Rating %{{z:.3f}}<extra></extra>",
        ))
    fig.update_layout(layout("Season by season, top careers (improved model)",
                             "The 8 highest scoring careers with at least 5 rated seasons.",
                             "Season", "", "Rating D"))
    fig.update_scenes(yaxis=dict(tickvals=list(range(len(top))), ticktext=list(top.name)),
                      zaxis_range=[0, 1], camera=dict(eye=dict(x=0.35, y=-2.1, z=0.7)),
                      aspectratio=dict(x=1.6, y=1, z=0.7))
    fig.update_layout(legend=dict(font=dict(color=TEXT), orientation="h", y=-0.02))
    return fig


def main() -> None:
    s = pd.read_csv(RES / "improved" / "season_ratings.csv")
    c = pd.read_csv(RES / "improved" / "career_ratings.csv")
    b = pd.read_csv(RES / "baseline" / "season_ratings.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    figs = {
        "season_cloud": season_cloud(s, "improved model"),
        "career_paths": career_paths(s, c),
        "season_cloud_baseline": season_cloud(b, "original method"),
        "formula_surface": formula_surface(),
    }
    parts = []
    for name, fig in figs.items():
        fig.write_html(OUT / f"{name}.html", include_plotlyjs=PLOTLY_JS)
        parts.append(fig.to_html(full_html=False, include_plotlyjs=False, div_id=name))
    (OUT / "index.html").write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>F1 driver ratings in 3D</title>"
        f"<script src='{PLOTLY_JS}'></script>"
        "<style>body{margin:0 auto;max-width:1100px;padding:24px;background:#fff;color:#191919;"
        "font-family:system-ui,sans-serif}h1{font-size:24px;margin:0 0 4px}p{color:#666;margin:0 0 16px}"
        "section{margin-bottom:32px}</style></head><body>"
        "<h1>Who is the best F1 driver? In 3D</h1>"
        "<p>Drag to rotate, scroll to zoom, hover for details. Main charts use the improved model; the last two show the original method. Data: results/improved and results/baseline.</p>"
        + "".join(f"<section>{p}</section>" for p in parts) + "</body></html>",
        encoding="utf-8",
    )
    print(f"Wrote {len(figs)} graphs and index.html to {OUT}")


if __name__ == "__main__":
    main()
