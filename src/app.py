"""
Streamlit dashboard (retro pink pixel / wireframe aesthetic): BAM communique tone vs market reaction.

Run from the project root:   python -m streamlit run src/app.py      (or wherever you put this file)

It only READS the CSVs your pipeline already produced (no scraping, no models):
  data/processed/{scores,decisions_clean,market,documents_clean}.csv
  outputs/{event_cars,event_summary}.csv

What you learn here: caching, layout (tabs/columns), interactive charts with Altair,
injecting CSS/HTML into Streamlit, and generating SVG from Python (the pixel hearts and the mesh).
Keep the app a thin layer on top of the pipeline: logic stays in the pipeline.
"""
import math
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

st.set_page_config(page_title="BAM TONE", page_icon="♥", layout="wide")

# ------------------------------------------------------------------ palette
PINK, HOT, SOFT, INK = "#ff6fb5", "#ff4d9d", "#ff9fd0", "#ffd6ec"
LILAC, CYAN, MUTED = "#c8b6e2", "#7ff0ff", "#8d5c80"


# ------------------------------------------------------------------ aesthetic helpers
def html(block):
    """Send HTML to Streamlit. Markdown breaks on blank lines / indentation, so we strip both."""
    st.markdown("\n".join(l.strip() for l in block.strip().splitlines() if l.strip()), unsafe_allow_html=True)


HEART = ["0110110", "1111111", "1111111", "0111110", "0011100", "0001000"]  # 7x6 pixel-art heart


def heart_svg(px=3, color=SOFT, cls="heart"):
    rects = "".join(
        f'<rect x="{x * px}" y="{y * px}" width="{px}" height="{px}"/>'
        for y, row in enumerate(HEART) for x, c in enumerate(row) if c == "1"
    )
    return (f'<svg class="{cls}" width="{7 * px}" height="{6 * px}" viewBox="0 0 {7 * px} {6 * px}" '
            f'fill="{color}" shape-rendering="crispEdges">{rects}</svg>')


def mesh_svg(w=1000, h=230, nx=34, ny=13):
    """Wireframe 'hills': a grid of points lifted by sines, projected with a fake perspective."""
    def height(u, v):
        return 34 * math.sin(u * 2.6 + 0.8) * math.cos(v * 3.2) + 20 * math.sin(u * 5.5 - v * 4.0) + 14 * math.cos(u * 1.3 + v * 2.0)

    def project(u, v):                       # u in [-1,1] across, v in [0,1] from far to near
        scale = 0.30 + 0.70 * v
        return w / 2 + u * w * 0.60 * scale, h * (0.18 + 0.78 * v ** 1.35) - height(u, v) * scale

    lines = []
    for j in range(ny):                       # horizontal rings: nearer = brighter
        v = j / (ny - 1)
        pts = " ".join("%.1f,%.1f" % project(-1 + 2 * i / (nx - 1), v) for i in range(nx))
        lines.append(f'<polyline points="{pts}" stroke-opacity="{0.25 + 0.65 * v:.2f}"/>')
    m = ny * 2
    for i in range(nx):                       # lines going into the distance
        u = -1 + 2 * i / (nx - 1)
        pts = " ".join("%.1f,%.1f" % project(u, k / (m - 1)) for k in range(m))
        lines.append(f'<polyline points="{pts}" stroke-opacity="0.45"/>')
    return (f'<svg class="mesh" viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid slice" fill="none" '
            f'stroke="{PINK}" stroke-width="1">{"".join(lines)}</svg>')


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');
:root { --pink:#ff6fb5; --hot:#ff4d9d; --soft:#ff9fd0; --ink:#ffd6ec; --bg:#1a0e19; --panel:#2a1527; }

/* ---- page background: plum + stars, with scanlines/grain and a drifting perspective grid on top ---- */
.stApp { isolation:isolate; font-family:'VT323',monospace; font-size:20px; color:var(--ink);
  background-color:var(--bg);
  background-image:
    radial-gradient(1.5px 1.5px at 12% 18%, #fff 50%, transparent 51%),
    radial-gradient(1px 1px at 27% 62%, #ffd6ec 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 41% 9%, #fff 50%, transparent 51%),
    radial-gradient(1px 1px at 58% 33%, #ffd6ec 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 73% 14%, #fff 50%, transparent 51%),
    radial-gradient(1px 1px at 86% 47%, #ffd6ec 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 93% 8%, #fff 50%, transparent 51%),
    radial-gradient(1px 1px at 6% 71%, #ffd6ec 50%, transparent 51%),
    radial-gradient(1px 1px at 64% 78%, #fff 50%, transparent 51%),
    radial-gradient(ellipse at 50% 0%, rgba(255,111,181,.18), transparent 55%);
  background-attachment:fixed; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"], .stApp > header { background:transparent !important; }
#MainMenu, footer, [data-testid="stDecoration"] { visibility:hidden; }
[data-testid="stAppDeployButton"] { display:none; }
.block-container { padding-top:1.4rem; max-width:1180px; }
.stApp::before { content:""; position:fixed; inset:0; z-index:-1; pointer-events:none; opacity:.4; mix-blend-mode:overlay;
  background-image: repeating-linear-gradient(0deg, rgba(0,0,0,.28) 0, rgba(0,0,0,.28) 1px, transparent 1px, transparent 3px),
  url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)' opacity='.55'/></svg>"); }
.stApp::after { content:""; position:fixed; left:-30%; right:-30%; bottom:-8vh; height:46vh; z-index:-1; pointer-events:none; opacity:.30;
  background-image: linear-gradient(rgba(255,111,181,.9) 1px, transparent 1px), linear-gradient(90deg, rgba(255,111,181,.9) 1px, transparent 1px);
  background-size:56px 56px; transform:perspective(420px) rotateX(58deg); transform-origin:50% 100%;
  -webkit-mask-image:linear-gradient(to top, #000 10%, transparent 90%); mask-image:linear-gradient(to top, #000 10%, transparent 90%);
  animation:drift 6s linear infinite; }
@keyframes drift { to { background-position: 0 56px, 0 0; } }
@media (prefers-reduced-motion: reduce) { .stApp::after { animation:none; } }

/* ---- HUD + hero ---- */
.hud { display:flex; justify-content:space-between; align-items:center; font-family:'Press Start 2P',monospace; font-size:10px; color:var(--soft); letter-spacing:1px; }
.hud-l, .hud-r { display:flex; align-items:center; gap:10px; }
.hud svg { filter:drop-shadow(0 0 4px var(--pink)); }
.battery { display:inline-flex; gap:2px; border:2px solid var(--soft); padding:2px; }
.battery i { width:6px; height:9px; background:var(--soft); display:block; }
.battery i.off { background:transparent; }
.hero { text-align:center; padding:26px 0 0; }
.hero .hello { font-family:'Press Start 2P',monospace; font-size:clamp(12px,2.2vw,20px); color:#ffb3dc; letter-spacing:3px; margin-bottom:20px; text-shadow:0 0 12px var(--pink), 2px 2px 0 #7a2a5c; }
.hero h1.title { font-family:'Press Start 2P',monospace !important; font-size:clamp(30px,8vw,82px) !important; line-height:1.15 !important; margin:0 !important; padding:0 !important;
  color:#ffc9e6; letter-spacing:2px; font-weight:400 !important;
  text-shadow:1px 1px 0 #d6509a, 2px 2px 0 #d6509a, 3px 3px 0 #b83280, 4px 4px 0 #b83280, 5px 5px 0 #8f2563, 0 0 28px rgba(255,111,181,.85); }
.t-heart { width:.8em; height:auto; vertical-align:-.02em; filter:drop-shadow(3px 3px 0 #b83280) drop-shadow(0 0 14px rgba(255,111,181,.9)); }
.hero .sparkles { color:var(--pink); font-size:34px; letter-spacing:34px; padding-left:34px; margin:22px 0 4px; text-shadow:0 0 14px var(--pink); }
.hero .sub { font-family:'VT323',monospace !important; font-size:28px; color:var(--ink); opacity:.92; }
.mesh { width:100%; height:auto; display:block; margin:-4px 0 6px; filter:drop-shadow(0 0 6px rgba(255,111,181,.55));
  -webkit-mask-image:linear-gradient(to bottom, transparent 0%, #000 50%); mask-image:linear-gradient(to bottom, transparent 0%, #000 50%); }

/* ---- headings, labels, captions ---- */
h2, h3 { font-family:'Press Start 2P',monospace !important; font-size:13px !important; letter-spacing:1px; line-height:1.6 !important; color:var(--soft) !important; text-shadow:0 0 10px rgba(255,111,181,.6); font-weight:400 !important; }
[data-testid="stWidgetLabel"] p { font-family:'Press Start 2P',monospace !important; font-size:10px !important; color:var(--soft) !important; letter-spacing:1px; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-family:'VT323',monospace !important; font-size:21px !important; line-height:1.3 !important; color:#f0b8d6 !important; opacity:1 !important; }
.stMarkdown p, .stMarkdown li { font-family:'VT323',monospace; font-size:21px; }

/* ---- tabs = pixel buttons ---- */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] { gap:12px; border-bottom:none; flex-wrap:wrap; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"], .stTabs .react-aria-SelectionIndicator { display:none !important; }
.stTabs [data-baseweb="tab"], .stTabs [role="tab"] { font-family:'Press Start 2P',monospace; font-size:10px; text-transform:uppercase; letter-spacing:1px; color:var(--ink);
  height:auto; padding:13px 16px; background:rgba(255,111,181,.14); border:2px solid var(--soft); box-shadow:inset 0 0 0 2px rgba(255,111,181,.45), 0 0 14px rgba(255,111,181,.35);
  clip-path:polygon(0 4px,4px 4px,4px 0,calc(100% - 4px) 0,calc(100% - 4px) 4px,100% 4px,100% calc(100% - 4px),calc(100% - 4px) calc(100% - 4px),calc(100% - 4px) 100%,4px 100%,4px calc(100% - 4px),0 calc(100% - 4px)); }
.stTabs [data-baseweb="tab"] p, .stTabs [role="tab"] p { font-family:'Press Start 2P',monospace !important; font-size:10px !important; }
.stTabs [role="tablist"]::after { background:repeating-linear-gradient(90deg, rgba(255,111,181,.6) 0 6px, transparent 6px 12px) !important; height:2px !important; }
.stTabs [aria-selected="true"] { background:var(--pink); color:#2a1527; text-shadow:none; box-shadow:inset 0 0 0 2px #ffc9e6, 0 0 22px rgba(255,111,181,.8); }

/* ---- metric cards ---- */
[data-testid="stMetric"] { background:rgba(255,111,181,.08); border:2px solid rgba(255,111,181,.7); padding:14px 16px;
  clip-path:polygon(0 4px,4px 4px,4px 0,calc(100% - 4px) 0,calc(100% - 4px) 4px,100% 4px,100% calc(100% - 4px),calc(100% - 4px) calc(100% - 4px),calc(100% - 4px) 100%,4px 100%,4px calc(100% - 4px),0 calc(100% - 4px)); }
[data-testid="stMetricLabel"] p { font-family:'Press Start 2P',monospace !important; font-size:9px !important; color:var(--soft) !important; letter-spacing:1px; }
[data-testid="stMetricValue"] { font-family:'VT323',monospace !important; font-size:44px !important; color:#fff !important; text-shadow:0 0 12px var(--pink); }
[data-testid="stMetricDelta"] { font-family:'VT323',monospace !important; font-size:20px !important; color:var(--soft) !important; }

/* ---- inputs, sidebar, tables, alerts ---- */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .react-aria-ComboBox [role="group"], [data-testid="stSelectbox"] [role="group"], [data-testid="stTextInput"] [role="group"], .stTextInput input { background:rgba(255,111,181,.08) !important; border:2px solid var(--pink) !important; border-radius:0 !important; font-family:'VT323',monospace !important; font-size:21px !important; color:var(--ink) !important; }
[data-testid="stSidebar"] { background:rgba(34,18,31,.94) !important; border-right:2px solid var(--pink); }
[data-testid="stDataFrame"] { border:2px solid rgba(255,111,181,.7); }
[data-testid="stAlert"] { border:2px solid var(--pink); border-radius:0; background:rgba(255,111,181,.10); }
[data-testid="stAlert"] p { font-family:'VT323',monospace; font-size:20px; }
</style>
"""
html(CSS)


def themed(chart):
    """Apply the pink-on-plum look to an Altair chart (call on the final, top-level chart)."""
    return (chart.configure(background="rgba(0,0,0,0)")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK, titleColor=PINK, gridColor=PINK, gridOpacity=0.15, domainColor=PINK,
                            tickColor=PINK, labelFont="VT323", titleFont="VT323", labelFontSize=15, titleFontSize=16)
            .configure_legend(labelColor=INK, titleColor=PINK, labelFont="VT323", titleFont="VT323",
                              labelFontSize=15, titleFontSize=15))


# ------------------------------------------------------------------ data
def find_root():
    """Walk up from this file until we find the folder that contains data/."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data").exists():
            return parent
    return here.parent


ROOT = find_root()
PROC, OUT = ROOT / "data" / "processed", ROOT / "outputs"


@st.cache_data
def load_csv(path, **kwargs):
    p = Path(path)
    return pd.read_csv(p, **kwargs) if p.exists() else None


scores = load_csv(str(PROC / "scores.csv"), parse_dates=["date"])
decisions = load_csv(str(PROC / "decisions_clean.csv"), parse_dates=["date"])
market = load_csv(str(PROC / "market.csv"), index_col=0, parse_dates=True)
docs = load_csv(str(PROC / "documents_clean.csv"), parse_dates=["date"])
cars = load_csv(str(OUT / "event_cars.csv"), parse_dates=["date", "event_day"])
summary = load_csv(str(OUT / "event_summary.csv"))

if scores is None or decisions is None:
    st.error("Missing data. Run the pipeline first: clean, then scoring (and market + event_study for the other tabs).")
    st.stop()

# One row per meeting: communique scores + the rate decision taken that day
comm = scores[scores["type"] == "communique"].sort_values("date")
meet = pd.merge_asof(
    comm, decisions[["date", "taux_avant", "taux_apres", "delta_bps", "sens"]],
    on="date", direction="nearest", tolerance=pd.Timedelta(days=3),
)
score_cols = [c for c in meet.columns if c.startswith("score_")]

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Settings")
score_col = st.sidebar.selectbox("Tone score", score_cols, help="score_lex = lexicon; score_zs / score_fb need `--models`")
st.sidebar.caption("Score > 0 = hawkish (tightening bias), < 0 = dovish (easing bias).")

# ------------------------------------------------------------------ hero
last = meet["date"].max().date() if len(meet) else "n/a"
html(f"""
<div class="hud">
<div class="hud-l">{heart_svg(3)}{heart_svg(3)}{heart_svg(3)}<span>{len(meet)} MEETINGS</span></div>
<div class="hud-r"><span>DATA TO {last}</span><span class="battery"><i></i><i></i><i></i><i class="off"></i></span></div>
</div>
<div class="hero">
<div class="hello">&#10022; HAWKISH OR DOVISH? &#10022;</div>
<h1 class="title">BAM T{heart_svg(7, "#ffc9e6", "t-heart")}NE</h1>
<div class="sparkles">&#10022; &#10023; &#10022;</div>
<div class="sub">Does the central bank's tone move the market?</div>
{mesh_svg()}
</div>
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Meetings", len(meet))
for col, label in zip((c2, c3, c4), ("hausse", "stable", "baisse")):
    col.metric({"hausse": "Hikes", "stable": "Holds", "baisse": "Cuts"}[label], int((meet["sens"] == label).sum()))

tab1, tab2, tab3, tab4 = st.tabs(["Tone timeline", "Market reaction", "Event study", "Search the texts"])

# ------------------------------------------------------------------ tab 1
with tab1:
    colors = alt.Scale(domain=["hausse", "stable", "baisse"], range=[HOT, LILAC, CYAN])
    base = alt.Chart(meet).encode(x=alt.X("date:T", title="Meeting"))
    line = base.mark_line(color=MUTED).encode(y=alt.Y(f"{score_col}:Q", title="Tone (> 0 hawkish)"))
    pts = base.mark_circle(size=130, opacity=1).encode(
        y=f"{score_col}:Q",
        color=alt.Color("sens:N", scale=colors, title="Decision"),
        tooltip=["date:T", "title:N", alt.Tooltip(f"{score_col}:Q", format=".2f"), "sens:N", "taux_apres:Q"],
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color=INK, opacity=0.6).encode(y="y:Q")
    st.altair_chart(themed((line + pts + zero).properties(height=320)), width="stretch", theme=None)

    left, right = st.columns(2)
    with left:
        st.subheader("Policy rate")
        rate = decisions.sort_values("date")
        st.altair_chart(
            themed(alt.Chart(rate).mark_line(interpolate="step-after", point=alt.OverlayMarkDef(color=SOFT), color=PINK).encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("taux_apres:Q", title="%", scale=alt.Scale(zero=False)),
                tooltip=["date:T", "taux_avant:Q", "taux_apres:Q"],
            ).properties(height=250)),
            width="stretch", theme=None,
        )
    with right:
        st.subheader("Does the score track the decision?")
        grp = meet.groupby("sens")[score_col].agg(["mean", "count"]).round(2)
        st.dataframe(grp, width="stretch")
        ok = meet.dropna(subset=[score_col, "delta_bps"])
        if len(ok) >= 4 and ok["delta_bps"].nunique() > 1:
            rho, p = stats.spearmanr(ok[score_col], ok["delta_bps"])
            st.metric("Spearman(score, rate change)", f"{rho:.2f}", help=f"p-value = {p:.3f}")
        st.caption("Most meetings are holds, so ties are frequent: read the group means, not only the p-value.")


# ------------------------------------------------------------------ tab 2
def car_path(returns, event_date, est=(-120, -11), rng=(-10, 10)):
    """Abnormal returns around an event (constant-mean model), cumulated from day rng[0]."""
    r = returns.dropna()
    pos = r.index.searchsorted(pd.Timestamp(event_date))
    if pos >= len(r) or pos + est[0] < 0 or pos + rng[0] < 0 or pos + rng[1] >= len(r):
        return None
    est_r = r.iloc[pos + est[0]: pos + est[1] + 1]
    mu, sigma = est_r.mean(), est_r.std(ddof=1)
    w = r.iloc[pos + rng[0]: pos + rng[1] + 1]
    out = pd.DataFrame({"day": range(rng[0], rng[1] + 1), "date": w.index, "ar": (w - mu).values})
    out["car_pct"] = out["ar"].cumsum() * 100
    out["band_pct"] = 1.96 * sigma * np.sqrt(np.arange(1, len(out) + 1)) * 100
    return out


with tab2:
    if market is None:
        st.info("Run `market` (needs data/masi.csv) to see this tab.")
    else:
        dates = list(meet["date"].dt.date.sort_values(ascending=False))
        a, b = st.columns([2, 1])
        chosen = a.selectbox("Meeting", dates)
        series = b.radio("Series", ["r_masi", "r_eurmad"], horizontal=True,
                         format_func=lambda s: "MASI" if s == "r_masi" else "EUR/MAD")
        row = meet[meet["date"].dt.date == chosen].iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Decision", str(row["sens"]))
        m2.metric("Policy rate", f"{row['taux_apres']}%", help=f"Before the meeting: {row['taux_avant']}%")
        m3.metric("Tone score", f"{row[score_col]:.2f}")
        m4.metric("Change (bp)", f"{row['delta_bps']:.0f}")

        path = car_path(market[series], row["date"])
        if path is None:
            st.warning("Not enough market data around this meeting (needs 120 trading days before).")
        else:
            band = alt.Chart(path).mark_area(opacity=0.18, color=PINK).encode(x="day:Q", y="band_pct:Q", y2=alt.Y2(datum=0))
            band_neg = alt.Chart(path.assign(neg=-path["band_pct"])).mark_area(opacity=0.18, color=PINK).encode(
                x="day:Q", y="neg:Q", y2=alt.Y2(datum=0))
            cum = alt.Chart(path).mark_line(point=alt.OverlayMarkDef(color=SOFT), color=HOT).encode(
                x=alt.X("day:Q", title="Trading days from the meeting"),
                y=alt.Y("car_pct:Q", title="Cumulative abnormal return (%)"),
                tooltip=["day:Q", "date:T", alt.Tooltip("ar:Q", format=".4f"), alt.Tooltip("car_pct:Q", format=".2f")],
            )
            vline = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color=INK).encode(x="x:Q")
            st.altair_chart(themed((band + band_neg + cum + vline).properties(height=320)), width="stretch", theme=None)
            st.caption("Shaded = 95% band expected from normal volatility. A reaction only counts if the line leaves the band.")

        st.subheader("MASI with meeting dates")
        px = market.rename_axis("date").reset_index().dropna(subset=["masi"])
        price = alt.Chart(px).mark_line(color=SOFT).encode(x="date:T", y=alt.Y("masi:Q", scale=alt.Scale(zero=False)))
        rules = alt.Chart(meet).mark_rule(opacity=0.5, color=HOT).encode(x="date:T", tooltip=["date:T", "sens:N"])
        st.altair_chart(themed((price + rules).properties(height=250)), width="stretch", theme=None)

# ------------------------------------------------------------------ tab 3
with tab3:
    if summary is None or cars is None:
        st.info("Run the event study to see this tab.")
    else:
        st.subheader("Average abnormal reaction (H0: mean CAR = 0)")
        st.dataframe(summary.round(4), width="stretch", hide_index=True)

        x_cols = [c for c in cars.columns if c.startswith("score_")]
        f1, f2, f3 = st.columns(3)
        ser = f1.selectbox("Series", sorted(cars["series"].unique()))
        win = f2.selectbox("Window", sorted(cars["window"].unique()))
        xcol = f3.selectbox("Explanatory variable", x_cols) if x_cols else None
        sub = cars[(cars["series"] == ser) & (cars["window"] == win)].copy()
        sub["car_pct"] = sub["car"] * 100

        n = sub["car"].notna().sum()
        if n >= 3:
            se = sub["car"].std(ddof=1) / np.sqrt(n)
            k1, k2, k3 = st.columns(3)
            k1.metric("Events", int(n))
            k2.metric("Mean CAR", f"{sub['car'].mean() * 100:.2f}%")
            k3.metric("Min. effect", f"{2.8 * se * 100:.2f}%",
                      help="Smallest detectable average effect: about 2.8 standard errors (80% power, 5% level). Smaller true effects are invisible with this sample.")

        if xcol and n >= 3:
            sc = alt.Chart(sub.dropna(subset=[xcol, "car_pct"])).mark_circle(size=100, color=HOT, opacity=1).encode(
                x=alt.X(f"{xcol}:Q", title=xcol), y=alt.Y("car_pct:Q", title=f"{win} (%)"),
                tooltip=["date:T", alt.Tooltip("car_pct:Q", format=".2f"), alt.Tooltip(f"{xcol}:Q", format=".2f")],
            )
            fit = sc.transform_regression(xcol, "car_pct").mark_line(color=CYAN)
            st.altair_chart(themed((sc + fit).properties(height=320)), width="stretch", theme=None)
        st.caption("With so few events, treat every slope as exploratory. A flat cloud is a legitimate result.")


# ------------------------------------------------------------------ tab 4
def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if len(s.split()) >= 5]


with tab4:
    if docs is None:
        st.info("Run `clean` to create documents_clean.csv.")
    else:
        kw = st.text_input("Keyword or regex (case-insensitive)", "inflation")
        pat = None
        if kw:
            try:
                pat = re.compile(kw, re.IGNORECASE)
            except re.error:
                st.warning("Invalid regular expression.")
        if pat:
            d = docs[docs["type"] == "communique"] if "type" in docs.columns else docs
            counts, rows = [], []
            for _, r in d.sort_values("date").iterrows():
                text = re.sub(r"\s+", " ", str(r["texte_nettoye"]))
                counts.append({"date": r["date"], "mentions": len(pat.findall(text))})
                rows += [{"date": r["date"].date(), "sentence": s} for s in sentences(text) if pat.search(s)]
            st.altair_chart(
                themed(alt.Chart(pd.DataFrame(counts)).mark_bar(color=PINK).encode(
                    x=alt.X("date:T", title="Meeting"), y=alt.Y("mentions:Q", title="Mentions"),
                    tooltip=["date:T", "mentions:Q"]).properties(height=200)),
                width="stretch", theme=None)
            st.write(f"{len(rows)} matching sentences")
            st.dataframe(pd.DataFrame(rows).head(300), width="stretch", hide_index=True)