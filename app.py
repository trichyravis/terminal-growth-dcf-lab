"""
Terminal Growth Rate & DCF Valuation Lab — Streamlit edition
Prof. V. Ravichandran · The Mountain Path Academy · https://themountainpathacademy.com

Run:  streamlit run app.py
All rates are entered in percent. Amounts are in crore of the chosen currency.
"""
from __future__ import annotations

import base64
import html
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq

# ----------------------------------------------------------------------------
# Page set-up and Mountain Path palette
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Terminal Growth & DCF Lab | The Mountain Path Academy",
                   page_icon="📈", layout="wide", initial_sidebar_state="expanded")

GOLD, BLUE, MID, CARD = "#FFD700", "#003366", "#004d80", "#112240"
TXT, MUTED, GRN, RED, LB = "#e6f1ff", "#8892b0", "#28a745", "#dc3545", "#ADD8E6"
BG = "linear-gradient(135deg,#1a2332,#243447,#2a3f5f)"

SITE = "https://themountainpathacademy.com"
ARTICLE = f"{SITE}/terminal-growth-rate-estimation"
WEB_LAB = f"{SITE}/terminal-growth-rate-lab"
NOTEBOOK = f"{SITE}/terminal-growth-rate-lab.ipynb"
COLAB = "https://colab.research.google.com/drive/16v1lUP1A2gWMO0yDNYCHI3nRTY7HjRWZ"
LINKEDIN = "https://www.linkedin.com/in/trichyravis"
GITHUB = "https://github.com/trichyravis"


FLOW_SVG = (Path(__file__).parent / "flow_template.svg").read_text(encoding="utf-8")


def c(color: str) -> str:
    """Inline colour that also survives Safari/WebKit text-fill overrides."""
    return f"color:{color};-webkit-text-fill-color:{color};"


st.html(f"""
<style>
.stApp {{ background: {BG}; }}
section[data-testid="stSidebar"] {{ background: {CARD}; border-right: 2px solid {GOLD}33; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ background: {CARD}; border-radius: 10px 10px 0 0; padding: 8px 14px; }}
.stTabs [aria-selected="true"] {{ background: {BLUE}; border-bottom: 3px solid {GOLD}; }}
div[data-testid="stMetricValue"] {{ {c(GOLD)} }}
.mp-card, .mp-card * {{ user-select: none; -webkit-user-select: none; }}
h1, h2, h3 {{ {c(TXT)} }}
</style>
""")


def card(title: str, value: str, sub: str = "", accent: str = GOLD, bg: str = CARD) -> str:
    return (f'<div class="mp-card" style="background:{bg};border:1px solid {accent}55;border-left:5px solid {accent};'
            f'border-radius:12px;padding:12px 14px;user-select:none;-webkit-user-select:none;min-height:96px">'
            f'<div style="{c(MUTED)}font:700 11px/1.3 Arial;letter-spacing:.08em;text-transform:uppercase">{title}</div>'
            f'<div style="{c(accent)}font:800 26px/1.2 Arial;margin-top:4px">{value}</div>'
            f'<div style="{c(TXT)}font:13px/1.35 Arial;margin-top:3px">{sub}</div></div>')


def card_row(cards: list[str]) -> None:
    cols = "".join(f'<div style="flex:1 1 180px">{x}</div>' for x in cards)
    st.html(f'<div class="mp-card" style="display:flex;flex-wrap:wrap;gap:12px;margin:6px 0 14px;'
            f'user-select:none;-webkit-user-select:none">{cols}</div>')


def note(text: str, kind: str = "info") -> None:
    col = {"info": LB, "ok": GRN, "warn": GOLD, "bad": RED}[kind]
    st.html(f'<div class="mp-card" style="background:{CARD};border-left:5px solid {col};border-radius:10px;'
            f'padding:10px 14px;margin:6px 0;user-select:none;-webkit-user-select:none">'
            f'<span style="{c(TXT)}font:14px/1.5 Arial">{text}</span></div>')


def fig_style(fig: go.Figure, title: str, height: int = 470) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=GOLD, size=16)), height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=CARD, font=dict(color=TXT, size=13),
        margin=dict(l=60, r=30, t=60, b=50),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="top", y=-0.18, x=0),
    )
    fig.update_xaxes(gridcolor="#2a3f5f", zerolinecolor=MUTED)
    fig.update_yaxes(gridcolor="#2a3f5f", zerolinecolor=MUTED)
    return fig


def fmt(v: float, d: int = 0) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:,.{d}f}"


# ----------------------------------------------------------------------------
# Data: illustrative country anchors and company archetypes
# ----------------------------------------------------------------------------
DEFAULT_COUNTRIES = pd.DataFrame([
    ["India", "INR", 4.0, 6.0, 7.20, "RBI target 4% (2–6% band); 10-yr G-Sec ~7.1–7.4% in Nov 2026"],
    ["United States", "USD", 2.0, 1.8, 4.50, "Illustrative — update the 10-yr Treasury yield"],
    ["Eurozone", "EUR", 2.0, 1.0, 2.70, "Illustrative — update the 10-yr Bund yield"],
    ["United Kingdom", "GBP", 2.0, 1.3, 4.60, "Illustrative — update the 10-yr Gilt yield"],
    ["Japan", "JPY", 2.0, 0.5, 1.70, "Illustrative — update the 10-yr JGB yield"],
    ["China", "CNY", 2.0, 3.5, 1.80, "Illustrative — update the 10-yr CGB yield"],
], columns=["Country", "Currency", "Inflation %", "Real growth %", "10-yr yield %", "Note"])

ARCHETYPES = {
    "Strong consumer franchise (moat)": (0.75, "High ROIC today does not justify g above the ceiling"),
    "Mature industrial": (0.40, "Capex should run at about depreciation × (1 + g)"),
    "Cyclical (metals, cement)": (0.35, "Start the terminal year from mid-cycle margins"),
    "Utility / regulated": (0.15, "Finite concessions need an end date, not a perpetuity"),
    "High growth, after fade": (0.50, "Growth and margins must both have converged"),
    "Start-up after steady state": (0.40, "Model failure risk separately — not in g"),
    "Commodity producer": (0.00, "Depleting reserves: g may be zero or negative"),
    "Declining / disrupted": (None, "Negative g — check that capital can really be released"),
}

if "countries" not in st.session_state:
    st.session_state.countries = DEFAULT_COUNTRIES.copy()


def country_row(name: str) -> dict:
    df = st.session_state.countries
    r = df[df["Country"] == name].iloc[0]
    infl, real, y = float(r["Inflation %"]), float(r["Real growth %"]), float(r["10-yr yield %"])
    nominal = ((1 + infl / 100) * (1 + real / 100) - 1) * 100
    return dict(country=name, ccy=r["Currency"], infl=infl, real=real, yld=y,
                nominal=nominal, cap=min(nominal, y))


def suggested_g(cty: dict, archetype: str) -> float:
    pos = ARCHETYPES[archetype][0]
    if pos is None:
        return -1.0
    if cty["cap"] < cty["infl"]:
        return round(cty["cap"], 2)
    return round(cty["infl"] + pos * (cty["cap"] - cty["infl"]), 2)


# ----------------------------------------------------------------------------
# Valuation engine (rates in percent)
# ----------------------------------------------------------------------------
def stable_tv(nopat_next: float, wacc: float, g: float, roic: float) -> dict:
    """Value-driver terminal value. nopat_next = NOPAT in year n+1."""
    W, G, R = wacc / 100, g / 100, roic / 100
    if G >= W or R <= 0:
        return dict(tv=np.nan, rr=G / R if R > 0 else np.nan, fcf=np.nan, nogrowth=nopat_next / W, vog=np.nan)
    rr = G / R
    fcf = nopat_next * (1 - rr)
    tv = fcf / (W - G)
    nog = nopat_next / W
    return dict(tv=tv, rr=rr, fcf=fcf, nogrowth=nog, vog=tv - nog, ignored=nopat_next / (W - G))


def fade_dcf(nopat1, n, g_hi, g_term, roic_hi, roic_term, wacc, wacc_term, net_debt=0.0, shares=1.0):
    """Explicit years 1..n with growth and ROIC fading linearly to their terminal values.
    Reinvestment each year = g_t / ROIC_t. Explicit years discounted at WACC; TV at terminal WACC
    for the perpetuity and at WACC back to today."""
    n = int(n)
    t = np.arange(1, n + 1)
    w = (t - 1) / max(n - 1, 1)
    g_path = g_hi + (g_term - g_hi) * w
    r_path = roic_hi + (roic_term - roic_hi) * w
    nopat = np.empty(n)
    nopat[0] = nopat1
    for i in range(1, n):
        nopat[i] = nopat[i - 1] * (1 + g_path[i] / 100)
    g_next = np.append(g_path[1:], g_term)        # growth that year's reinvestment funds
    rr = np.clip(g_next / r_path, -1, 1.5)
    fcff = nopat * (1 - rr)
    disc = (1 + wacc / 100) ** t
    pv = fcff / disc
    tvd = stable_tv(nopat[-1] * (1 + g_term / 100), wacc_term, g_term, roic_term)
    pv_tv = tvd["tv"] / disc[-1]
    ev = pv.sum() + pv_tv
    equity = ev - net_debt
    table = pd.DataFrame({"Year": t, "Growth %": g_path, "ROIC %": r_path, "NOPAT": nopat,
                          "Reinvestment %": rr * 100, "FCFF": fcff, "Discount factor": 1 / disc, "PV of FCFF": pv})
    return dict(table=table, pv_explicit=pv.sum(), tv=tvd["tv"], pv_tv=pv_tv, ev=ev,
                share=pv_tv / ev if ev else np.nan, equity=equity, per_share=equity / shares if shares else np.nan,
                tvd=tvd, nopat_n=nopat[-1])


# ----------------------------------------------------------------------------
# Sidebar inputs
# ----------------------------------------------------------------------------
with st.sidebar:
    st.html(f'<div class="mp-card" style="user-select:none;-webkit-user-select:none;padding:6px 0 10px">'
            f'<div style="{c(GOLD)}font:800 18px/1.3 Arial">⛰️ The Mountain Path Academy</div>'
            f'<div style="{c(MUTED)}font:12px/1.4 Arial">Terminal Growth &amp; DCF Lab</div></div>')
    cname = st.selectbox("Valuation currency", st.session_state.countries["Country"].tolist(), index=0)
    cty = country_row(cname)
    arch = st.selectbox("Company type", list(ARCHETYPES), index=0)
    sg = suggested_g(cty, arch)
    st.caption(f"Ceiling for {cty['ccy']}: **{cty['cap']:.2f}%** · suggested g for this type: **{sg:.2f}%**")

    st.subheader("Explicit forecast")
    nopat1 = st.number_input("NOPAT in year 1 (crore)", value=1000.0, min_value=1.0, step=50.0)
    n_years = st.slider("Explicit years (n)", 3, 20, 7)
    g_hi = st.slider("Growth in year 1 (%)", -5.0, 40.0, 14.0, 0.5)
    roic_hi = st.slider("ROIC on new investment in year 1 (%)", 5.0, 60.0, 24.0, 0.5)

    st.subheader("Terminal (stable) phase")
    use_sugg = st.toggle("Use suggested g", value=True)
    g_term = st.slider("Terminal growth g (%)", -3.0, 12.0, float(sg), 0.05, disabled=use_sugg)
    if use_sugg:
        g_term = sg
    roic_term = st.slider("Terminal ROIC (%)", 3.0, 40.0, 15.0, 0.5)
    wacc = st.slider("WACC, explicit years (%)", 4.0, 20.0, 11.5, 0.1)
    wacc_term = st.slider("WACC, terminal phase (%)", 4.0, 20.0, 11.0, 0.1)

    st.subheader("Equity bridge")
    net_debt = st.number_input("Net debt (crore)", value=1500.0, step=100.0)
    shares = st.number_input("Shares outstanding (crore)", value=10.0, min_value=0.01, step=1.0)
    price = st.number_input("Current share price (optional)", value=0.0, min_value=0.0, step=10.0)
    listed = st.radio("Listing status", ["Listed", "Unlisted"], horizontal=True)
    dlom = st.slider("DLOM for unlisted (% of value)", 0, 40, 20) if listed == "Unlisted" else 0

res = fade_dcf(nopat1, n_years, g_hi, g_term, roic_hi, roic_term, wacc, wacc_term, net_debt, shares)
ps_after = res["per_share"] * (1 - dlom / 100)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.html(f"""
<div class="mp-card" style="background:{BLUE};border-bottom:4px solid {GOLD};border-radius:16px;padding:18px 24px;margin-bottom:10px;user-select:none;-webkit-user-select:none">
  <div style="{c(GOLD)}font:700 12px/1.4 Arial;letter-spacing:.16em">THE MOUNTAIN PATH ACADEMY · INTERACTIVE VALUATION LAB</div>
  <div style="{c('#ffffff')}font:800 30px/1.25 Georgia,serif;margin:6px 0">Terminal Growth Rate &amp; DCF Lab</div>
  <div style="{c(TXT)}font:15px/1.5 Arial">Set g defensibly, see how much of value sits in the perpetuity, stress-test it with Monte Carlo, and back out what the market is pricing.
  <a href="{ARTICLE}" target="_blank" style="{c(GOLD)}font-weight:700">Read the Q&amp;A guide ↗</a></div>
</div>""")

# guardrails
checks = [
    ("g < terminal WACC", g_term < wacc_term),
    (f"g ≤ {cty['ccy']} ceiling ({cty['cap']:.2f}%)", g_term <= cty["cap"] + 1e-9),
    ("g ≤ terminal ROIC (reinvestment ≤ 100%)", g_term <= roic_term),
    ("Terminal ROIC ≥ WACC (growth adds value)", roic_term >= wacc_term),
    ("TV share of EV ≤ 80%", np.isfinite(res["share"]) and res["share"] <= 0.80),
]
passed = sum(ok for _, ok in checks)

card_row([
    card("Enterprise value", fmt(res["ev"]), f"crore {cty['ccy']}"),
    card("Value per share", fmt(ps_after, 2), f"after {dlom}% DLOM" if dlom else "listed — no DLOM", accent=LB),
    card("TV share of EV", f"{res['share'] * 100:.1f}%" if np.isfinite(res["share"]) else "—",
         "PV(TV) ÷ EV", accent=RED if np.isfinite(res["share"]) and res["share"] > 0.8 else GRN),
    card("Terminal g", f"{g_term:.2f}%", f"ceiling {cty['cap']:.2f}%", accent=GOLD),
    card("Guardrails passed", f"{passed} / {len(checks)}", "see tab 1", accent=GRN if passed == len(checks) else RED),
])

tabs = st.tabs(["0 · Process flowchart", "1 · Terminal value", "2 · DCF & TV share", "3 · Sensitivity", "4 · Monte Carlo",
                "5 · Reverse DCF", "6 · Banks & NBFCs", "7 · Country anchors", "8 · Learn & resources"])


# ----------------------------------------------------------------------------
# Tab 0 — the whole process as a live flowchart
# ----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("What are we estimating? The terminal growth forecast, step by step")
    st.latex(r"TV_n=\frac{NOPAT_{n+1}\,(1-g/ROIC)}{WACC-g}")
    note("A DCF forecasts cash flows for a few years, then assumes the business matures and grows at one steady rate "
         "<b>g for ever</b>. That rate drives the terminal value, which is usually the largest part of value. "
         "The flowchart below runs the whole process with <b>your current sidebar inputs</b> — change any input and the notes update.")
    _tv = res["tvd"]; _nn = res["nopat_n"] * (1 + g_term / 100)
    ok1, ok2 = g_term < wacc_term, g_term <= cty["cap"] + 1e-9
    sh = res["share"]
    vals = [
        f"Valuing in {cty['ccy']} ({cty['country']})",
        f"g, WACC and cash flows all in {cty['ccy']}",
        f"Nominal growth {cty['nominal']:.2f}%; 10-yr yield {cty['yld']:.2f}%",
        f"Ceiling = {cty['cap']:.2f}%",
        f"{arch[:34]}: suggested {sg:.2f}%",
        f"Your terminal g = {g_term:.2f}%",
        f"{g_term:.2f}% vs terminal WACC {wacc_term:.2f}%  {'✓' if ok1 else '✗'}",
        f"spread WACC − g = {wacc_term - g_term:.2f} points",
        f"{g_term:.2f}% vs ceiling {cty['cap']:.2f}%  {'✓' if ok2 else '✗'}",
        f"headroom {(cty['cap'] - g_term) * 100:+.0f} bps",
        f"Terminal ROIC {roic_term:.1f}% vs WACC {wacc_term:.1f}%",
        f"Reinvestment = {g_term:.2f} ÷ {roic_term:.1f} = {_tv['rr'] * 100:.1f}% of NOPAT",
        f"NOPAT(n+1) = {res['nopat_n']:,.1f} × {1 + g_term / 100:.4f} = {_nn:,.1f}",
        f"FCFF(n+1) = {fmt(_tv['fcf'], 1)}",
        f"TV(n) = {fmt(_tv['fcf'], 1)} ÷ ({wacc_term:.2f}% − {g_term:.2f}%)",
        f"= {fmt(_tv['tv'])} crore {cty['ccy']}",
        f"PV(TV) = {fmt(res['pv_tv'])}; PV explicit = {fmt(res['pv_explicit'])}",
        f"EV = {fmt(res['ev'])} crore",
        f"{fmt(res['pv_tv'])} ÷ {fmt(res['ev'])} = {sh * 100:.1f}%" if np.isfinite(sh) else "TV undefined",
        "above 80% → extend n, stress-test" if np.isfinite(sh) and sh > 0.8 else "within 80% → continue",
        f"TV ÷ NOPAT(n+1) = {_tv['tv'] / _nn:.1f}×" if np.isfinite(_tv["tv"]) else "TV undefined",
        "grids: tab 3 · market check: tab 5",
    ]
    svg = FLOW_SVG
    for i, v in enumerate(vals):
        svg = svg.replace(f"@@N{i}@@", html.escape(v))
    svg = svg.replace('style="min-width:760px;width:100%;height:auto;font-family:Arial,Helvetica,sans-serif"',
                      'width="960" height="1215" style="font-family:Arial,Helvetica,sans-serif"')
    if "xmlns=" not in svg[:200]:
        svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    st.html(f'<div class="mp-card" style="background:#ffffff;border-radius:16px;padding:14px;overflow-x:auto;'
            f'border:3px solid {GOLD};user-select:none;-webkit-user-select:none">'
            f'<img alt="Terminal growth estimation flowchart with live values" style="width:100%;min-width:760px;height:auto;display:block" '
            f'src="data:image/svg+xml;base64,{b64}"/></div>')
    st.download_button("Download this flowchart (SVG)", svg, "terminal_growth_flowchart.svg", "image/svg+xml")
    st.dataframe(pd.DataFrame([
        ["A · Set the limit", "How fast can anything grow for ever in this currency?", "Sidebar + tab 7"],
        ["B · Check the rules", "Is g mathematically and economically possible?", "Tab 1 guardrails"],
        ["C · Pay for growth", "How much must be reinvested, and what cash is left?", "Tabs 1 and 2"],
        ["D · Test the answer", "How much does value depend on g — and does the market agree?", "Tabs 3, 4 and 5"],
    ], columns=["Phase", "Question it answers", "Where in this app"]), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------
# Tab 1 — terminal value mechanics
# ----------------------------------------------------------------------------
with tabs[1]:
    tvd = res["tvd"]
    nn = res["nopat_n"] * (1 + g_term / 100)
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("The value-driver formula")
        st.latex(r"TV_n=\frac{NOPAT_{n+1}\,(1-g/ROIC)}{WACC-g}")
        rows = [("NOPAT in year n", res["nopat_n"]), ("NOPAT in year n+1", nn),
                ("Reinvestment rate g ÷ ROIC", tvd["rr"] * 100), ("FCFF in year n+1", tvd["fcf"]),
                ("Terminal value TV_n", tvd["tv"]), ("No-growth value (NOPAT ÷ WACC)", tvd["nogrowth"]),
                ("Value of growth", tvd["vog"]),
                ("Wrong TV if reinvestment ignored", tvd.get("ignored", np.nan)),
                ("Implied TV ÷ NOPAT(n+1)", tvd["tv"] / nn if np.isfinite(tvd["tv"]) else np.nan)]
        st.dataframe(pd.DataFrame(rows, columns=["Item", "Value"]).style.format({"Value": "{:,.2f}"}),
                     hide_index=True, width="stretch")
        for label, ok in checks:
            note(("✅ " if ok else "⚠️ ") + label, "ok" if ok else "bad")
        note(f"<b>Watch out ({arch}):</b> {ARCHETYPES[arch][1]}", "warn")
    with right:
        gs = np.linspace(-1, min(wacc_term - 0.3, 12), 120)
        fig = go.Figure()
        for r_, col, lab in [(roic_term, GOLD, f"Your terminal ROIC {roic_term:.1f}%"),
                             (wacc_term, LB, f"ROIC = WACC ({wacc_term:.1f}%) — growth worth zero"),
                             (max(wacc_term - 3, 3), RED, f"ROIC {max(wacc_term - 3, 3):.1f}% < WACC — growth destroys value")]:
            fig.add_trace(go.Scatter(x=gs, y=[stable_tv(1000, wacc_term, g, r_)["tv"] if g <= r_ else None for g in gs],
                                     name=lab, line=dict(color=col, width=3)))
        fig.add_trace(go.Scatter(x=gs, y=[1000 / ((wacc_term - g) / 100) for g in gs], name="Reinvestment ignored (error)",
                                 line=dict(color=MUTED, dash="dash")))
        fig.add_vline(x=g_term, line=dict(color=GOLD, dash="dot"), annotation_text="your g", annotation_position="top left")
        fig.add_vline(x=cty["cap"], line=dict(color=RED, dash="dot"), annotation_text="ceiling", annotation_position="bottom right")
        fig.update_yaxes(range=[0, 40000], title="TV per 1,000 of NOPAT(n+1)")
        fig.update_xaxes(title="Terminal growth g (%)")
        st.plotly_chart(fig_style(fig, "Growth adds value only when ROIC > WACC"), width="stretch")

# ----------------------------------------------------------------------------
# Tab 2 — full DCF with fade, TV share, waterfall
# ----------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Explicit forecast with growth and ROIC fading to the stable state")
    tbl = res["table"]
    st.dataframe(tbl.style.format({"Growth %": "{:.2f}", "ROIC %": "{:.2f}", "NOPAT": "{:,.1f}",
                                   "Reinvestment %": "{:.1f}", "FCFF": "{:,.1f}", "Discount factor": "{:.4f}",
                                   "PV of FCFF": "{:,.1f}"}), hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Waterfall(
            orientation="v", measure=["relative", "relative", "total", "relative", "total"],
            x=["PV explicit FCFF", "PV terminal value", "Enterprise value", "Net debt", "Equity value"],
            y=[res["pv_explicit"], res["pv_tv"], 0, -net_debt, 0],
            connector=dict(line=dict(color=MUTED)), increasing=dict(marker=dict(color=GOLD)),
            decreasing=dict(marker=dict(color=RED)), totals=dict(marker=dict(color=MID)),
            text=[fmt(res["pv_explicit"]), fmt(res["pv_tv"]), fmt(res["ev"]), fmt(-net_debt), fmt(res["equity"])],
            textposition="outside"))
        st.plotly_chart(fig_style(fig, "From cash flows to equity value"), width="stretch")
    with b:
        ns = list(range(3, 21))
        fig = go.Figure()
        for gg, col in [(max(g_term - 1, -2), LB), (g_term, GOLD), (min(g_term + 1, wacc_term - 0.5), RED)]:
            fig.add_trace(go.Scatter(x=ns, y=[fade_dcf(nopat1, k, g_hi, gg, roic_hi, roic_term, wacc, wacc_term)["share"] * 100
                                              for k in ns], name=f"g = {gg:.2f}%", line=dict(color=col, width=3)))
        fig.add_hrect(y0=80, y1=100, fillcolor=RED, opacity=0.10, line_width=0, annotation_text="red-flag zone")
        fig.update_xaxes(title="Explicit years n"); fig.update_yaxes(title="PV(TV) as % of EV", range=[30, 100])
        st.plotly_chart(fig_style(fig, "Terminal value share vs length of forecast"), width="stretch")
    if price > 0 and np.isfinite(ps_after):
        up = ps_after / price - 1
        note(f"Intrinsic value per share <b>{ps_after:,.2f}</b> vs price <b>{price:,.2f}</b> → "
             f"<b>{up:+.1%}</b> {'upside' if up >= 0 else 'downside'} (teaching estimate, not advice).",
             "ok" if up >= 0 else "bad")
    buf = io.StringIO(); tbl.to_csv(buf, index=False)
    st.download_button("Download forecast table (CSV)", buf.getvalue(), "dcf_forecast.csv", "text/csv")

# ----------------------------------------------------------------------------
# Tab 3 — sensitivity heatmaps
# ----------------------------------------------------------------------------
with tabs[3]:
    metric = st.radio("Show", ["Value per share", "Enterprise value", "TV share of EV (%)"], horizontal=True)
    step = st.select_slider("Grid step (percentage points)", [0.25, 0.5, 1.0], value=0.5)
    gs = [round(g_term + k * step, 2) for k in range(-3, 4)]
    ws = [round(wacc_term + k * step, 2) for k in range(-3, 4)]
    rs = [round(roic_term + k * 2 * step, 2) for k in range(-3, 4)]

    def val(g, w, r):
        if g >= w or g > r:
            return np.nan
        o = fade_dcf(nopat1, n_years, g_hi, g, roic_hi, r, wacc, w, net_debt, shares)
        return {"Value per share": o["per_share"] * (1 - dlom / 100), "Enterprise value": o["ev"],
                "TV share of EV (%)": o["share"] * 100}[metric]

    z1 = [[val(g, w, roic_term) for w in ws] for g in gs]
    z2 = [[val(g, wacc_term, r) for r in rs] for g in gs]
    a, b = st.columns(2)
    for col, z, xs, xt, ttl in [(a, z1, ws, "Terminal WACC %", "g × WACC"), (b, z2, rs, "Terminal ROIC %", "g × ROIC")]:
        with col:
            fig = go.Figure(go.Heatmap(z=z, x=[f"{x:.2f}" for x in xs], y=[f"{g:.2f}" for g in gs],
                                       colorscale=[[0, MID], [0.5, "#c0972f"], [1, GOLD]],
                                       text=[[fmt(v, 1) for v in row] for row in z], texttemplate="%{text}",
                                       hovertemplate="g %{y}% · %{x}%<br>%{text}<extra></extra>"))
            fig.update_xaxes(title=xt); fig.update_yaxes(title="Terminal g %")
            st.plotly_chart(fig_style(fig, f"{metric}: {ttl}", 460), width="stretch")
    note("Blank cells are invalid (g ≥ WACC or g > ROIC). Notice that the g × ROIC grid flattens as ROIC approaches WACC — "
         "growth stops mattering when it earns only its cost of capital.")

# ----------------------------------------------------------------------------
# Tab 4 — Monte Carlo
# ----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("How uncertain is the value? Simulate g, WACC and ROIC together")
    a, b, cc = st.columns(3)
    with a:
        g_lo = st.number_input("g — low (%)", value=round(max(g_term - 1.5, -2.0), 2), step=0.25)
        g_mode = st.number_input("g — most likely (%)", value=round(g_term, 2), step=0.25)
        g_up = st.number_input("g — high (%)", value=round(min(g_term + 1.0, cty["cap"]), 2), step=0.25)
    with b:
        w_sd = st.number_input("Terminal WACC — std dev (pp)", value=0.75, min_value=0.0, step=0.25)
        r_sd = st.number_input("Terminal ROIC — std dev (pp)", value=3.0, min_value=0.0, step=0.5)
        rho = st.slider("Correlation g ↔ WACC", -0.9, 0.9, 0.5, 0.1,
                        help="Higher inflation tends to raise both nominal growth and discount rates.")
    with cc:
        sims = st.select_slider("Simulations", [2000, 5000, 10000, 20000], value=10000)
        seed = st.number_input("Random seed", value=42, step=1)
        run = st.button("Run simulation", type="primary")

    if run or "mc" not in st.session_state:
        rng = np.random.default_rng(int(seed))
        lo, md, hi = sorted([g_lo, g_mode, g_up])
        if hi - lo < 1e-9:
            hi = lo + 1e-6
        md = min(max(md, lo), hi)
        z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=int(sims))
        from scipy.stats import norm, triang
        u = norm.cdf(z[:, 0])
        g_s = triang.ppf(u, (md - lo) / (hi - lo), loc=lo, scale=hi - lo)
        w_s = wacc_term + w_sd * z[:, 1]
        r_s = roic_term + r_sd * rng.standard_normal(int(sims))
        ok = (g_s < w_s - 0.25) & (r_s > 1) & (g_s <= r_s)
        # vectorised fade DCF
        n = int(n_years); t = np.arange(1, n + 1); wgt = (t - 1) / max(n - 1, 1)
        gp = g_hi + (g_s[:, None] - g_hi) * wgt
        rp = roic_hi + (r_s[:, None] - roic_hi) * wgt
        nop = np.empty((len(g_s), n)); nop[:, 0] = nopat1
        for i in range(1, n):
            nop[:, i] = nop[:, i - 1] * (1 + gp[:, i] / 100)
        gnext = np.column_stack([gp[:, 1:], g_s])
        fc = nop * (1 - np.clip(gnext / rp, -1, 1.5))
        disc = (1 + wacc / 100) ** t
        pve = (fc / disc).sum(axis=1)
        tv = nop[:, -1] * (1 + g_s / 100) * (1 - g_s / r_s) / ((w_s - g_s) / 100)
        pvtv = tv / disc[-1]
        ev = pve + pvtv
        st.session_state.mc = pd.DataFrame({"g": g_s, "wacc": w_s, "roic": r_s, "ev": ev, "share": pvtv / ev,
                                            "ps": (ev - net_debt) / shares * (1 - dlom / 100)})[ok]
    mc = st.session_state.mc
    if len(mc):
        p5, p50, p95 = np.percentile(mc["ps"], [5, 50, 95])
        card_row([card("Median value / share", fmt(p50, 2), f"{len(mc):,} valid paths"),
                  card("5th – 95th percentile", f"{fmt(p5, 0)} – {fmt(p95, 0)}", "90% range", accent=LB),
                  card("P(TV share > 80%)", f"{(mc['share'] > 0.8).mean():.0%}", "share of paths", accent=RED),
                  card("P(value < price)" if price > 0 else "Mean TV share",
                       f"{(mc['ps'] < price).mean():.0%}" if price > 0 else f"{mc['share'].mean():.0%}",
                       "downside probability" if price > 0 else "across paths", accent=GRN)])
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Histogram(x=mc["ps"], nbinsx=60, marker_color=GOLD, opacity=0.85))
            for v, lab in [(p5, "P5"), (p50, "P50"), (p95, "P95")]:
                fig.add_vline(x=v, line=dict(color=LB, dash="dot"), annotation_text=lab)
            if price > 0:
                fig.add_vline(x=price, line=dict(color=RED, width=3), annotation_text="price")
            fig.update_xaxes(title="Value per share"); fig.update_yaxes(title="Paths")
            st.plotly_chart(fig_style(fig, "Distribution of value per share"), width="stretch")
        with b:
            samp = mc.sample(min(len(mc), 3000), random_state=1)
            fig = go.Figure(go.Scatter(x=samp["wacc"] - samp["g"], y=samp["ps"], mode="markers",
                                       marker=dict(size=4, color=samp["share"] * 100, colorscale="YlOrRd",
                                                   colorbar=dict(title="TV %"))))
            fig.update_xaxes(title="Spread: terminal WACC − g (pp)"); fig.update_yaxes(title="Value per share")
            st.plotly_chart(fig_style(fig, "It is the spread WACC − g that drives value"), width="stretch")
        corr = mc[["g", "wacc", "roic"]].corrwith(mc["ps"], method="spearman").rename("Rank correlation with value")
        st.dataframe(corr.to_frame().style.format("{:+.2f}"), width="stretch")
    else:
        note("No valid paths — widen the gap between g and WACC.", "bad")

# ----------------------------------------------------------------------------
# Tab 5 — Reverse DCF
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("What terminal growth is the market price implying?")
    a, b = st.columns(2)
    with a:
        mode = st.radio("Model", ["Full fade DCF (uses all sidebar inputs)", "Single-stage, reinvestment-consistent"])
        tgt_price = st.number_input("Market price per share", value=float(round(max(ps_after, 1) * 1.25, 0)), step=10.0)
        if mode.startswith("Single"):
            ev_in = st.number_input("Enterprise value today (crore)", value=20000.0, step=500.0)
            e1 = st.number_input("NOPAT next year (crore)", value=1200.0, step=50.0)
            r1 = st.number_input("Stable ROIC (%)", value=18.0, step=0.5)
            w1 = st.number_input("WACC (%)", value=11.5, step=0.1)
    with b:
        if mode.startswith("Single"):
            W, R = w1 / 100, r1 / 100
            den = ev_in - e1 / R
            if abs(den) < 1e-9:
                note("Not identified: with ROIC = WACC every g gives the same value.", "bad")
            else:
                gi = (ev_in * W - e1) / den * 100
                st.latex(r"g=\frac{EV\cdot WACC-NOPAT_1}{EV-NOPAT_1/ROIC}")
                card_row([card("Implied g", f"{gi:.2f}%", f"ceiling {cty['cap']:.2f}%",
                               accent=RED if gi > cty["cap"] else GRN)])
                note("Above the ceiling: the market is pricing years of extra growth before maturity."
                     if gi > cty["cap"] else "Within the ceiling: consistent with a mature, stable firm.",
                     "warn" if gi > cty["cap"] else "ok")
        else:
            def f(g):
                o = fade_dcf(nopat1, n_years, g_hi, g, roic_hi, roic_term, wacc, wacc_term, net_debt, shares)
                return o["per_share"] * (1 - dlom / 100) - tgt_price
            lo_b, hi_b = -5.0, min(wacc_term, roic_term) - 0.05
            try:
                if f(lo_b) * f(hi_b) > 0:
                    raise ValueError
                gi = brentq(f, lo_b, hi_b, xtol=1e-6)
                card_row([card("Implied terminal g", f"{gi:.2f}%", f"your g {g_term:.2f}%"),
                          card("Ceiling", f"{cty['cap']:.2f}%", cty["ccy"], accent=LB),
                          card("Gap vs ceiling", f"{(gi - cty['cap']) * 100:+.0f} bps", "",
                               accent=RED if gi > cty["cap"] else GRN)])
                note("The price needs a perpetual g above the economy's ceiling — so it is really pricing a longer or "
                     "stronger high-growth phase. Try raising n or year-1 growth to see what runway would justify it."
                     if gi > cty["cap"] else "The price can be explained with a terminal g inside the ceiling.",
                     "warn" if gi > cty["cap"] else "ok")
            except ValueError:
                note("No terminal g between −5% and WACC/ROIC reproduces this price with the current explicit forecast. "
                     "Change the explicit-period inputs.", "bad")
            gs = np.linspace(-2, min(wacc_term, roic_term) - 0.3, 80)
            fig = go.Figure(go.Scatter(x=gs, y=[f(g) + tgt_price for g in gs], line=dict(color=GOLD, width=3), name="model value"))
            fig.add_hline(y=tgt_price, line=dict(color=RED, dash="dash"), annotation_text="market price")
            fig.add_vline(x=cty["cap"], line=dict(color=LB, dash="dot"), annotation_text="ceiling")
            fig.update_xaxes(title="Terminal g (%)"); fig.update_yaxes(title="Value per share")
            st.plotly_chart(fig_style(fig, "Value per share as a function of terminal g"), width="stretch")

# ----------------------------------------------------------------------------
# Tab 6 — Banks and NBFCs
# ----------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Banks: value equity directly with net income, ROE and cost of equity")
    st.latex(r"Equity\,TV_n=\frac{NI_{n+1}\,(1-g/ROE)}{K_e-g}\qquad P/B=\frac{ROE-g}{K_e-g}")
    a, b = st.columns([1, 1.4])
    with a:
        ni = st.number_input("Net income next year (crore)", value=1500.0, step=50.0)
        roe = st.slider("Sustainable ROE (%)", 5.0, 25.0, 15.0, 0.25)
        ke = st.slider("Cost of equity Ke (%)", 8.0, 18.0, 13.0, 0.25)
        gb = st.slider("Stable growth g (%)", 0.0, 10.0, 4.0, 0.25)
        bv = st.number_input("Book value of equity (crore)", value=10000.0, step=500.0)
    with b:
        if gb >= ke or gb > roe:
            note("Need g < Ke and g ≤ ROE.", "bad")
        else:
            payout = 1 - gb / roe
            eq = ni * payout / ((ke - gb) / 100)
            card_row([card("Equity value", fmt(eq), "crore"), card("Payout", f"{payout:.1%}", "dividend proxy", accent=LB),
                      card("Forward P/E", f"{eq / ni:.2f}×", "on NI next year"), card("P/B on current book", f"{eq / bv:.2f}×",
                      f"formula {(roe - gb) / (ke - gb):.2f}× on ROE-based book", accent=GRN if roe > ke else RED)])
            roes = np.linspace(6, 25, 80)
            fig = go.Figure()
            for gg, col in [(max(gb - 2, 0), LB), (gb, GOLD), (min(gb + 2, ke - 0.5), RED)]:
                fig.add_trace(go.Scatter(x=roes, y=[(r - gg) / (ke - gg) if gg <= r else None for r in roes],
                                         name=f"g = {gg:.2f}%", line=dict(color=col, width=3)))
            fig.add_vline(x=ke, line=dict(color=MUTED, dash="dot"), annotation_text="ROE = Ke → P/B = 1")
            fig.update_xaxes(title="ROE (%)"); fig.update_yaxes(title="Justified P/B")
            st.plotly_chart(fig_style(fig, "Justified price-to-book: growth helps only when ROE > Ke"), width="stretch")
            note("The retained share (g ÷ ROE) must also keep the bank's regulatory capital ratio stable as its balance sheet grows.")

# ----------------------------------------------------------------------------
# Tab 7 — editable country anchors
# ----------------------------------------------------------------------------
with tabs[7]:
    st.subheader("Country anchors — edit the inputs, the ceilings update everywhere")
    note("These are <b>illustrative classroom inputs</b>. Replace the yields with current values and record the date in the Note column.", "warn")
    edited = st.data_editor(st.session_state.countries, num_rows="dynamic", width="stretch", key="cty_editor")
    if st.button("Apply changes"):
        st.session_state.countries = edited.dropna(subset=["Country"]).reset_index(drop=True)
        st.rerun()
    view = st.session_state.countries.copy()
    view["Nominal growth %"] = ((1 + view["Inflation %"] / 100) * (1 + view["Real growth %"] / 100) - 1) * 100
    view["Ceiling g %"] = view[["Nominal growth %", "10-yr yield %"]].min(axis=1)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=view["Country"], y=view["Nominal growth %"], name="Nominal growth", marker_color=MID))
    fig.add_trace(go.Bar(x=view["Country"], y=view["10-yr yield %"], name="10-yr yield", marker_color=LB))
    fig.add_trace(go.Scatter(x=view["Country"], y=view["Ceiling g %"], name="Ceiling = min of the two", mode="markers",
                             marker=dict(color=GOLD, size=16, symbol="diamond")))
    fig.update_layout(barmode="group"); fig.update_yaxes(title="%")
    st.plotly_chart(fig_style(fig, "Ceiling for terminal g by currency"), width="stretch")
    st.subheader("Where should a company sit below the ceiling?")
    st.dataframe(pd.DataFrame([[k, "—" if v[0] is None else f"{v[0]:.2f}", f"{suggested_g(cty, k):.2f}%", v[1]]
                               for k, v in ARCHETYPES.items()],
                              columns=["Company type", "Position in band", f"Suggested g ({cty['ccy']})", "Watch out"]),
                 hide_index=True, width="stretch")

# ----------------------------------------------------------------------------
# Tab 8 — learning resources
# ----------------------------------------------------------------------------
with tabs[8]:
    st.subheader("The three rules every terminal growth rate must pass")
    card_row([card("Rule 1 · Mathematics", "g < WACC (stable)", "required for the perpetuity to have a finite value"),
              card("Rule 2 · Economic benchmark", "g ≤ ceiling", "rule-of-thumb cap: min(nominal GDP growth, 10-yr yield)", accent=LB),
              card("Rule 3 · Accounting", "RR = g ÷ ROIC", "growth must be paid for with reinvestment", accent=GRN)])
    st.subheader("Keep learning")
    links = [("📘 Q&A guide: Terminal Growth Rate — The Number That Drives Your DCF", ARTICLE),
             ("🧮 Web lab (HTML/JS version)", WEB_LAB),
             ("🐍 Python notebook in Google Colab", COLAB),
             ("⬇️ Download the notebook (.ipynb)", NOTEBOOK),
             ("📚 All Advanced Topics", f"{SITE}/advanced-topics")]
    st.html('<div class="mp-card" style="user-select:none;-webkit-user-select:none">' + "".join(
        f'<a href="{u}" target="_blank" style="display:block;{c(GOLD)}font:700 16px/1.6 Arial;text-decoration:none;'
        f'background:{CARD};border:1px solid {GOLD}55;border-radius:10px;padding:10px 14px;margin:8px 0">{t} ↗</a>'
        for t, u in links) + "</div>")
    st.subheader("Classroom exercises")
    for q, ans in [
        ("1. Set terminal ROIC equal to terminal WACC. What happens to TV as you change g?",
         "TV = NOPAT(n+1) ÷ WACC whatever g is: growth earns exactly its cost, so its value is zero."),
        ("2. In tab 2, shorten n to 3 years, then lengthen it to 15. What happens to the TV share?",
         "It falls as n rises, because more value is captured explicitly. Above 80% the valuation is mainly a bet on g."),
        ("3. In tab 4, raise the correlation between g and WACC from 0 to 0.8. Why does the value range narrow?",
         "When g and WACC move together, the spread WACC − g moves less — and the spread is what drives terminal value."),
        ("4. In tab 5, enter a price 50% above intrinsic value. Is the implied g above the ceiling? What does that mean?",
         "Usually yes: the market is pricing a longer or stronger high-growth runway, not a higher perpetual growth rate."),
        ("5. For an unlisted firm, why apply a DLOM instead of cutting g?",
         "Listing does not change how fast a business can grow for ever. Illiquidity belongs in a separate discount on value."),
    ]:
        with st.expander(q):
            st.write(ans)

# ----------------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------------
st.html(f"""
<div class="mp-card" style="margin-top:28px;border-top:2px solid {GOLD};padding:16px 4px;text-align:center;user-select:none;-webkit-user-select:none">
  <div style="{c(TXT)}font:14px/1.6 Arial"><b style="{c(GOLD)}">Prof. V. Ravichandran</b> · The Mountain Path Academy ·
  <a href="{SITE}" target="_blank" style="{c(GOLD)}font-weight:700">{SITE}</a></div>
  <div style="font:14px/1.8 Arial">
    <a href="{LINKEDIN}" target="_blank" style="{c(GOLD)}font-weight:700">LinkedIn</a>
    <span style="{c(MUTED)}"> · </span>
    <a href="{GITHUB}" target="_blank" style="{c(GOLD)}font-weight:700">GitHub</a>
  </div>
  <div style="{c(MUTED)}font:12px/1.5 Arial">Teaching tool with illustrative inputs. Not investment advice.</div>
</div>""")
