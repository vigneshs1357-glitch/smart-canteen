"""Shared Streamlit UI helpers: page setup, theme, KPI cards, cached loaders."""
from __future__ import annotations

import json
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import CSS_PATH, DATA_PATH, META_PATH, MODEL_PATH
from src.data_generator import generate_dataset, save_dataset
from src.prediction import ensure_model, load_model, model_is_stale
from src.preprocessing import load_dataset

C = {"bg": "#080812", "cyan": "#00F5FF", "purple": "#9D4EDD", "magenta": "#FF2E93",
     "green": "#39FF88", "orange": "#FFB000", "text": "#E8E8F2", "muted": "#8A8AA6", "grid": "#1C1C33"}
PALETTE = [C["cyan"], C["purple"], C["magenta"], C["green"], C["orange"], "#4D9DFF",
           "#FF6B6B", "#C77DFF", "#00C2A8", "#F4E04D", "#FF9E00", "#7AE7FF"]


# ---------- page scaffolding ----------
def setup_page(title: str, icon: str = "🍱") -> None:
    st.set_page_config(page_title=f"{title} · Smart Canteen AI", page_icon=icon,
                       layout="wide", initial_sidebar_state="expanded")
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)
    st.session_state.setdefault("buffer_pct", 10)
    st.session_state.setdefault("prediction_log", [])
    _sidebar()


def _sidebar() -> None:
    meta = {}
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text())
        except json.JSONDecodeError:
            meta = {}
    rows = meta.get("dataset_rows", "—")
    trained = meta.get("trained_at", "not trained").replace("T", " ")
    r2 = meta.get("metrics", {}).get("R2")
    with st.sidebar:
        st.markdown(f"""
        <div class="brand">
          <div class="brand-logo">◢◤</div>
          <div class="brand-title">SMART CANTEEN <span>AI</span></div>
          <div class="brand-sub">FOOD INTELLIGENCE SYSTEM</div>
          <div class="status"><span class="dot"></span>SYSTEM STATUS: <b>ONLINE</b></div>
        </div>
        <div class="side-stats">
          <div><span>DATASET</span><b>{rows if isinstance(rows, str) else f"{rows:,}"} rows</b></div>
          <div><span>MODEL R²</span><b>{f"{r2:.3f}" if r2 is not None else "—"}</b></div>
          <div><span>TRAINED</span><b>{escape(trained)}</b></div>
        </div>
        <div class="sdg-badges"><span class="sdg2">SDG 2 · ZERO HUNGER</span>
        <span class="sdg12">SDG 12 · RESPONSIBLE CONSUMPTION</span></div>
        """, unsafe_allow_html=True)


def header(title: str, subtitle: str, tag: str = "") -> None:
    st.markdown(f"""<div class="page-header"><div class="tag">{escape(tag)}</div>
        <h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>""", unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    n = f'<span class="note">{escape(note)}</span>' if note else ""
    st.markdown(f'<div class="section-title">{escape(title)}{n}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", color: str = "cyan", icon: str = "") -> str:
    return (f'<div class="kpi kpi-{color}"><div class="kpi-label">{icon} {escape(label)}</div>'
            f'<div class="kpi-value">{escape(value)}</div><div class="kpi-sub">{escape(sub)}</div></div>')


def kpi_row(cards: list[str]) -> None:
    for col, card in zip(st.columns(len(cards)), cards):
        col.markdown(card, unsafe_allow_html=True)


def alert_box(a: dict) -> None:
    icons = {"danger": "⚠", "warn": "▲", "info": "ℹ", "ok": "✔"}
    st.markdown(f'<div class="alert alert-{a["level"]}"><div class="alert-title">{icons[a["level"]]} '
                f'{escape(a["title"])}</div><div>{escape(a["message"])}</div></div>', unsafe_allow_html=True)


def note(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="callout callout-{kind}">{text}</div>', unsafe_allow_html=True)


# ---------- charts ----------
def style_fig(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Rajdhani, Segoe UI, sans-serif", color=C["text"], size=13),
        margin=dict(l=10, r=10, t=40, b=10), colorway=PALETTE, showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#11112A", bordercolor=C["cyan"], font_color=C["text"]),
        title_font=dict(family="Orbitron, sans-serif", size=14, color=C["cyan"]),
    )
    fig.update_xaxes(gridcolor=C["grid"], zerolinecolor=C["grid"])
    fig.update_yaxes(gridcolor=C["grid"], zerolinecolor=C["grid"])
    return fig


def chart(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=key)


# ---------- cached data / model ----------
@st.cache_data(show_spinner=False)
def _load_data(mtime: float) -> pd.DataFrame:
    return load_dataset(DATA_PATH)


def get_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        with st.spinner("No dataset found - generating a realistic 12-month sample dataset..."):
            save_dataset(generate_dataset())
    return _load_data(DATA_PATH.stat().st_mtime)


@st.cache_resource(show_spinner=False)
def _load_model(mtime: float):
    return load_model()


def get_model():
    """Returns (pipeline, meta). Retrains automatically if the dataset changed."""
    get_data()
    if model_is_stale():
        with st.spinner("Dataset changed - retraining Random Forest model..."):
            ensure_model()
    return _load_model(MODEL_PATH.stat().st_mtime)


def clear_caches() -> None:
    _load_data.clear()
    _load_model.clear()
