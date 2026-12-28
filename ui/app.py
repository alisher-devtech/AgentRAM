import html
import json
import os
import pickle
import sys
import numpy as np
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from memory.memory_manager import AgentMemoryManager
from memory.llm_client import (
    PROVIDER_DEFAULTS,
    compute_context_stats,
    generate_answer,
    get_env_api_key,
)

st.set_page_config(
    page_title="AgentRAM — UET Lahore Memory Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* ───────── Global Light Studio Frame ───────── */
.stApp {
    background: #F8FAFC !important;
    color: #0F172A !important;
}
.block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 1.15rem !important;
    padding-bottom: 2.2rem !important;
    padding-left: 1.8rem !important;
    padding-right: 1.8rem !important;
    max-width: 1260px !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    pointer-events: none !important;
}
header[data-testid="stHeader"] button,
div[data-testid="stSidebarCollapsedControl"],
div[data-testid="collapsedControl"],
button[data-testid="stExpandSidebarButton"],
button[data-testid="stBaseButton-headerNoPadding"] {
    pointer-events: auto !important;
    visibility: visible !important;
    opacity: 1 !important;
}
button[data-testid="stExpandSidebarButton"] {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08) !important;
    color: #0F172A !important;
}
div[data-testid="stDecoration"],
.stDeployButton,
div[data-testid="stAppDeployButton"],
div[data-testid="stMainMenu"],
div[data-testid="stStatusWidget"] {
    display: none !important;
}

/* ───────── Polished Sidebar ───────── */
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.75rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.75rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
    top: 0.65rem !important;
    right: 0.65rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    padding: 0.85rem 0.9rem !important;
    box-shadow: none !important;
}
.sb-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 2px 2px 12px 2px;
    margin-bottom: 12px;
    border-bottom: 1px solid #E2E8F0;
}
.sb-logo {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #2563EB, #0EA5E9);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 10px rgba(37, 99, 235, 0.22);
    flex-shrink: 0;
}
.sb-name {
    font-weight: 800;
    font-size: 15.5px;
    color: #0F172A;
    line-height: 1.15;
    letter-spacing: -0.01em;
}
.sb-tag {
    font-size: 11px;
    color: #64748B;
    font-weight: 500;
}
.sb-sec-title {
    font-size: 10.5px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B;
    margin: 0 0 6px 0;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    margin-top: 4px;
}
.status-live {
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
}
.status-offline {
    background: #FFFFFF;
    color: #475569;
    border: 1px solid #CBD5E1;
}

/* ───────── Light Studio Hero Header ───────── */
.hero-light {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 18px 24px;
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    margin-bottom: 14px;
}
.hero-left {
    display: flex;
    align-items: center;
    gap: 15px;
}
.hero-mark {
    width: 46px;
    height: 46px;
    border-radius: 13px;
    background: linear-gradient(135deg, #EFF6FF, #DBEAFE);
    border: 1px solid #BFDBFE;
    color: #1D4ED8;
    font-weight: 900;
    font-size: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.hero-kicker {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #2563EB;
    margin-bottom: 2px;
}
.hero-title {
    font-size: 25px;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.025em;
    margin: 0;
    line-height: 1.15;
}
.hero-sub {
    color: #64748B;
    font-size: 13px;
    margin: 3px 0 0 0;
}
.hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
}
.hchip {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    color: #334155;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
}
.hchip-blue {
    background: #EFF6FF;
    border-color: #BFDBFE;
    color: #1D4ED8;
}
.hchip-green {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #047857;
}

/* ───────── Native st.pills Polish ───────── */
div[data-testid="stButtonGroup"] button {
    border-radius: 999px !important;
    padding: 0.48rem 1.05rem !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    border: 1px solid #CBD5E1 !important;
    background: #FFFFFF !important;
    color: #334155 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
    transition: all 0.15s ease !important;
}
div[data-testid="stButtonGroup"] button:hover {
    border-color: #60A5FA !important;
    background: #EFF6FF !important;
    color: #1D4ED8 !important;
}
div[data-testid="stButtonGroup"] button[kind="pillsActive"],
div[data-testid="stButtonGroup"] button[aria-pressed="true"] {
    background: #2563EB !important;
    border-color: #2563EB !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28) !important;
}

/* ───────── KPI Strip ───────── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 13px 16px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.035);
    display: flex;
    flex-direction: column;
    gap: 2px;
}
.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.kpi-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
}
.kpi-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: var(--accent, #2563EB);
}
.kpi-value {
    font-size: 24px;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.kpi-denom {
    font-size: 14px;
    color: #94A3B8;
    font-weight: 600;
}
.kpi-meta {
    font-size: 11.5px;
    color: #64748B;
}

/* ───────── Native Bordered Containers → Clean White Cards ───────── */
div[data-testid="stMain"] div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 16px 18px !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.035) !important;
}

/* Card Header inside Containers */
.card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 10px;
    margin-bottom: 10px;
    border-bottom: 1px solid #F1F5F9;
}
.card-title {
    font-size: 14px;
    font-weight: 800;
    color: #0F172A;
    margin: 0;
}
.card-sub {
    font-size: 12px;
    color: #64748B;
    margin: 0;
}

/* Pills & Tags */
.pill {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 999px;
    margin-right: 4px;
    white-space: nowrap;
}
.pill-blue { background: #EFF6FF; color: #1D4ED8; border: 1px solid #DBEAFE; }
.pill-green { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.pill-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.pill-slate { background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; }
.pill-rose { background: #FFF1F2; color: #BE123C; border: 1px solid #FECDD3; }

/* Compression Bar */
.cmp-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 14px;
    margin: 10px 0;
}
.cmp-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 7px;
    font-size: 12px;
    font-weight: 700;
    color: #334155;
}
.bar-row {
    display: grid;
    grid-template-columns: 112px 1fr 94px;
    align-items: center;
    gap: 10px;
    margin: 5px 0;
    font-size: 12px;
    color: #475569;
    font-weight: 600;
}
.bar-track {
    height: 10px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill-full {
    height: 100%;
    width: 100%;
    background: #94A3B8;
    border-radius: 999px;
}
.bar-fill-ram {
    height: 100%;
    min-width: 2%;
    background: linear-gradient(90deg, #2563EB, #10B981);
    border-radius: 999px;
}

/* Answer & Result Cards */
.answer-box {
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-left: 3px solid #10B981;
    border-radius: 10px;
    padding: 12px 14px;
    color: #064E3B;
    font-size: 13.5px;
    line-height: 1.5;
    margin: 8px 0 4px 0;
}
.answer-offline {
    background: #EFF6FF;
    border-color: #BFDBFE;
    border-left-color: #2563EB;
    color: #1E3A8A;
}
.answer-err {
    background: #FFF1F2;
    border-color: #FECDD3;
    border-left-color: #E11D48;
    color: #881337;
}
.match-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 8px;
    font-size: 12.5px;
    color: #334155;
    line-height: 1.45;
}

/* Compare Method Header */
.method-head {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid var(--mcolor, #2563EB);
    border-radius: 12px;
    padding: 11px 13px;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.method-name { font-size: 14px; font-weight: 800; color: #0F172A; }
.method-sub { font-size: 11px; color: #64748B; }
.method-stat { text-align: right; }
.method-ms { font-size: 16px; font-weight: 800; color: #0F172A; }
.method-rec { font-size: 11px; font-weight: 700; color: var(--mcolor, #2563EB); }

/* Balanced 2-Column Queue Grid */
.q-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
}
.q-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 9px 11px;
    font-size: 12px;
    color: #334155;
    line-height: 1.4;
}
.q-top {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
}
.q-id {
    background: #0F172A;
    color: #FFFFFF;
    font-size: 10.5px;
    font-weight: 700;
    padding: 1px 7px;
    border-radius: 6px;
}

/* Histogram Bars */
.hist-row {
    display: grid;
    grid-template-columns: 44px 1fr 32px;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 12px;
    font-weight: 600;
    color: #475569;
}
.hist-track {
    height: 10px;
    background: #EEF2F7;
    border-radius: 999px;
    overflow: hidden;
}
.hist-fill {
    height: 100%;
    background: linear-gradient(90deg, #2563EB, #38BDF8);
    border-radius: 999px;
}

/* Timeline Rows */
.tl-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 3px solid var(--tcolor, #2563EB);
    border-radius: 10px;
    margin-bottom: 8px;
    font-size: 13px;
    color: #1E293B;
}
.tl-step {
    font-size: 11px;
    font-weight: 800;
    color: #64748B;
    min-width: 54px;
}

/* Empty State */
.empty-state {
    text-align: center;
    padding: 28px 16px;
    color: #64748B;
    font-size: 13px;
}
.empty-title {
    font-size: 14.5px;
    font-weight: 700;
    color: #0F172A;
    margin: 4px 0 3px 0;
}

/* Recommendation Grid */
.rec-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.rec-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid var(--rcolor, #2563EB);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.035);
}
.rec-title { font-size: 13.5px; font-weight: 800; color: #0F172A; margin-bottom: 3px; }
.rec-body { font-size: 12.5px; color: #475569; line-height: 1.45; }

/* Consistent Inputs & Buttons */
div.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    border: 1px solid #CBD5E1 !important;
}
div.stButton > button[kind="primary"] {
    background: #2563EB !important;
    border: 1px solid #2563EB !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    box-shadow: 0 3px 10px rgba(37, 99, 235, 0.24) !important;
}
div.stButton > button[kind="primary"]:hover {
    background: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
}
div[data-baseweb="input"],
div[data-baseweb="select"] > div,
textarea {
    border-radius: 10px !important;
}

@media (max-width: 960px) {
    .hero-light { flex-wrap: wrap; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .q-grid { grid-template-columns: 1fr; }
    .rec-grid { grid-template-columns: 1fr; }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_dataset():
    with open(os.path.join(ROOT_DIR, "data", "metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(os.path.join(ROOT_DIR, "data", "queries.json"), "r", encoding="utf-8") as f:
        queries = json.load(f)
    with open(os.path.join(ROOT_DIR, "data", "text_encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)
    embeddings = np.load(os.path.join(ROOT_DIR, "data", "embeddings.npz"))
    return metadata, queries, encoder, embeddings


def encode_text(text, encoder, dim):
    tfidf_vec = encoder["vectorizer"].transform([text])
    vec_full = encoder["svd"].transform(tfidf_vec)[0]
    vec = vec_full[:dim].astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec


def build_manager(metadata, embeddings, dim, max_memories, recent_cap):
    mgr = AgentMemoryManager(
        max_memories=max_memories,
        recent_capacity=recent_cap,
        num_tables=12,
        num_bits=6 if len(metadata) < 1000 else 8,
    )
    vecs = embeddings[f"mem_{dim}"]
    limit = min(max_memories, len(metadata))
    ids = [metadata[i]["id"] for i in range(limit)]
    texts = [metadata[i]["text"] for i in range(limit)]
    imps = [metadata[i]["importance"] for i in range(limit)]
    mgr.load_initial(ids, texts, vecs[:limit], imps)
    return mgr


metadata, queries, encoder, embeddings = load_dataset()
actual_max_dim = int(embeddings["mem_384"].shape[1])
total_dataset_len = len(metadata)

# ───────────────────────── SIDEBAR ─────────────────────────
with st.sidebar:
    st.markdown(
        """
<div class="sb-brand">
<div class="sb-logo">A</div>
<div>
<div class="sb-name">AgentRAM</div>
<div class="sb-tag">UET Lahore · Pure DSA</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<div class="sb-sec-title">Engine Controls</div>', unsafe_allow_html=True)
        dim = st.selectbox(
            "Vector Dimensions",
            [8, 32, 64, 128, 384],
            index=4,
            format_func=lambda d: f"{min(d, actual_max_dim)}D (max)" if d == 384 else f"{min(d, actual_max_dim)}D",
        )
        max_memories = st.slider(
            "AVL Capacity",
            min_value=20,
            max_value=total_dataset_len,
            value=total_dataset_len,
            step=10,
            help=f"Bounded by official UET Lahore records ({total_dataset_len}).",
        )
        recent_cap = st.slider("Circular Queue Size", 3, 25, 8)
        top_k = st.slider("Top-K Results", 1, 10, 4)
        reset_btn = st.button("Reset Memory Store", width="stretch")

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="sb-sec-title">Gemini API (Optional)</div>', unsafe_allow_html=True)
        default_model = PROVIDER_DEFAULTS["Gemini"]
        env_key = get_env_api_key("Gemini")
        api_key = st.text_input(
            "API Key",
            value=env_key,
            type="password",
            placeholder="Leave blank for offline",
            help="Session only — never saved to disk.",
        )
        model_name = st.text_input(
            "Model Name",
            value=default_model,
            key="model_Gemini",
        )
        if api_key.strip():
            provider = "Gemini"
            st.markdown('<span class="status-pill status-live">● Gemini Ready</span>', unsafe_allow_html=True)
        else:
            provider = "Offline Preview (No API)"
            st.markdown('<span class="status-pill status-offline">○ Offline Preview</span>', unsafe_allow_html=True)

# ───────────────────────── STATE INIT ─────────────────────────
config_key = (dim, max_memories, recent_cap)
if "manager" not in st.session_state or st.session_state.get("config_key") != config_key or reset_btn:
    st.session_state["manager"] = build_manager(metadata, embeddings, dim, max_memories, recent_cap)
    st.session_state["config_key"] = config_key
    st.session_state["chat_log"] = []
    st.session_state["compare_out"] = None
    st.session_state["compare_q"] = ""

if st.session_state.get("flash_msg"):
    kind, msg = st.session_state.pop("flash_msg")
    st.toast(msg, icon="✅" if kind == "ok" else "⚠️")

mgr = st.session_state["manager"]
est_total_tokens = max(1, mgr.get_total_stored_chars() // 4)
is_live_ready = provider == "Gemini" and bool(api_key.strip())
mode_chip_cls = "hchip hchip-green" if is_live_ready else "hchip"
mode_chip_txt = "● Gemini Live" if is_live_ready else "○ Offline Mode"

# ───────────────────────── LIGHT HEADER ─────────────────────────
st.markdown(
    f"""
<div class="hero-light">
<div class="hero-left">
<div class="hero-mark">A</div>
<div>
<div class="hero-kicker">DSA Theory Final Project · UET Lahore</div>
<h1 class="hero-title">AgentRAM</h1>
<p class="hero-sub">From-scratch bounded vector search &amp; memory engine with AVL eviction, Circular Queue, LSH, and KD-Tree.</p>
</div>
</div>
<div class="hero-chips">
<span class="hchip hchip-blue">{len(mgr.memories)} Records</span>
<span class="hchip">{min(dim, actual_max_dim)}D Vectors</span>
<span class="hchip">Top-{top_k}</span>
<span class="{mode_chip_cls}">{mode_chip_txt}</span>
</div>
</div>
""",
    unsafe_allow_html=True,
)

# ───────────────────────── PILL NAVIGATION ─────────────────────────
NAV_ITEMS = [
    "💬 AI Chat",
    "⚖️ Compare Indexes",
    "🧠 Memory Internals",
    "⏪ History & Undo",
    "📊 Benchmarks",
]
active_page = st.pills(
    "Navigation",
    NAV_ITEMS,
    default=NAV_ITEMS[0],
    selection_mode="single",
    required=True,
    label_visibility="collapsed",
    key="main_nav_pills",
)

# ───────────────────────── LIVE KPI STRIP ─────────────────────────
st.markdown(
    f"""
<div class="kpi-grid">
<div class="kpi-card">
<div class="kpi-top"><span class="kpi-label">External Memory</span><span class="kpi-dot" style="--accent:#2563EB;"></span></div>
<div class="kpi-value">{len(mgr.memories)} <span class="kpi-denom">/ {mgr.max_memories}</span></div>
<div class="kpi-meta">~{est_total_tokens:,} tokens stored</div>
</div>
<div class="kpi-card">
<div class="kpi-top"><span class="kpi-label">Circular Queue</span><span class="kpi-dot" style="--accent:#0EA5E9;"></span></div>
<div class="kpi-value">{mgr.recent_queue.size()} <span class="kpi-denom">/ {mgr.recent_queue.capacity}</span></div>
<div class="kpi-meta">Recent buffer</div>
</div>
<div class="kpi-card">
<div class="kpi-top"><span class="kpi-label">AVL Evictions</span><span class="kpi-dot" style="--accent:#D97706;"></span></div>
<div class="kpi-value">{len(mgr.evicted_log)}</div>
<div class="kpi-meta">Lowest-importance pruned</div>
</div>
<div class="kpi-card">
<div class="kpi-top"><span class="kpi-label">Reasoning Steps</span><span class="kpi-dot" style="--accent:#059669;"></span></div>
<div class="kpi-value">{mgr.history.size()}</div>
<div class="kpi-meta">LinkedList + Stack</div>
</div>
</div>
""",
    unsafe_allow_html=True,
)

# ═════════════════════════ PAGE 1: AI CHAT ═════════════════════════
if active_page == "💬 AI Chat":
    with st.container(border=True):
        st.markdown(
            '<div class="card-head"><div><div class="card-title">Query External Memory</div>'
            '<div class="card-sub">Retrieve Top-K official UET Lahore records and inspect token savings.</div></div>'
            '<span class="pill pill-blue">RAG Compression</span></div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns([2, 1.5, 1.3])
        with c1:
            selected_method = st.selectbox("Retrieval Index", ["KD-Tree", "Brute Force", "LSH"])
        with c2:
            save_importance = st.slider("Q&A Importance", 1, 10, 7)
        with c3:
            st.write("")
            auto_store = st.checkbox("Auto-save Q&A", value=True)

        q_mode = st.radio(
            "Question Source",
            ["🔥 Most Asked Questions", "✍️ Custom Question"],
            horizontal=True,
            key="chat_q_mode",
        )
        most_asked_qs = [q["question"] for q in queries]
        if q_mode == "🔥 Most Asked Questions":
            chat_question = st.selectbox(
                "Official UET Lahore FAQ",
                most_asked_qs,
                key="chat_sample_select",
            )
            source_badge = '<span class="pill pill-green">Official UET FAQ</span>'
        else:
            chat_question = st.text_input(
                "Your UET Lahore Question",
                value="What are the hostel facilities at UET Lahore?",
                key="chat_custom_input",
            )
            source_badge = '<span class="pill pill-blue">Custom Question</span>'

        st.markdown(
            f'<div style="margin:-2px 0 8px 0;">{source_badge}'
            f'<span class="pill pill-slate">Will send: {html.escape(chat_question[:90])}{"…" if len(chat_question) > 90 else ""}</span></div>',
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([1.4, 1.0, 3.6])
        with b1:
            ask_btn = st.button("Retrieve & Ask", type="primary", width="stretch")
        with b2:
            clear_btn = st.button("Clear Chat", width="stretch")

    if clear_btn:
        st.session_state["chat_log"] = []
        st.rerun()

    if ask_btn and chat_question.strip():
        q_vec = encode_text(chat_question, encoder, dim)
        raw_results, elapsed_ms = mgr.query_index(
            selected_method, q_vec, k=top_k, query_text=chat_question, record_history=True
        )
        retrieved_mems = []
        for dist, mem_id in raw_results:
            mem = mgr.memories.get(mem_id)
            if mem is not None:
                retrieved_mems.append({
                    "id": mem["id"],
                    "importance": mem["importance"],
                    "text": mem["text"],
                    "dist": dist,
                })
        stats = compute_context_stats(
            chat_question,
            retrieved_mems,
            total_memories_count=len(mgr.memories),
            total_stored_chars=mgr.get_total_stored_chars(),
        )
        with st.spinner(f"Calling {provider}..."):
            ai_res, ai_err = generate_answer(
                provider=provider,
                prompt=stats["prompt"],
                retrieved_memories=retrieved_mems,
                api_key=api_key,
                model=model_name,
            )

        if ai_err:
            answer_text, actual_prompt_tokens = "", None
            mode_label, badge_label = "error", f"{provider} · Error"
        else:
            answer_text = ai_res["text"]
            actual_prompt_tokens = ai_res.get("prompt_tokens")
            mode_label = ai_res.get("mode", "offline")
            badge_label = "LIVE · Gemini" if mode_label == "live" else "OFFLINE PREVIEW"

        stored_id, evicted_id, save_note = None, None, ""
        ans_lower = answer_text.lower()
        is_refusal = any(
            p in ans_lower
            for p in (
                "not contain the answer",
                "not contained in the",
                "answer is not provided",
                "do not contain",
                "does not contain",
                "not mentioned in the",
            )
        )
        if auto_store and not ai_err:
            if mode_label == "live" and not is_refusal:
                mem_entry = f"[Chat] Q: {chat_question.strip()} A: {answer_text[:500]}"
                mem_vec = encode_text(mem_entry, encoder, dim)
                stored_id, evicted_id = mgr.add_memory(mem_entry, mem_vec, importance=save_importance)
            elif mode_label != "live":
                save_note = "Skipped auto-save (offline preview)"
            else:
                save_note = "Skipped auto-save (answer not in context)"

        st.session_state["chat_log"].append({
            "question": chat_question.strip(),
            "answer": answer_text,
            "mode_label": mode_label,
            "badge_label": badge_label,
            "method": selected_method,
            "elapsed_ms": elapsed_ms,
            "stats": stats,
            "actual_prompt_tokens": actual_prompt_tokens,
            "retrieved": retrieved_mems,
            "stored_id": stored_id,
            "evicted_id": evicted_id,
            "save_note": save_note,
            "error": ai_err,
        })
        if evicted_id is not None:
            st.session_state["flash_msg"] = ("warn", f"Saved #{stored_id} · AVL evicted #{evicted_id}")
        elif stored_id is not None:
            st.session_state["flash_msg"] = ("ok", f"Saved as memory #{stored_id}")
        st.rerun()

    if len(st.session_state["chat_log"]) == 0:
        with st.container(border=True):
            st.markdown(
                '<div class="empty-state">'
                '<div style="font-size:26px;">⚡</div>'
                '<div class="empty-title">Ready to search UET Lahore memory</div>'
                '<div>Click <b>Retrieve &amp; Ask</b> to see payload compression, the assembled prompt, and AVL updates.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
    else:
        for entry in reversed(st.session_state["chat_log"]):
            s = entry["stats"]
            used_tok = entry["actual_prompt_tokens"] if entry["actual_prompt_tokens"] is not None else s["retrieved_tokens"]
            used_tag = f"{used_tok:,} tok (API)" if entry["actual_prompt_tokens"] is not None else f"~{used_tok:,} tok"
            ram_pct = max(2.0, min(100.0, (used_tok / max(1, s["full_tokens"])) * 100.0))

            if entry["mode_label"] == "live":
                mode_pill = f'<span class="pill pill-green">{html.escape(entry["badge_label"])}</span>'
                ans_cls = "answer-box"
                ans_content = html.escape(entry["answer"]).replace("\n", "<br>")
            elif entry["mode_label"] == "error":
                mode_pill = f'<span class="pill pill-rose">{html.escape(entry["badge_label"])}</span>'
                ans_cls = "answer-box answer-err"
                ans_content = html.escape(entry["error"] or "API Error")
            else:
                mode_pill = '<span class="pill pill-blue">OFFLINE PREVIEW</span>'
                ans_cls = "answer-box answer-offline"
                ans_content = html.escape(entry["answer"]).replace("\n", "<br>")

            meta_pills = ""
            if entry["stored_id"] is not None:
                meta_pills = f'<span class="pill pill-green">Saved #{entry["stored_id"]}</span>'
                if entry["evicted_id"] is not None:
                    meta_pills += f'<span class="pill pill-amber">AVL Evicted #{entry["evicted_id"]}</span>'
            elif entry.get("save_note"):
                meta_pills = f'<span class="pill pill-slate">{html.escape(entry["save_note"])}</span>'

            with st.container(border=True):
                st.markdown(
                    f'<div class="card-head">'
                    f'<div class="card-title">Q: {html.escape(entry["question"])}</div>'
                    f'<div>{mode_pill}<span class="pill pill-slate">{html.escape(entry["method"])} · {entry["elapsed_ms"]:.2f} ms</span></div>'
                    f'</div>'
                    f'<div class="cmp-box">'
                    f'<div class="cmp-header"><span>Payload Compression</span><span class="pill pill-green">−{s["reduction_pct"]:.1f}% saved</span></div>'
                    f'<div class="bar-row"><span>All ({s["full_memory_count"]} items)</span><div class="bar-track"><div class="bar-fill-full"></div></div><span style="text-align:right;">~{s["full_tokens"]:,} tok</span></div>'
                    f'<div class="bar-row"><span>Top-{s["retrieved_count"]} (RAM)</span><div class="bar-track"><div class="bar-fill-ram" style="width:{ram_pct:.1f}%;"></div></div><span style="text-align:right;color:#047857;">{used_tag}</span></div>'
                    f'</div>'
                    f'<div class="{ans_cls}">{ans_content}</div>'
                    f'<div style="margin-top:6px;">{meta_pills}</div>',
                    unsafe_allow_html=True,
                )
                e1, e2 = st.columns(2)
                with e1:
                    with st.expander("Prompt sent to Gemini"):
                        st.code(s["prompt"], language="text")
                with e2:
                    with st.expander(f"Retrieved records ({len(entry['retrieved'])})"):
                        if not entry["retrieved"]:
                            st.info(f"No matches returned by {entry['method']}.")
                        for rank, rm in enumerate(entry["retrieved"], start=1):
                            st.markdown(
                                f'<div class="match-card">'
                                f'<span class="pill pill-blue">#{rank}</span>'
                                f'<span class="pill pill-slate">ID {rm["id"]}</span>'
                                f'<span class="pill pill-amber">Imp {rm["importance"]}</span>'
                                f'<span class="pill pill-green">Dist {rm["dist"]:.4f}</span>'
                                f'<div style="margin-top:5px;">{html.escape(rm["text"])}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

# ═════════════════════════ PAGE 2: COMPARE INDEXES ═════════════════════════
elif active_page == "⚖️ Compare Indexes":
    with st.container(border=True):
        st.markdown(
            '<div class="card-head"><div><div class="card-title">Side-by-Side Index Comparison</div>'
            '<div class="card-sub">Run the same query across Brute Force, KD-Tree, and LSH simultaneously.</div></div>'
            '<span class="pill pill-blue">Pure DSA</span></div>',
            unsafe_allow_html=True,
        )
        cmp_mode = st.radio(
            "Question Source",
            ["🔥 Most Asked Questions", "✍️ Custom Question"],
            horizontal=True,
            key="cmp_q_mode",
        )
        if cmp_mode == "🔥 Most Asked Questions":
            query_text = st.selectbox(
                "Official UET Lahore FAQ",
                [q["question"] for q in queries],
                key="cmp_sample_select",
            )
            cmp_badge = '<span class="pill pill-green">Official UET FAQ</span>'
        else:
            query_text = st.text_input(
                "Your UET Lahore Question",
                value="What are the hostel facilities at UET Lahore?",
                key="cmp_custom_input",
            )
            cmp_badge = '<span class="pill pill-blue">Custom Question</span>'

        st.markdown(
            f'<div style="margin:-2px 0 8px 0;">{cmp_badge}'
            f'<span class="pill pill-slate">Will search: {html.escape(query_text[:90])}{"…" if len(query_text) > 90 else ""}</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Search All 3 Indexes", type="primary"):
            q_vec = encode_text(query_text, encoder, dim)
            st.session_state["compare_out"] = mgr.query_all(q_vec, k=top_k, query_text=query_text)
            st.session_state["compare_q"] = query_text
            st.rerun()

    out = st.session_state.get("compare_out")
    if out is None:
        with st.container(border=True):
            st.markdown(
                '<div class="empty-state">'
                '<div style="font-size:26px;">⚖️</div>'
                '<div class="empty-title">No comparison run yet</div>'
                '<div>Pick a UET Lahore question above and run all 3 indexes side by side.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
    else:
        c1, c2, c3 = st.columns(3)
        specs = [
            ("Brute Force", "Quickselect + Merge Sort", out["brute_force"], out["timings_ms"]["brute_force"], 1.0, "#2563EB", c1),
            ("KD-Tree", "Exact Backtracking", out["kd_tree"], out["timings_ms"]["kd_tree"], out["recall"]["kd_tree"], "#059669", c2),
            ("LSH", "LinkedList Hash Buckets", out["lsh"], out["timings_ms"]["lsh"], out["recall"]["lsh"], "#EA580C", c3),
        ]
        for name, sub, items, ms, rec, color, col in specs:
            with col:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="method-head" style="--mcolor:{color};">'
                        f'<div><div class="method-name">{name}</div><div class="method-sub">{sub}</div></div>'
                        f'<div class="method-stat"><div class="method-ms">{ms:.3f} ms</div><div class="method-rec">Recall {rec:.2f}</div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if len(items) == 0:
                        msg = "No candidate matches in LSH buckets." if name == "LSH" else f"No matching records found by {name}."
                        st.info(msg)
                    for rank, (dist, mem_id) in enumerate(items, start=1):
                        mem = mgr.memories.get(mem_id)
                        if mem is not None:
                            snippet = html.escape(mem["text"][:165]) + ("…" if len(mem["text"]) > 165 else "")
                            st.markdown(
                                f'<div class="match-card">'
                                f'<span class="pill pill-blue">#{rank}</span>'
                                f'<span class="pill pill-slate">ID {mem_id}</span>'
                                f'<span class="pill pill-amber">Imp {mem["importance"]}</span>'
                                f'<span class="pill pill-green">{dist:.4f}</span>'
                                f'<div style="margin-top:6px;">{snippet}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

# ═════════════════════════ PAGE 3: MEMORY INTERNALS ═════════════════════════
elif active_page == "🧠 Memory Internals":
    # Row 1: Balanced Insert Card + Counting Sort Card
    r1_l, r1_r = st.columns([1.05, 1.0])
    with r1_l:
        with st.container(border=True):
            st.markdown(
                '<div class="card-head"><div><div class="card-title">Insert New Memory</div>'
                '<div class="card-sub">Added to all 3 indexes, Circular Queue, and AVL Tree.</div></div>'
                '<span class="pill pill-blue">AVL-Bounded</span></div>',
                unsafe_allow_html=True,
            )
            new_text = st.text_area(
                "Memory text",
                value="UET Lahore CS Department offers BS, MS, and PhD programs with a strict 75% attendance policy.",
                height=118,
                label_visibility="collapsed",
            )
            sl_col, bt_col = st.columns([2.2, 1.1])
            with sl_col:
                new_imp = st.slider("Importance (1 = low, 10 = critical)", 1, 10, 8)
            with bt_col:
                st.write("")
                add_btn = st.button("Add Memory", type="primary", width="stretch")

            if add_btn and new_text.strip():
                vec = encode_text(new_text, encoder, dim)
                new_id, evicted_id = mgr.add_memory(new_text.strip(), vec, importance=new_imp)
                if evicted_id is not None:
                    st.session_state["flash_msg"] = ("warn", f"Added #{new_id} · AVL evicted #{evicted_id}")
                else:
                    st.session_state["flash_msg"] = ("ok", f"Added memory #{new_id}")
                st.rerun()

    with r1_r:
        grouped = mgr.group_by_importance()
        counts = {level: 0 for level in range(1, 11)}
        for mem in grouped:
            lvl = mem["importance"]
            if lvl in counts:
                counts[lvl] += 1
        max_c = max(counts.values()) if counts else 1
        hist_html = "".join(
            f'<div class="hist-row">'
            f'<span>Imp {lvl}</span>'
            f'<div class="hist-track"><div class="hist-fill" style="width:{(counts[lvl]/max(1,max_c))*100:.1f}%;"></div></div>'
            f'<span style="text-align:right;color:#0F172A;">{counts[lvl]}</span>'
            f'</div>'
            for lvl in range(1, 11)
        )
        with st.container(border=True):
            st.markdown(
                f'<div class="card-head"><div><div class="card-title">Importance Distribution</div>'
                f'<div class="card-sub">Grouped in O(n + 10) time across levels 1–10.</div></div>'
                f'<span class="pill pill-blue">Counting Sort</span></div>'
                f'{hist_html}',
                unsafe_allow_html=True,
            )

    # Row 2: Balanced 2-col Recent Buffer Grid + AVL Eviction Log
    r2_l, r2_r = st.columns([1.35, 0.85])
    with r2_l:
        recent_list = mgr.get_recent_memories()
        if not recent_list:
            q_html = '<div class="empty-state">Queue is empty.</div>'
        else:
            cards = "".join(
                f'<div class="q-card">'
                f'<div class="q-top"><span class="q-id">#{mem["id"]}</span><span class="pill pill-amber">Imp {mem["importance"]}</span></div>'
                f'<div>{html.escape(mem["text"][:92])}{"…" if len(mem["text"]) > 92 else ""}</div>'
                f'</div>'
                for mem in reversed(recent_list)
            )
            q_html = f'<div class="q-grid">{cards}</div>'
        with st.container(border=True):
            st.markdown(
                f'<div class="card-head"><div><div class="card-title">Recent Buffer</div>'
                f'<div class="card-sub">Fixed-capacity FIFO ring buffer.</div></div>'
                f'<span class="pill pill-slate">Circular Queue · {mgr.recent_queue.size()}/{mgr.recent_queue.capacity}</span></div>'
                f'{q_html}',
                unsafe_allow_html=True,
            )

    with r2_r:
        if not mgr.evicted_log:
            ev_html = (
                '<div class="empty-state" style="padding:32px 12px;">'
                '<div style="font-size:22px;">🌳</div>'
                '<div class="empty-title">No evictions yet</div>'
                '<div>Insert when full to watch the AVL Tree prune the lowest-importance item in O(log n).</div>'
                '</div>'
            )
        else:
            ev_html = "".join(
                f'<div class="match-card">'
                f'<span class="pill pill-amber">Evicted #{ev["id"]}</span>'
                f'<span class="pill pill-slate">Imp {ev["importance"]}</span>'
                f'<div style="margin-top:4px;">{html.escape(ev["text"][:95])}{"…" if len(ev["text"]) > 95 else ""}</div>'
                f'</div>'
                for ev in reversed(mgr.evicted_log[-6:])
            )
        with st.container(border=True):
            st.markdown(
                f'<div class="card-head"><div><div class="card-title">AVL Eviction Log</div>'
                f'<div class="card-sub">Removed from all 3 indexes on overflow.</div></div>'
                f'<span class="pill pill-amber">{len(mgr.evicted_log)} total</span></div>'
                f'{ev_html}',
                unsafe_allow_html=True,
            )

# ═════════════════════════ PAGE 4: HISTORY & UNDO ═════════════════════════
elif active_page == "⏪ History & Undo":
    with st.container(border=True):
        h1, h2 = st.columns([3.8, 1.2])
        with h1:
            st.markdown(
                f'<div class="card-title" style="font-size:15px;">Reasoning Timeline &amp; Rollback</div>'
                f'<div style="margin-top:6px;">'
                f'<span class="pill pill-blue">LinkedList: {mgr.history.size()} nodes</span>'
                f'<span class="pill pill-green">Undo Stack: {mgr.history.undo_stack.size()}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with h2:
            undo_btn = st.button("↩ Undo Last Step", type="primary", width="stretch")

    if undo_btn:
        undone = mgr.undo_last_action()
        if undone is None:
            st.session_state["flash_msg"] = ("warn", "Undo stack is empty.")
        else:
            extra = undone.get("extra") or {}
            if extra.get("evicted_snapshot") is not None:
                ev_id = extra["evicted_snapshot"]["id"]
                st.session_state["flash_msg"] = ("ok", f"Undid Step {undone['step']} · Restored #{ev_id}")
            else:
                st.session_state["flash_msg"] = ("ok", f"Undid Step {undone['step']} ({undone['action']})")
        st.rerun()

    timeline = mgr.history.get_timeline()
    with st.container(border=True):
        if not timeline:
            st.markdown(
                '<div class="empty-state">'
                '<div style="font-size:26px;">⏪</div>'
                '<div class="empty-title">No steps recorded yet</div>'
                '<div>Run a search or insert a memory to populate the LinkedList timeline and Undo Stack.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            rows = "".join(
                f'<div class="tl-row" style="--tcolor:{"#059669" if step["action"]=="ADD" else "#2563EB"};">'
                f'<span class="tl-step">STEP {step["step"]}</span>'
                f'<span class="pill {"pill-green" if step["action"]=="ADD" else "pill-blue"}">{html.escape(step["action"])}</span>'
                f'<span>{html.escape(step["description"])}</span>'
                f'</div>'
                for step in reversed(timeline)
            )
            st.markdown(rows, unsafe_allow_html=True)

# ═════════════════════════ PAGE 5: BENCHMARKS ═════════════════════════
elif active_page == "📊 Benchmarks":
    results_path = os.path.join(ROOT_DIR, "benchmark", "results.json")
    plots_dir = os.path.join(ROOT_DIR, "benchmark", "plots")

    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            bench = json.load(f)

        st.markdown(
            """
<div class="rec-grid">
<div class="rec-card" style="--rcolor:#2563EB;">
<div class="rec-title">Brute Force</div>
<div class="rec-body">Lowest RAM (40.7 KB at N=290) and guaranteed <b>1.00 exact Recall@5</b>.</div>
</div>
<div class="rec-card" style="--rcolor:#059669;">
<div class="rec-title">KD-Tree</div>
<div class="rec-body">Exact <b>1.00 Recall@5</b> everywhere; edges Brute Force at low dimensions (8D).</div>
</div>
<div class="rec-card" style="--rcolor:#EA580C;">
<div class="rec-title">LSH (LinkedList Buckets)</div>
<div class="rec-body"><b>3.1× faster</b> at N=290 (32D) with 0.96 Recall@5, trading RAM for speed.</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True):
                st.image(os.path.join(plots_dir, "time_vs_n.png"), width="stretch")
            with st.container(border=True):
                st.image(os.path.join(plots_dir, "memory_vs_n.png"), width="stretch")
            with st.container(border=True):
                st.image(os.path.join(plots_dir, "time_vs_dim.png"), width="stretch")
        with p2:
            with st.container(border=True):
                st.image(os.path.join(plots_dir, "recall_vs_n.png"), width="stretch")
            with st.container(border=True):
                st.image(os.path.join(plots_dir, "recall_vs_dim.png"), width="stretch")

        with st.expander("View raw benchmark data (results.json)"):
            st.json(bench)
    else:
        st.warning("Run `benchmark/run_benchmarks.py` first to generate results and plots.")
