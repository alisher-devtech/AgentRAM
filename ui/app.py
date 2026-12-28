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
    page_title="AgentRAM — AI Memory Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Tight, polished page frame */
.block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 1.25rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: visible !important;
}
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
.stDeployButton,
div[data-testid="stStatusWidget"] {
    display: none !important;
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
}
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 0 14px 0;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 14px;
}
.sidebar-logo {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.sidebar-title {
    font-weight: 800;
    font-size: 16px;
    color: #0F172A;
    line-height: 1.1;
}
.sidebar-sub {
    font-size: 11px;
    color: #64748B;
}
.sidebar-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B;
    margin: 10px 0 6px 0;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin-top: 6px;
}
.status-live {
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
}
.status-offline {
    background: #F1F5F9;
    color: #475569;
    border: 1px solid #CBD5E1;
}

/* Hero Banner */
.hero {
    background: linear-gradient(125deg, #0F172A 0%, #1E293B 55%, #312E81 100%);
    border-radius: 16px;
    padding: 22px 28px;
    color: #FFFFFF;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
    margin-bottom: 16px;
}
.hero-badge {
    display: inline-block;
    background: rgba(99, 102, 241, 0.28);
    border: 1px solid rgba(165, 180, 252, 0.35);
    color: #C7D2FE;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
}
.hero-title {
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.15;
}
.hero-sub {
    color: #CBD5E1;
    font-size: 13.5px;
    margin: 6px 0 0 0;
}
.hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-chip {
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #F8FAFC;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
}

/* KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 18px;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 15px 18px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    border-top: 3px solid var(--accent, #4F46E5);
}
.kpi-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
}
.kpi-value {
    font-size: 26px;
    font-weight: 800;
    color: #0F172A;
    margin: 4px 0 2px 0;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.kpi-meta {
    font-size: 12px;
    color: #64748B;
    font-weight: 500;
}

/* Segmented Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #E9EEF7;
    padding: 5px;
    border-radius: 12px;
    gap: 4px;
    border: 1px solid #DCE3F0;
    margin-bottom: 14px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
    font-size: 13.5px;
    color: #475569;
    background: transparent;
    border: none !important;
    height: auto !important;
}
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important;
    color: #4F46E5 !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Section Card */
.section-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.035);
    margin-bottom: 14px;
}
.section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
}
.section-title {
    font-size: 14px;
    font-weight: 800;
    color: #0F172A;
    margin: 0;
}
.section-tag {
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: #EEF2FF;
    color: #4338CA;
}

/* Context Window Compression Bar */
.cmp-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px 16px;
    margin: 12px 0;
}
.cmp-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    font-size: 12.5px;
    font-weight: 700;
    color: #334155;
}
.cmp-badge {
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
    font-size: 11.5px;
    font-weight: 800;
    padding: 2px 10px;
    border-radius: 999px;
}
.bar-row {
    display: grid;
    grid-template-columns: 118px 1fr 90px;
    align-items: center;
    gap: 10px;
    margin: 6px 0;
    font-size: 12px;
    color: #475569;
    font-weight: 600;
}
.bar-track {
    height: 11px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill-full {
    height: 100%;
    width: 100%;
    background: linear-gradient(90deg, #94A3B8, #64748B);
    border-radius: 999px;
}
.bar-fill-ram {
    height: 100%;
    min-width: 2%;
    background: linear-gradient(90deg, #4F46E5, #10B981);
    border-radius: 999px;
}

/* Badges & Pills */
.pill {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    margin-right: 4px;
}
.pill-indigo { background: #EEF2FF; color: #4338CA; }
.pill-emerald { background: #ECFDF5; color: #047857; }
.pill-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.pill-slate { background: #F1F5F9; color: #334155; }
.pill-rose { background: #FFF1F2; color: #BE123C; border: 1px solid #FECDD3; }

/* Answer & Match Cards */
.answer-box {
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-left: 4px solid #10B981;
    border-radius: 10px;
    padding: 13px 16px;
    color: #064E3B;
    font-size: 14px;
    line-height: 1.5;
    margin: 10px 0 8px 0;
}
.answer-box-offline {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-left: 4px solid #4F46E5;
    color: #1E1B4B;
}
.answer-box-err {
    background: #FFF1F2;
    border: 1px solid #FECDD3;
    border-left: 4px solid #E11D48;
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
.method-head {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 4px solid var(--mcolor, #4F46E5);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.method-name {
    font-size: 14px;
    font-weight: 800;
    color: #0F172A;
}
.method-sub {
    font-size: 11px;
    color: #64748B;
}
.method-stat {
    text-align: right;
}
.method-ms {
    font-size: 17px;
    font-weight: 800;
    color: #0F172A;
}
.method-rec {
    font-size: 11px;
    font-weight: 700;
    color: var(--mcolor, #4F46E5);
}

/* Queue & Timeline Items */
.q-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 9px 11px;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    background: #F8FAFC;
    margin-bottom: 7px;
    font-size: 12.5px;
    color: #334155;
}
.q-id {
    background: #0F172A;
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
    white-space: nowrap;
}
.tl-item {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 11px 14px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid var(--tcolor, #4F46E5);
    border-radius: 10px;
    margin-bottom: 8px;
    font-size: 13px;
    color: #1E293B;
}
.tl-step {
    font-size: 11px;
    font-weight: 800;
    color: #64748B;
    min-width: 56px;
}

/* Counting Sort Histogram */
.hist-row {
    display: grid;
    grid-template-columns: 44px 1fr 34px;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 12px;
    font-weight: 600;
    color: #475569;
}
.hist-track {
    height: 12px;
    background: #EEF2F7;
    border-radius: 999px;
    overflow: hidden;
}
.hist-fill {
    height: 100%;
    background: linear-gradient(90deg, #4F46E5, #06B6D4);
    border-radius: 999px;
}

/* Recommendation Cards */
.rec-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin: 12px 0;
}
.rec-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid var(--rcolor, #4F46E5);
    border-radius: 12px;
    padding: 14px 16px;
}
.rec-title {
    font-size: 13.5px;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 4px;
}
.rec-body {
    font-size: 12px;
    color: #475569;
    line-height: 1.45;
}

/* Button polish */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5, #4338CA) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.28) !important;
}
div.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
}

@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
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
    vec_384 = encoder["svd"].transform(tfidf_vec)[0]
    vec = vec_384[:dim].astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec


def build_manager(metadata, embeddings, dim, max_memories, recent_cap):
    mgr = AgentMemoryManager(
        max_memories=max_memories,
        recent_capacity=recent_cap,
        num_tables=12,
        num_bits=8,
    )
    vecs = embeddings[f"mem_{dim}"]
    limit = min(max_memories, len(metadata))
    ids = [metadata[i]["id"] for i in range(limit)]
    texts = [metadata[i]["text"] for i in range(limit)]
    imps = [metadata[i]["importance"] for i in range(limit)]
    mgr.load_initial(ids, texts, vecs[:limit], imps)
    return mgr


metadata, queries, encoder, embeddings = load_dataset()

# ───────────────────────── SIDEBAR ─────────────────────────
with st.sidebar:
    st.markdown(
        """
<div class="sidebar-brand">
<div class="sidebar-logo">A</div>
<div>
<div class="sidebar-title">AgentRAM</div>
<div class="sidebar-sub">DSA Memory Engine</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-label">Engine Settings</div>', unsafe_allow_html=True)
    dim = st.selectbox("Vector Dimensions", [8, 32, 64, 128, 384], index=4)
    max_memories = st.slider("Capacity (AVL Bound)", 50, 2000, 300, step=50)
    recent_cap = st.slider("Circular Queue Size", 3, 25, 8)
    top_k = st.slider("Top-K Retrieved", 1, 10, 4)
    reset_btn = st.button("Reset Memory Store", width="stretch")

    st.divider()
    st.markdown('<div class="sidebar-label">LLM Provider (Optional)</div>', unsafe_allow_html=True)
    provider = st.selectbox("Provider", list(PROVIDER_DEFAULTS.keys()), index=0)
    default_model = PROVIDER_DEFAULTS[provider]
    api_key = ""
    model_name = default_model

    if provider != "Offline Preview (No API)":
        env_key = get_env_api_key(provider)
        api_key = st.text_input(
            f"{provider} API Key",
            value=env_key,
            type="password",
            help="Stored only in this session — never written to disk.",
        )
        model_name = st.text_input(
            "Model Name",
            value=default_model,
            key=f"model_{provider}",
        )
        if api_key.strip():
            st.markdown(
                f'<span class="status-pill status-live">● Ready: {html.escape(provider)}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill status-offline">○ No key — Offline Preview</span>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<span class="status-pill status-offline">○ Offline Preview Mode</span>',
            unsafe_allow_html=True,
        )

# ───────────────────────── STATE INIT ─────────────────────────
config_key = (dim, max_memories, recent_cap)
if "manager" not in st.session_state or st.session_state.get("config_key") != config_key or reset_btn:
    st.session_state["manager"] = build_manager(metadata, embeddings, dim, max_memories, recent_cap)
    st.session_state["config_key"] = config_key
    st.session_state["chat_log"] = []
    st.session_state["compare_out"] = None
    st.session_state["compare_q"] = ""

if "flash_msg" in st.session_state and st.session_state["flash_msg"]:
    kind, msg = st.session_state.pop("flash_msg")
    st.toast(msg, icon="✅" if kind == "ok" else "⚠️")

mgr = st.session_state["manager"]
total_chars = mgr.get_total_stored_chars()
est_total_tokens = max(1, total_chars // 4)
active_mode_chip = (
    f"● {provider}" if (provider != "Offline Preview (No API)" and api_key.strip()) else "○ Offline Mode"
)

# ───────────────────────── HERO + LIVE KPIs ─────────────────────────
st.markdown(
    f"""
<div class="hero">
<div>
<div class="hero-badge">DSA Final Project · From Scratch</div>
<h1 class="hero-title">AgentRAM</h1>
<p class="hero-sub">External vector memory engine that effectively expands AI context windows using custom DSA.</p>
</div>
<div class="hero-chips">
<span class="hero-chip">{dim}D Vectors</span>
<span class="hero-chip">Top-{top_k} Retrieval</span>
<span class="hero-chip">{html.escape(active_mode_chip)}</span>
</div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="kpi-grid">
<div class="kpi-card" style="--accent:#4F46E5;">
<div class="kpi-label">External Memory</div>
<div class="kpi-value">{len(mgr.memories)} <span style="font-size:15px;color:#94A3B8;font-weight:600;">/ {mgr.max_memories}</span></div>
<div class="kpi-meta">~{est_total_tokens:,} tokens offloaded</div>
</div>
<div class="kpi-card" style="--accent:#0284C7;">
<div class="kpi-label">Circular Queue</div>
<div class="kpi-value">{mgr.recent_queue.size()} <span style="font-size:15px;color:#94A3B8;font-weight:600;">/ {mgr.recent_queue.capacity}</span></div>
<div class="kpi-meta">Most recent buffer</div>
</div>
<div class="kpi-card" style="--accent:#D97706;">
<div class="kpi-label">AVL Evictions</div>
<div class="kpi-value">{len(mgr.evicted_log)}</div>
<div class="kpi-meta">Lowest-importance pruned</div>
</div>
<div class="kpi-card" style="--accent:#059669;">
<div class="kpi-label">Reasoning Steps</div>
<div class="kpi-value">{mgr.history.size()}</div>
<div class="kpi-meta">LinkedList + Stack</div>
</div>
</div>
""",
    unsafe_allow_html=True,
)

# ───────────────────────── TABS ─────────────────────────
tab_chat, tab_cmp, tab_mem, tab_hist, tab_bench = st.tabs([
    "💬 AI Chat",
    "⚖️ Compare Indexes",
    "🧠 Memory Internals",
    "⏪ History & Undo",
    "📊 Benchmarks",
])

# ── TAB 1: AI CHAT & CONTEXT WINDOW SAVINGS ──
with tab_chat:
    st.markdown(
        """
<div class="section-card" style="padding:14px 18px;margin-bottom:12px;">
<div class="section-head" style="margin-bottom:0;">
<div class="section-title">Ask with External Memory</div>
<span class="section-tag">RAG Context Compression</span>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([2, 1.5, 1.5])
    with c1:
        selected_method = st.selectbox("Retrieval Index", ["KD-Tree", "Brute Force", "LSH"])
    with c2:
        save_importance = st.slider("Q&A Importance", 1, 10, 7)
    with c3:
        st.write("")
        auto_store = st.checkbox("Auto-save Q&A to RAM", value=True)

    q_mode = st.radio(
        "Question Source",
        ["✍️ Custom Question", "📚 Sample Question"],
        horizontal=True,
        key="chat_q_mode",
    )

    loaded_sample_qs = []
    seen_sq = set()
    sample_limit = min(len(metadata), max_memories)
    step_sq = max(1, sample_limit // 20)
    for i in range(0, sample_limit, step_sq):
        q_str = metadata[i]["question"]
        if q_str not in seen_sq:
            seen_sq.add(q_str)
            loaded_sample_qs.append(q_str)
        if len(loaded_sample_qs) >= 20:
            break

    if q_mode == "✍️ Custom Question":
        chat_question = st.text_input(
            "Type your custom question",
            value="Who won Super Bowl 50?",
            key="chat_custom_input",
        )
        source_badge = '<span class="pill pill-indigo">Using: Custom Question</span>'
    else:
        chat_question = st.selectbox(
            "Choose a sample question (from loaded memories)",
            loaded_sample_qs,
            key="chat_sample_select",
        )
        source_badge = '<span class="pill pill-emerald">Using: Sample Question (SQuAD)</span>'

    st.markdown(
        f'<div style="margin:-4px 0 8px 0;">{source_badge}'
        f'<span class="pill pill-slate">Will send: {html.escape(chat_question[:90])}{"…" if len(chat_question) > 90 else ""}</span></div>',
        unsafe_allow_html=True,
    )

    b1, b2, _ = st.columns([1.3, 1.0, 3.7])
    with b1:
        ask_btn = st.button("Retrieve & Ask AI", type="primary", width="stretch")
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
            answer_text = ""
            actual_prompt_tokens = None
            mode_label = "error"
            badge_label = f"{provider} · Error"
        else:
            answer_text = ai_res["text"]
            actual_prompt_tokens = ai_res.get("prompt_tokens")
            mode_label = ai_res.get("mode", "offline")
            badge_label = f"LIVE · {provider}" if mode_label == "live" else "OFFLINE PREVIEW"

        stored_id = None
        evicted_id = None
        save_note = ""
        ans_lower = answer_text.lower()
        is_refusal = any(
            phrase in ans_lower
            for phrase in (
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
            st.session_state["flash_msg"] = (
                "warn",
                f"Saved #{stored_id} · AVL evicted #{evicted_id}",
            )
        elif stored_id is not None:
            st.session_state["flash_msg"] = ("ok", f"Saved as memory #{stored_id}")
        st.rerun()

    if len(st.session_state["chat_log"]) == 0:
        st.markdown(
            """
<div class="section-card" style="text-align:center;padding:34px 20px;color:#64748B;">
<div style="font-size:28px;margin-bottom:6px;">⚡</div>
<div style="font-size:15px;font-weight:700;color:#0F172A;">Ready to query</div>
<div style="font-size:13px;margin-top:4px;">Hit <b>Retrieve &amp; Ask AI</b> to inspect token compression, the prompt sent, and live AVL updates.</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        for entry in reversed(st.session_state["chat_log"]):
            s = entry["stats"]
            used_tok = (
                entry["actual_prompt_tokens"]
                if entry["actual_prompt_tokens"] is not None
                else s["retrieved_tokens"]
            )
            used_tag = f"{used_tok:,} tok (API)" if entry["actual_prompt_tokens"] is not None else f"~{used_tok:,} tok"
            ram_pct = max(2.0, min(100.0, (used_tok / max(1, s["full_tokens"])) * 100.0))

            if entry["mode_label"] == "live":
                mode_pill = f'<span class="pill pill-emerald">{html.escape(entry["badge_label"])}</span>'
                ans_cls = "answer-box"
                ans_content = html.escape(entry["answer"]).replace("\n", "<br>")
            elif entry["mode_label"] == "error":
                mode_pill = f'<span class="pill pill-rose">{html.escape(entry["badge_label"])}</span>'
                ans_cls = "answer-box answer-box-err"
                ans_content = html.escape(entry["error"] or "API Error")
            else:
                mode_pill = '<span class="pill pill-indigo">OFFLINE PREVIEW</span>'
                ans_cls = "answer-box answer-box-offline"
                ans_content = html.escape(entry["answer"]).replace("\n", "<br>")

            evict_html = ""
            if entry["stored_id"] is not None:
                if entry["evicted_id"] is not None:
                    evict_html = (
                        f'<div style="margin-top:6px;">'
                        f'<span class="pill pill-emerald">Saved #{entry["stored_id"]}</span>'
                        f'<span class="pill pill-amber">AVL Evicted #{entry["evicted_id"]}</span>'
                        f'</div>'
                    )
                else:
                    evict_html = (
                        f'<div style="margin-top:6px;">'
                        f'<span class="pill pill-emerald">Saved #{entry["stored_id"]}</span>'
                        f'</div>'
                    )
            elif entry.get("save_note"):
                evict_html = (
                    f'<div style="margin-top:6px;">'
                    f'<span class="pill pill-slate">{html.escape(entry["save_note"])}</span>'
                    f'</div>'
                )

            st.markdown(
                f"""
<div class="section-card">
<div class="section-head">
<div style="font-size:15px;font-weight:800;color:#0F172A;">Q: {html.escape(entry['question'])}</div>
<div>
{mode_pill}
<span class="pill pill-slate">{html.escape(entry['method'])} · {entry['elapsed_ms']:.2f} ms</span>
</div>
</div>
<div class="cmp-box">
<div class="cmp-header">
<span>Context Window Compression</span>
<span class="cmp-badge">−{s['reduction_pct']:.1f}% tokens saved</span>
</div>
<div class="bar-row">
<span>All ({s['full_memory_count']} items)</span>
<div class="bar-track"><div class="bar-fill-full"></div></div>
<span style="text-align:right;">~{s['full_tokens']:,} tok</span>
</div>
<div class="bar-row">
<span>Top-{s['retrieved_count']} (RAM)</span>
<div class="bar-track"><div class="bar-fill-ram" style="width:{ram_pct:.1f}%;"></div></div>
<span style="text-align:right;color:#047857;">{used_tag}</span>
</div>
</div>
<div class="{ans_cls}">{ans_content}</div>
{evict_html}
</div>
""",
                unsafe_allow_html=True,
            )

            e1, e2 = st.columns(2)
            with e1:
                with st.expander("Prompt sent to AI"):
                    st.code(s["prompt"], language="text")
            with e2:
                with st.expander(f"Retrieved memories ({len(entry['retrieved'])})"):
                    if len(entry["retrieved"]) == 0:
                        st.info(f"No matches returned by {entry['method']}.")
                    for rank, rm in enumerate(entry["retrieved"], start=1):
                        st.markdown(
                            f"""
<div class="match-card">
<span class="pill pill-indigo">#{rank}</span>
<span class="pill pill-slate">ID {rm['id']}</span>
<span class="pill pill-amber">Imp {rm['importance']}</span>
<span class="pill pill-emerald">Dist {rm['dist']:.4f}</span>
<div style="margin-top:5px;">{html.escape(rm['text'])}</div>
</div>
""",
                            unsafe_allow_html=True,
                        )

# ── TAB 2: COMPARE INDEXES ──
with tab_cmp:
    cmp_mode = st.radio(
        "Question Source",
        ["✍️ Custom Question", "📚 Sample Question"],
        horizontal=True,
        key="cmp_q_mode",
    )

    cmp_sample_qs = []
    seen_cq = set()
    cmp_limit = min(len(metadata), max_memories)
    step_cq = max(1, cmp_limit // 25)
    for i in range(0, cmp_limit, step_cq):
        q_str = metadata[i]["question"]
        if q_str not in seen_cq:
            seen_cq.add(q_str)
            cmp_sample_qs.append(q_str)
        if len(cmp_sample_qs) >= 25:
            break

    if cmp_mode == "✍️ Custom Question":
        query_text = st.text_input(
            "Type your custom question",
            value="Who won Super Bowl 50?",
            key="cmp_custom_input",
        )
        cmp_badge = '<span class="pill pill-indigo">Using: Custom Question</span>'
    else:
        query_text = st.selectbox(
            "Choose a sample question (from loaded memories)",
            cmp_sample_qs,
            key="cmp_sample_select",
        )
        cmp_badge = '<span class="pill pill-emerald">Using: Sample Question (SQuAD)</span>'

    st.markdown(
        f'<div style="margin:-4px 0 8px 0;">{cmp_badge}'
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
        st.markdown(
            """
<div class="section-card" style="text-align:center;padding:34px 20px;color:#64748B;">
<div style="font-size:28px;margin-bottom:6px;">⚖️</div>
<div style="font-size:15px;font-weight:700;color:#0F172A;">Side-by-Side Index Benchmark</div>
<div style="font-size:13px;margin-top:4px;">Run the same query across <b>Brute Force</b>, <b>KD-Tree</b>, and <b>LSH</b> simultaneously.</div>
</div>
""",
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
                st.markdown(
                    f"""
<div class="method-head" style="--mcolor:{color};">
<div>
<div class="method-name">{name}</div>
<div class="method-sub">{sub}</div>
</div>
<div class="method-stat">
<div class="method-ms">{ms:.3f} ms</div>
<div class="method-rec">Recall {rec:.2f}</div>
</div>
</div>
""",
                    unsafe_allow_html=True,
                )
                if len(items) == 0:
                    msg = (
                        "No candidate matches in LSH buckets."
                        if name == "LSH"
                        else f"No matching memories found by {name}."
                    )
                    st.info(msg)
                for rank, (dist, mem_id) in enumerate(items, start=1):
                    mem = mgr.memories.get(mem_id)
                    if mem is not None:
                        snippet = html.escape(mem["text"][:170]) + ("…" if len(mem["text"]) > 170 else "")
                        st.markdown(
                            f"""
<div class="match-card">
<span class="pill pill-indigo">#{rank}</span>
<span class="pill pill-slate">ID {mem_id}</span>
<span class="pill pill-amber">Imp {mem['importance']}</span>
<span class="pill pill-emerald">{dist:.4f}</span>
<div style="margin-top:6px;">{snippet}</div>
</div>
""",
                            unsafe_allow_html=True,
                        )

# ── TAB 3: MEMORY INTERNALS ──
with tab_mem:
    left_col, right_col = st.columns([1.05, 1.0])

    with left_col:
        st.markdown(
            """
<div class="section-card" style="padding:14px 18px 8px 18px;">
<div class="section-head" style="margin-bottom:6px;">
<div class="section-title">Insert New Memory</div>
<span class="section-tag">AVL-Bounded</span>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
        new_text = st.text_area(
            "Memory text",
            value="AgentRAM uses an AVL tree to evict the lowest importance memory in O(log n) time.",
            height=90,
            label_visibility="collapsed",
        )
        sl_col, bt_col = st.columns([2.2, 1.0])
        with sl_col:
            new_imp = st.slider("Importance (1 = low, 10 = critical)", 1, 10, 8)
        with bt_col:
            st.write("")
            add_btn = st.button("Add Memory", type="primary", width="stretch")

        if add_btn and new_text.strip():
            vec = encode_text(new_text, encoder, dim)
            new_id, evicted_id = mgr.add_memory(new_text.strip(), vec, importance=new_imp)
            if evicted_id is not None:
                st.session_state["flash_msg"] = (
                    "warn",
                    f"Added #{new_id} · AVL evicted #{evicted_id}",
                )
            else:
                st.session_state["flash_msg"] = ("ok", f"Added memory #{new_id}")
            st.rerun()

        ev_rows = ""
        if len(mgr.evicted_log) == 0:
            ev_rows = '<div style="color:#64748B;font-size:13px;padding:8px 0;">No memories evicted yet. Insert when at capacity to watch AVL eviction.</div>'
        else:
            for ev in reversed(mgr.evicted_log[-6:]):
                ev_txt = html.escape(ev["text"][:100]) + ("…" if len(ev["text"]) > 100 else "")
                ev_rows += (
                    f'<div class="q-item">'
                    f'<span class="pill pill-amber">EVICT #{ev["id"]}</span>'
                    f'<div><b>Imp {ev["importance"]}</b> — {ev_txt}</div>'
                    f'</div>'
                )

        st.markdown(
            f"""
<div class="section-card" style="margin-top:12px;">
<div class="section-head">
<div class="section-title">AVL Eviction Log</div>
<span class="pill pill-amber">{len(mgr.evicted_log)} total</span>
</div>
{ev_rows}
</div>
""",
            unsafe_allow_html=True,
        )

    with right_col:
        grouped = mgr.group_by_importance()
        counts = {level: 0 for level in range(1, 11)}
        for mem in grouped:
            lvl = mem["importance"]
            if lvl in counts:
                counts[lvl] += 1
        max_c = max(counts.values()) if counts else 1
        hist_html = ""
        for lvl in range(1, 11):
            pct = (counts[lvl] / max(1, max_c)) * 100.0
            hist_html += (
                f'<div class="hist-row">'
                f'<span>Imp {lvl}</span>'
                f'<div class="hist-track"><div class="hist-fill" style="width:{pct:.1f}%;"></div></div>'
                f'<span style="text-align:right;color:#0F172A;">{counts[lvl]}</span>'
                f'</div>'
            )

        st.markdown(
            f"""
<div class="section-card">
<div class="section-head">
<div class="section-title">Importance Distribution</div>
<span class="section-tag">Counting Sort</span>
</div>
{hist_html}
</div>
""",
            unsafe_allow_html=True,
        )

        recent_list = mgr.get_recent_memories()
        q_html = ""
        if len(recent_list) == 0:
            q_html = '<div style="color:#64748B;font-size:13px;">Queue is empty.</div>'
        else:
            for mem in reversed(recent_list):
                txt = html.escape(mem["text"][:95]) + ("…" if len(mem["text"]) > 95 else "")
                q_html += (
                    f'<div class="q-item">'
                    f'<span class="q-id">#{mem["id"]}</span>'
                    f'<div><span class="pill pill-amber">Imp {mem["importance"]}</span>{txt}</div>'
                    f'</div>'
                )

        st.markdown(
            f"""
<div class="section-card">
<div class="section-head">
<div class="section-title">Recent Buffer</div>
<span class="pill pill-slate">Circular Queue · {mgr.recent_queue.size()}/{mgr.recent_queue.capacity}</span>
</div>
{q_html}
</div>
""",
            unsafe_allow_html=True,
        )

# ── TAB 4: REASONING HISTORY & UNDO ──
with tab_hist:
    th1, th2 = st.columns([3.5, 1.0])
    with th1:
        st.markdown(
            f"""
<div class="section-card" style="padding:14px 18px;margin-bottom:10px;">
<div class="section-head" style="margin-bottom:0;">
<div class="section-title">Reasoning Timeline</div>
<div>
<span class="pill pill-indigo">LinkedList: {mgr.history.size()} nodes</span>
<span class="pill pill-emerald">Undo Stack: {mgr.history.undo_stack.size()}</span>
</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with th2:
        st.write("")
        undo_btn = st.button("↩ Undo Last Step", type="primary", width="stretch")

    if undo_btn:
        undone = mgr.undo_last_action()
        if undone is None:
            st.session_state["flash_msg"] = ("warn", "Undo stack is empty.")
        else:
            extra = undone.get("extra") or {}
            if extra.get("evicted_snapshot") is not None:
                ev_id = extra["evicted_snapshot"]["id"]
                st.session_state["flash_msg"] = (
                    "ok",
                    f"Undid Step {undone['step']} · Restored #{ev_id}",
                )
            else:
                st.session_state["flash_msg"] = (
                    "ok",
                    f"Undid Step {undone['step']} ({undone['action']})",
                )
        st.rerun()

    timeline = mgr.history.get_timeline()
    if len(timeline) == 0:
        st.markdown(
            """
<div class="section-card" style="text-align:center;padding:34px 20px;color:#64748B;">
<div style="font-size:28px;margin-bottom:6px;">⏪</div>
<div style="font-size:15px;font-weight:700;color:#0F172A;">No steps recorded yet</div>
<div style="font-size:13px;margin-top:4px;">Run a query or add a memory to populate the LinkedList timeline and Undo Stack.</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        tl_html = ""
        for step in reversed(timeline):
            is_add = step["action"] == "ADD"
            tcolor = "#059669" if is_add else "#4F46E5"
            badge_cls = "pill-emerald" if is_add else "pill-indigo"
            tl_html += (
                f'<div class="tl-item" style="--tcolor:{tcolor};">'
                f'<span class="tl-step">STEP {step["step"]}</span>'
                f'<span class="pill {badge_cls}">{html.escape(step["action"])}</span>'
                f'<span>{html.escape(step["description"])}</span>'
                f'</div>'
            )
        st.markdown(tl_html, unsafe_allow_html=True)

# ── TAB 5: BENCHMARKS & PLOTS ──
with tab_bench:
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
<div class="rec-body">Best for small stores or when <b>100% exact recall</b> and lowest RAM overhead are required.</div>
</div>
<div class="rec-card" style="--rcolor:#059669;">
<div class="rec-title">KD-Tree</div>
<div class="rec-body">Fast exact search in <b>low dimensions (8D)</b>. Backtracking slows it down as D grows.</div>
</div>
<div class="rec-card" style="--rcolor:#EA580C;">
<div class="rec-title">LSH (LinkedList Buckets)</div>
<div class="rec-body"><b>12.8× faster</b> at N=5000 (32D) with 0.84 Recall@5, trading higher RAM for speed.</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

        p1, p2 = st.columns(2)
        with p1:
            st.image(os.path.join(plots_dir, "time_vs_n.png"), width="stretch")
            st.image(os.path.join(plots_dir, "memory_vs_n.png"), width="stretch")
            st.image(os.path.join(plots_dir, "time_vs_dim.png"), width="stretch")
        with p2:
            st.image(os.path.join(plots_dir, "recall_vs_n.png"), width="stretch")
            st.image(os.path.join(plots_dir, "recall_vs_dim.png"), width="stretch")

        with st.expander("View raw benchmark data (results.json)"):
            st.json(bench)
    else:
        st.warning("Run `benchmark/run_benchmarks.py` first to generate results and plots.")
