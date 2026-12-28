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
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_stylesheet():
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css")
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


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


def load_benchmark_results():
    results_path = os.path.join(ROOT_DIR, "benchmark", "results.json")
    if not os.path.exists(results_path):
        return None
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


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


def get_index_bench_stats(bench, active_dim):
    """Read real time_ms, recall@5, and memory_kb from benchmark/results.json."""
    if not bench:
        return None
    scaling_dim = bench.get("scaling_dim", {})
    dim_vals = scaling_dim.get("dim_values", [])
    n_used = bench.get("config", {}).get("n_dim_test", 0)
    if not dim_vals:
        return None
    # Pick exact matching dimension or nearest available one from results.json
    best_idx = min(range(len(dim_vals)), key=lambda i: abs(dim_vals[i] - active_dim))
    d_used = dim_vals[best_idx]
    out = {"d_used": d_used, "n_used": n_used, "methods": {}}
    for name in ["Brute Force", "KD-Tree", "LSH"]:
        t_list = scaling_dim.get("time_ms", {}).get(name, [])
        r_list = scaling_dim.get("recall", {}).get(name, [])
        m_list = scaling_dim.get("memory_kb", {}).get(name, [])
        out["methods"][name] = {
            "time_ms": t_list[best_idx] if best_idx < len(t_list) else None,
            "recall": r_list[best_idx] if best_idx < len(r_list) else None,
            "memory_kb": m_list[best_idx] if best_idx < len(m_list) else None,
        }
    return out


def render_memory_map(mgr, retrieved_ids):
    used = len(mgr.memories)
    capacity = mgr.max_memories
    min_entry = mgr.avl.findMin()
    next_evict_id = min_entry[1] if min_entry is not None else None
    retrieved_set = set(retrieved_ids or [])

    sorted_ids = sorted(mgr.memories.keys())
    cells = []
    for mem_id in sorted_ids:
        mem = mgr.memories[mem_id]
        imp = mem["importance"]
        if imp <= 3:
            cls = "mmap-cell mmap-low"
        elif imp <= 7:
            cls = "mmap-cell mmap-mid"
        else:
            cls = "mmap-cell mmap-high"

        tags = []
        if mem_id in retrieved_set:
            cls += " mmap-hit"
            tags.append("Retrieved")
        if mem_id == next_evict_id:
            cls += " mmap-evict"
            tags.append("Next AVL eviction")

        preview = mem["text"].replace("\n", " ")[:90]
        if len(mem["text"]) > 90:
            preview += "..."
        tag_str = f" [{' · '.join(tags)}]" if tags else ""
        tooltip = html.escape(f"ID #{mem_id} · Imp {imp}{tag_str}: {preview}", quote=True)
        cells.append(f'<div class="{cls}" title="{tooltip}"></div>')

    empty_slots = max(0, capacity - used)
    for slot_num in range(empty_slots):
        tooltip = html.escape(f"Empty slot ({slot_num + 1} of {empty_slots} free)", quote=True)
        cells.append(f'<div class="mmap-cell mmap-empty" title="{tooltip}"></div>')

    evict_note = (
        f'<span class="ar-pill ar-pill-red">Next evict: #{next_evict_id}</span>'
        if next_evict_id is not None
        else '<span class="ar-pill ar-pill-muted">Tree empty</span>'
    )

    map_html = (
        f'<div class="ar-card">'
        f'<div class="ar-card-head">'
        f'<div><div class="ar-card-title">Memory map: {used} of {capacity} slots</div>'
        f'<div class="ar-card-sub">Sorted by ID · hover any slot for preview</div></div>'
        f'{evict_note}'
        f'</div>'
        f'<div class="mmap-grid">{"".join(cells)}</div>'
        f'<div class="mmap-legend">'
        f'<span class="leg-item"><span class="leg-sw" style="background:#C5DDD6;"></span>Imp 1–3</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#72B5A6;"></span>Imp 4–7</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#0B7A6A;"></span>Imp 8–10</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#FFFFFF;border:1px dashed #9DB4AC;"></span>Empty</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#FFFFFF;border:2px solid #E8A317;"></span>Retrieved</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#FFFFFF;border:2px solid #C93B3B;"></span>Next evict</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(map_html, unsafe_allow_html=True)


def set_ask_question(text):
    st.session_state["ask_question_input"] = text
    st.session_state["ask_q_source"] = "Custom question"


def set_active_tab(tab_key):
    st.session_state["active_tab"] = tab_key


def select_index(index_name):
    st.session_state["selected_index"] = index_name


def distance_to_score(dist):
    """Exact cosine similarity for L2-normalized vectors: dist = 2 - 2*cos."""
    return max(0.0, min(1.0, 1.0 - float(dist) / 2.0))


load_stylesheet()
metadata, queries, encoder, embeddings = load_dataset()
bench = load_benchmark_results()
actual_max_dim = int(embeddings["mem_384"].shape[1])
total_dataset_len = len(metadata)

# Initialize persistent UI state
st.session_state.setdefault("active_tab", "ask")
st.session_state.setdefault("selected_index", "KD-Tree")
st.session_state.setdefault("search_seq", 0)
st.session_state.setdefault("last_ask", None)
st.session_state.setdefault("last_retrieved_ids", [])
st.session_state.setdefault("compare_out", None)
st.session_state.setdefault("compare_q", "")
st.session_state.setdefault("ask_q_source", "Most asked FAQ")
st.session_state.setdefault(
    "ask_question_input",
    queries[0]["question"] if queries else "What are the hostel facilities at UET Lahore?",
)

# ───────────────────────── SIDEBAR ─────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sb-brand">'
        '<div class="sb-logo">A</div>'
        '<div><div class="sb-name">AgentRAM</div>'
        '<div class="sb-sub">UET Lahore · DSA Engine</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<div class="sb-label" style="margin-top:0;">Engine settings</div>', unsafe_allow_html=True)
        dim = st.selectbox(
            "Vector dimensions",
            [8, 32, 64, 128, 384],
            index=4,
            format_func=lambda d: f"{min(d, actual_max_dim)}D (max)" if d == 384 else f"{min(d, actual_max_dim)}D",
        )
        max_memories = st.slider(
            "AVL capacity",
            min_value=20,
            max_value=total_dataset_len,
            value=total_dataset_len,
            step=10,
            help=f"Official UET Lahore records available: {total_dataset_len}",
        )
        recent_cap = st.slider("Circular queue size", 3, 25, 8)
        top_k = st.slider("Top-K matches", 1, 10, 4)

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="sb-label" style="margin-top:0;">Memory write policy</div>', unsafe_allow_html=True)
        save_importance = st.slider("Q&A importance", 1, 10, 7)
        auto_store = st.checkbox("Auto-save grounded Q&A", value=True)

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="sb-label" style="margin-top:0;">Gemini API (optional)</div>', unsafe_allow_html=True)
        default_model = PROVIDER_DEFAULTS["Gemini"]
        env_key = get_env_api_key("Gemini")
        api_key = st.text_input(
            "Gemini API key",
            value=env_key,
            type="password",
            placeholder="Leave blank for offline",
            help="Session only — never saved to disk.",
        )
        model_name = st.text_input(
            "Model name",
            value=default_model,
            key="model_Gemini",
        )
        if api_key.strip():
            provider = "Gemini"
            st.markdown('<span class="status-pill status-online">● Online · Gemini</span>', unsafe_allow_html=True)
        else:
            provider = "Offline Preview (No API)"
            st.markdown('<span class="status-pill status-offline">○ Offline preview</span>', unsafe_allow_html=True)

    st.write("")
    reset_btn = st.button("Reset memory store", width="stretch")

# ───────────────────────── MANAGER INIT / RESET ─────────────────────────
config_key = (dim, max_memories, recent_cap)
if "manager" not in st.session_state or st.session_state.get("config_key") != config_key or reset_btn:
    st.session_state["manager"] = build_manager(metadata, embeddings, dim, max_memories, recent_cap)
    st.session_state["config_key"] = config_key
    st.session_state["last_ask"] = None
    st.session_state["last_retrieved_ids"] = []
    st.session_state["compare_out"] = None
    st.session_state["compare_q"] = ""
    if reset_btn:
        st.session_state["flash_msg"] = ("ok", "Memory store reset.")

if st.session_state.get("flash_msg"):
    kind, msg = st.session_state.pop("flash_msg")
    st.toast(msg, icon="✅" if kind == "ok" else "⚠️")

mgr = st.session_state["manager"]
active_dim = min(dim, actual_max_dim)
is_online = provider == "Gemini" and bool(api_key.strip())
mode_badge_cls = "ar-badge ar-badge-teal" if is_online else "ar-badge ar-badge-amber"
mode_badge_txt = "Online · Gemini" if is_online else "Offline preview"

# ───────────────────────── HEADER (MINT BANNER) ─────────────────────────
st.markdown(
    f'<div class="ar-header">'
    f'<div class="ar-header-left">'
    f'<div class="ar-logo">A</div>'
    f'<div>'
    f'<h1 class="ar-title">AgentRAM</h1>'
    f'<p class="ar-subtitle">Bounded vector memory engine built from scratch in DSA · Official UET Lahore dataset</p>'
    f'</div>'
    f'</div>'
    f'<div class="ar-badges">'
    f'<span class="ar-badge">{len(mgr.memories)} records</span>'
    f'<span class="ar-badge">{active_dim}D vectors</span>'
    f'<span class="ar-badge">Top-{top_k}</span>'
    f'<span class="{mode_badge_cls}">{mode_badge_txt}</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ───────────────────────── 5 EQUAL-WIDTH PILL NAVIGATION ─────────────────────────
nav_specs = [
    ("ask", "Ask", "nav_ask"),
    ("compare", "Compare indexes", "nav_compare"),
    ("memory", "Memory internals", "nav_memory"),
    ("history", "History and undo", "nav_history"),
    ("benchmarks", "Benchmarks", "nav_benchmarks"),
]
nav_cols = st.columns(5)
for col, (tab_key, label, widget_key) in zip(nav_cols, nav_specs):
    with col:
        btn_type = "primary" if st.session_state["active_tab"] == tab_key else "secondary"
        st.button(
            label,
            key=widget_key,
            type=btn_type,
            on_click=set_active_tab,
            args=(tab_key,),
            width="stretch",
        )

st.write("")
active_tab = st.session_state["active_tab"]

# ═════════════════════════ TAB 1: ASK ═════════════════════════
if active_tab == "ask":
    left_col, right_col = st.columns([2.3, 1], gap="medium")

    with left_col:
        # Question box + FAQ chips + custom question option
        with st.container(border=True):
            st.markdown(
                '<div class="ar-card-head">'
                '<div><div class="ar-card-title">Ask AgentRAM</div>'
                '<div class="ar-card-sub">Search official UET Lahore records with your selected DSA index.</div></div>'
                f'<span class="ar-pill ar-pill-mint">Index: {html.escape(st.session_state["selected_index"])}</span>'
                '</div>',
                unsafe_allow_html=True,
            )

            q_source = st.radio(
                "Question source",
                ["Most asked FAQ", "Custom question"],
                horizontal=True,
                key="ask_q_source",
                label_visibility="collapsed",
            )
            if q_source == "Most asked FAQ":
                picked_faq = st.selectbox(
                    "Official UET Lahore FAQ",
                    [q["question"] for q in queries],
                    key="ask_faq_select",
                )
                active_question = picked_faq
            else:
                active_question = st.text_input(
                    "Question",
                    key="ask_question_input",
                    placeholder="Type a question about UET Lahore...",
                    label_visibility="collapsed",
                )

            q_btn_col, clr_btn_col, _ = st.columns([1.4, 0.9, 2.7])
            with q_btn_col:
                ask_btn = st.button("Retrieve and ask", type="primary", width="stretch")
            with clr_btn_col:
                clear_btn = st.button("Clear", width="stretch")

            # Quick FAQ chips that fill the question box
            if queries:
                st.markdown('<div class="note-muted" style="margin-top:8px;">Quick FAQ chips (click to fill):</div>', unsafe_allow_html=True)
                chip_queries = queries[:4]
                chip_cols = st.columns(len(chip_queries))
                for idx_c, (cc, cq) in enumerate(zip(chip_cols, chip_queries)):
                    short_lbl = cq["question"][:28].rstrip() + ("…" if len(cq["question"]) > 28 else "")
                    with cc:
                        st.button(
                            short_lbl,
                            key=f"faq_chip_{idx_c}",
                            on_click=set_ask_question,
                            args=(cq["question"],),
                            help=cq["question"],
                            width="stretch",
                        )

        if clear_btn:
            st.session_state["last_ask"] = None
            st.session_state["last_retrieved_ids"] = []
            st.rerun()

        if ask_btn and active_question.strip():
            chosen_index = st.session_state["selected_index"]
            q_vec = encode_text(active_question, encoder, dim)
            raw_results, elapsed_ms = mgr.query_index(
                chosen_index,
                q_vec,
                k=top_k,
                query_text=active_question,
                record_history=True,
            )
            retrieved_mems = []
            for dist, mem_id in raw_results:
                mem = mgr.memories.get(mem_id)
                if mem is not None:
                    retrieved_mems.append({
                        "id": mem["id"],
                        "importance": mem["importance"],
                        "text": mem["text"],
                        "dist": float(dist),
                        "score": distance_to_score(dist),
                    })

            stats = compute_context_stats(
                active_question,
                retrieved_mems,
                total_memories_count=len(mgr.memories),
                total_stored_chars=mgr.get_total_stored_chars(),
            )
            with st.spinner(f"Generating response ({provider})..."):
                ai_res, ai_err = generate_answer(
                    provider=provider,
                    prompt=stats["prompt"],
                    retrieved_memories=retrieved_mems,
                    api_key=api_key,
                    model=model_name,
                )

            if ai_err:
                answer_text, actual_prompt_tokens = "", None
                mode_label = "error"
            else:
                answer_text = ai_res["text"]
                actual_prompt_tokens = ai_res.get("prompt_tokens")
                mode_label = ai_res.get("mode", "offline")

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
                    mem_entry = f"[Chat] Q: {active_question.strip()} A: {answer_text[:500]}"
                    mem_vec = encode_text(mem_entry, encoder, dim)
                    stored_id, evicted_id = mgr.add_memory(mem_entry, mem_vec, importance=save_importance)
                elif mode_label != "live":
                    save_note = "Not auto-saved (offline preview)"
                else:
                    save_note = "Not auto-saved (answer not in context)"

            st.session_state["search_seq"] += 1
            st.session_state["last_retrieved_ids"] = [m["id"] for m in retrieved_mems]
            st.session_state["last_ask"] = {
                "seq": st.session_state["search_seq"],
                "question": active_question.strip(),
                "index": chosen_index,
                "elapsed_ms": elapsed_ms,
                "stats": stats,
                "actual_prompt_tokens": actual_prompt_tokens,
                "retrieved": retrieved_mems,
                "answer": answer_text,
                "mode_label": mode_label,
                "error": ai_err,
                "stored_id": stored_id,
                "evicted_id": evicted_id,
                "save_note": save_note,
            }
            if evicted_id is not None:
                st.session_state["flash_msg"] = ("warn", f"Saved #{stored_id} · AVL evicted #{evicted_id}")
            elif stored_id is not None:
                st.session_state["flash_msg"] = ("ok", f"Saved as memory #{stored_id}")
            st.rerun()

        # Live token reduction card
        last = st.session_state.get("last_ask")
        if last is None:
            st.markdown(
                '<div class="ar-card">'
                '<div class="ar-card-head">'
                '<div class="ar-card-title">Live token reduction</div>'
                '<span class="ar-pill ar-pill-muted">Waiting for query</span>'
                '</div>'
                '<div class="empty-box">'
                '<div class="empty-title">No search run yet</div>'
                '<div>Click <b>Retrieve and ask</b> to compare full memory tokens vs. tokens sent to the model.</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            s = last["stats"]
            full_tok = max(1, s["full_tokens"])
            sent_tok = (
                last["actual_prompt_tokens"]
                if last["actual_prompt_tokens"] is not None
                else s["retrieved_tokens"]
            )
            saved_pct = max(0.0, (1.0 - (sent_tok / full_tok)) * 100.0)
            bar_w = max(1.0, min(100.0, (sent_tok / full_tok) * 100.0))
            anim_cls = "tok-anim-a" if last["seq"] % 2 == 0 else "tok-anim-b"
            sent_label = f"{sent_tok:,} tok (API)" if last["actual_prompt_tokens"] is not None else f"~{sent_tok:,} tok"

            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">Live token reduction</div>'
                f'<div>'
                f'<span class="ar-pill ar-pill-muted">{html.escape(last["index"])} · {last["elapsed_ms"]:.2f} ms</span> '
                f'<span class="ar-pill ar-pill-mint">-{saved_pct:.1f}% saved</span>'
                f'</div>'
                f'</div>'
                f'<div class="tok-row">'
                f'<span>Full memory</span>'
                f'<div class="tok-track"><div class="tok-fill-full"></div></div>'
                f'<span class="tok-val">~{full_tok:,} tok</span>'
                f'</div>'
                f'<div class="tok-row">'
                f'<span>Sent to model</span>'
                f'<div class="tok-track"><div class="tok-fill-sent {anim_cls}" style="--target-w:{bar_w:.2f}%;"></div></div>'
                f'<span class="tok-val tok-val-strong">{sent_label}</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # 3 selectable index cards reading real results.json
        bench_stats = get_index_bench_stats(bench, active_dim)
        idx_meta = [
            ("Brute Force", "Quickselect + Merge Sort", "idx_sel_bf"),
            ("KD-Tree", "Median split + backtracking", "idx_sel_kd"),
            ("LSH", "LinkedList hash buckets", "idx_sel_lsh"),
        ]
        if bench_stats:
            st.markdown(
                f'<div class="note-muted">Benchmark reference from <code>results.json</code> '
                f'(D={bench_stats["d_used"]}, N={bench_stats["n_used"]}, Recall@5):</div>',
                unsafe_allow_html=True,
            )
        idx_cols = st.columns(3)
        for col, (name, sub, btn_key) in zip(idx_cols, idx_meta):
            is_sel = st.session_state["selected_index"] == name
            m_info = bench_stats["methods"].get(name, {}) if bench_stats else {}
            t_str = f"{m_info['time_ms']:.2f} ms" if m_info.get("time_ms") is not None else "—"
            r_str = f"{m_info['recall']:.2f}" if m_info.get("recall") is not None else "—"
            mem_str = f"{m_info['memory_kb']:.0f} KB" if m_info.get("memory_kb") is not None else "—"
            card_cls = "idx-card idx-card-active" if is_sel else "idx-card"
            pill_html = '<span class="ar-pill ar-pill-mint">Selected</span>' if is_sel else ""
            with col:
                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<div class="idx-name"><span>{name}</span>{pill_html}</div>'
                    f'<div class="idx-sub">{sub}</div>'
                    f'<div class="idx-stats">'
                    f'<div><div class="idx-stat-k">Time</div><div class="idx-stat-v">{t_str}</div></div>'
                    f'<div><div class="idx-stat-k">Recall@5</div><div class="idx-stat-v">{r_str}</div></div>'
                    f'<div><div class="idx-stat-k">Memory</div><div class="idx-stat-v">{mem_str}</div></div>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Using {name}" if is_sel else f"Use {name}",
                    key=btn_key,
                    type="primary" if is_sel else "secondary",
                    on_click=select_index,
                    args=(name,),
                    width="stretch",
                )

        # Top-K matches with score bars + Answer + Assembled prompt
        if last is not None:
            st.write("")
            rows_html = []
            if not last["retrieved"]:
                rows_html.append(
                    f'<div class="empty-box">No matches returned by {html.escape(last["index"])}.</div>'
                )
            else:
                for rank, rm in enumerate(last["retrieved"], start=1):
                    score_pct = rm["score"] * 100.0
                    rows_html.append(
                        f'<div class="match-row">'
                        f'<div class="match-top">'
                        f'<div>'
                        f'<span class="ar-pill ar-pill-mint">#{rank}</span> '
                        f'<span class="ar-pill ar-pill-muted">ID {rm["id"]}</span> '
                        f'<span class="ar-pill ar-pill-amber">Imp {rm["importance"]}</span>'
                        f'</div>'
                        f'<div class="match-score-wrap">'
                        f'<div class="score-track"><div class="score-fill" style="width:{score_pct:.1f}%;"></div></div>'
                        f'<span class="score-num">{rm["score"]:.2f}</span>'
                        f'</div>'
                        f'</div>'
                        f'<div class="match-text">{html.escape(rm["text"])}</div>'
                        f'</div>'
                    )
            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">Top-{len(last["retrieved"])} matches</div>'
                f'<span class="ar-pill ar-pill-muted">Cosine score (1 − dist/2)</span>'
                f'</div>'
                f'{"".join(rows_html)}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Answer card
            if last["mode_label"] == "live":
                ans_cls, ans_pill = "ar-answer", '<span class="ar-pill ar-pill-mint">Online · Gemini</span>'
                ans_body = html.escape(last["answer"]).replace("\n", "<br>")
            elif last["mode_label"] == "error":
                ans_cls, ans_pill = "ar-answer ar-answer-err", '<span class="ar-pill ar-pill-red">API error</span>'
                ans_body = html.escape(last["error"] or "Unknown error")
            else:
                ans_cls, ans_pill = "ar-answer ar-answer-amber", '<span class="ar-pill ar-pill-amber">Offline preview</span>'
                ans_body = html.escape(last["answer"]).replace("\n", "<br>")

            write_pill = ""
            if last["stored_id"] is not None:
                write_pill = f'<span class="ar-pill ar-pill-mint">Saved #{last["stored_id"]}</span> '
                if last["evicted_id"] is not None:
                    write_pill += f'<span class="ar-pill ar-pill-red">AVL evicted #{last["evicted_id"]}</span>'
            elif last.get("save_note"):
                write_pill = f'<span class="ar-pill ar-pill-muted">{html.escape(last["save_note"])}</span>'

            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">Answer</div>'
                f'{ans_pill}'
                f'</div>'
                f'<div class="{ans_cls}">{ans_body}</div>'
                f'<div style="margin-top:6px;">{write_pill}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            with st.expander("Assembled prompt"):
                st.code(last["stats"]["prompt"], language="text")

    # Right rail: Memory map, Circular queue, AVL evictions
    with right_col:
        render_memory_map(mgr, st.session_state.get("last_retrieved_ids", []))

        recent_list = mgr.get_recent_memories()
        q_items_html = []
        if not recent_list:
            q_items_html.append('<div class="note-muted">Circular queue is empty.</div>')
        else:
            for mem in reversed(recent_list[:5]):
                preview = html.escape(mem["text"][:68]) + ("…" if len(mem["text"]) > 68 else "")
                q_items_html.append(
                    f'<div class="mini-item">'
                    f'<div class="mini-top"><span class="mini-id">#{mem["id"]}</span>'
                    f'<span class="ar-pill ar-pill-amber">Imp {mem["importance"]}</span></div>'
                    f'<div>{preview}</div>'
                    f'</div>'
                )
        st.markdown(
            f'<div class="ar-card">'
            f'<div class="ar-card-head">'
            f'<div class="ar-card-title">Circular queue</div>'
            f'<span class="ar-pill ar-pill-muted">{mgr.recent_queue.size()} / {mgr.recent_queue.capacity}</span>'
            f'</div>'
            f'{"".join(q_items_html)}'
            f'</div>',
            unsafe_allow_html=True,
        )

        ev_items_html = []
        if not mgr.evicted_log:
            ev_items_html.append('<div class="note-muted">No evictions yet. Red cell in the memory map is evicted first when full.</div>')
        else:
            for ev in reversed(mgr.evicted_log[-5:]):
                preview = html.escape(ev["text"][:68]) + ("…" if len(ev["text"]) > 68 else "")
                ev_items_html.append(
                    f'<div class="mini-item">'
                    f'<div class="mini-top"><span class="ar-pill ar-pill-red">Evicted #{ev["id"]}</span>'
                    f'<span class="ar-pill ar-pill-muted">Imp {ev["importance"]}</span></div>'
                    f'<div>{preview}</div>'
                    f'</div>'
                )
        st.markdown(
            f'<div class="ar-card">'
            f'<div class="ar-card-head">'
            f'<div class="ar-card-title">AVL evictions</div>'
            f'<span class="ar-pill ar-pill-red">{len(mgr.evicted_log)} total</span>'
            f'</div>'
            f'{"".join(ev_items_html)}'
            f'</div>',
            unsafe_allow_html=True,
        )

# ═════════════════════════ TAB 2: COMPARE INDEXES ═════════════════════════
elif active_tab == "compare":
    with st.container(border=True):
        st.markdown(
            '<div class="ar-card-head">'
            '<div><div class="ar-card-title">Compare indexes side by side</div>'
            '<div class="ar-card-sub">Run the exact same query on Brute Force, KD-Tree, and LSH.</div></div>'
            '<span class="ar-pill ar-pill-mint">Pure DSA</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        cmp_mode = st.radio(
            "Question source",
            ["Most asked FAQ", "Custom question"],
            horizontal=True,
            key="cmp_q_mode",
            label_visibility="collapsed",
        )
        if cmp_mode == "Most asked FAQ":
            query_text = st.selectbox(
                "Official UET Lahore FAQ",
                [q["question"] for q in queries],
                key="cmp_faq_select",
            )
        else:
            query_text = st.text_input(
                "Custom UET Lahore question",
                value="What are the hostel facilities at UET Lahore?",
                key="cmp_custom_input",
            )

        if st.button("Search all 3 indexes", type="primary"):
            q_vec = encode_text(query_text, encoder, dim)
            st.session_state["compare_out"] = mgr.query_all(q_vec, k=top_k, query_text=query_text)
            st.session_state["compare_q"] = query_text
            st.session_state["last_retrieved_ids"] = [m[1] for m in st.session_state["compare_out"]["brute_force"]]
            st.rerun()

    out = st.session_state.get("compare_out")
    if out is None:
        st.markdown(
            '<div class="ar-card"><div class="empty-box">'
            '<div class="empty-title">No comparison run yet</div>'
            '<div>Choose a UET Lahore question and compare Brute Force, KD-Tree, and LSH side by side.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    else:
        c1, c2, c3 = st.columns(3)
        specs = [
            ("Brute Force", "Quickselect + Merge Sort", out["brute_force"], out["timings_ms"]["brute_force"], 1.0, c1),
            ("KD-Tree", "Exact backtracking", out["kd_tree"], out["timings_ms"]["kd_tree"], out["recall"]["kd_tree"], c2),
            ("LSH", "LinkedList hash buckets", out["lsh"], out["timings_ms"]["lsh"], out["recall"]["lsh"], c3),
        ]
        for name, sub, items, ms, rec, col in specs:
            with col:
                rows = []
                if not items:
                    empty_msg = "No candidate matches in LSH buckets." if name == "LSH" else f"No matches from {name}."
                    rows.append(f'<div class="note-muted">{empty_msg}</div>')
                for rank, (dist, mem_id) in enumerate(items, start=1):
                    mem = mgr.memories.get(mem_id)
                    if mem is None:
                        continue
                    score = distance_to_score(dist)
                    snippet = html.escape(mem["text"][:150]) + ("…" if len(mem["text"]) > 150 else "")
                    rows.append(
                        f'<div class="match-row">'
                        f'<div class="match-top">'
                        f'<div><span class="ar-pill ar-pill-mint">#{rank}</span> '
                        f'<span class="ar-pill ar-pill-muted">ID {mem_id}</span> '
                        f'<span class="ar-pill ar-pill-amber">Imp {mem["importance"]}</span></div>'
                        f'<span class="score-num">{score:.2f}</span>'
                        f'</div>'
                        f'<div class="match-text">{snippet}</div>'
                        f'</div>'
                    )
                st.markdown(
                    f'<div class="ar-card">'
                    f'<div class="ar-card-head">'
                    f'<div><div class="ar-card-title">{name}</div><div class="ar-card-sub">{sub}</div></div>'
                    f'<div style="text-align:right;">'
                    f'<div style="font-size:14px;font-weight:800;color:#10231F;">{ms:.3f} ms</div>'
                    f'<div style="font-size:11px;font-weight:700;color:#0B7A6A;">Recall {rec:.2f}</div>'
                    f'</div>'
                    f'</div>'
                    f'{"".join(rows)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

# ═════════════════════════ TAB 3: MEMORY INTERNALS ═════════════════════════
elif active_tab == "memory":
    st.markdown(
        f'<div class="kpi-strip">'
        f'<div class="kpi-box"><div class="kpi-k">Stored records</div><div class="kpi-v">{len(mgr.memories)} / {mgr.max_memories}</div><div class="kpi-d">AVL size: {mgr.avl.size()}</div></div>'
        f'<div class="kpi-box"><div class="kpi-k">Circular queue</div><div class="kpi-v">{mgr.recent_queue.size()} / {mgr.recent_queue.capacity}</div><div class="kpi-d">FIFO recent buffer</div></div>'
        f'<div class="kpi-box"><div class="kpi-k">Evicted (AVL)</div><div class="kpi-v">{len(mgr.evicted_log)}</div><div class="kpi-d">O(log n) min removal</div></div>'
        f'<div class="kpi-box"><div class="kpi-k">Stored payload</div><div class="kpi-v">~{mgr.get_total_stored_chars() // 4:,}</div><div class="kpi-d">Estimated tokens</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    m1, m2 = st.columns([1.05, 1])
    with m1:
        with st.container(border=True):
            st.markdown(
                '<div class="ar-card-head">'
                '<div><div class="ar-card-title">Insert new memory</div>'
                '<div class="ar-card-sub">Added to AVL tree, Circular queue, and all 3 search indexes.</div></div>'
                '<span class="ar-pill ar-pill-mint">AVL-bounded</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            new_text = st.text_area(
                "Memory text",
                value="UET Lahore CS Department offers BS, MS, and PhD programs with a 75% attendance requirement.",
                height=110,
                label_visibility="collapsed",
            )
            sl_col, bt_col = st.columns([2.2, 1.1])
            with sl_col:
                new_imp = st.slider("Importance (1 = low, 10 = critical)", 1, 10, 8, key="mem_insert_imp")
            with bt_col:
                st.write("")
                add_btn = st.button("Add memory", type="primary", width="stretch")

            if add_btn and new_text.strip():
                vec = encode_text(new_text, encoder, dim)
                new_id, evicted_id = mgr.add_memory(new_text.strip(), vec, importance=new_imp)
                if evicted_id is not None:
                    st.session_state["flash_msg"] = ("warn", f"Added #{new_id} · AVL evicted #{evicted_id}")
                else:
                    st.session_state["flash_msg"] = ("ok", f"Added memory #{new_id}")
                st.rerun()

    with m2:
        grouped = mgr.group_by_importance()
        counts = {lvl: 0 for lvl in range(1, 11)}
        for mem in grouped:
            lvl = mem["importance"]
            if lvl in counts:
                counts[lvl] += 1
        max_c = max(counts.values()) if counts else 1
        hist_html = "".join(
            f'<div class="hist-row">'
            f'<span>Imp {lvl}</span>'
            f'<div class="hist-track"><div class="hist-fill" style="width:{(counts[lvl] / max(1, max_c)) * 100:.1f}%;"></div></div>'
            f'<span style="text-align:right;color:#10231F;">{counts[lvl]}</span>'
            f'</div>'
            for lvl in range(1, 11)
        )
        st.markdown(
            f'<div class="ar-card">'
            f'<div class="ar-card-head">'
            f'<div><div class="ar-card-title">Importance distribution</div>'
            f'<div class="ar-card-sub">Grouped in O(n + 10) time.</div></div>'
            f'<span class="ar-pill ar-pill-mint">Counting sort</span>'
            f'</div>'
            f'{hist_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    b1, b2 = st.columns([1.3, 1])
    with b1:
        recent_list = mgr.get_recent_memories()
        if not recent_list:
            q_html = '<div class="note-muted">Circular queue is empty.</div>'
        else:
            cards = "".join(
                f'<div class="mini-item">'
                f'<div class="mini-top"><span class="mini-id">#{mem["id"]}</span>'
                f'<span class="ar-pill ar-pill-amber">Imp {mem["importance"]}</span></div>'
                f'<div>{html.escape(mem["text"][:88])}{"…" if len(mem["text"]) > 88 else ""}</div>'
                f'</div>'
                for mem in reversed(recent_list)
            )
            q_html = f'<div class="q-grid">{cards}</div>'
        st.markdown(
            f'<div class="ar-card">'
            f'<div class="ar-card-head">'
            f'<div><div class="ar-card-title">Circular queue buffer</div>'
            f'<div class="ar-card-sub">Most recent records (FIFO order).</div></div>'
            f'<span class="ar-pill ar-pill-muted">{mgr.recent_queue.size()} / {mgr.recent_queue.capacity}</span>'
            f'</div>'
            f'{q_html}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with b2:
        render_memory_map(mgr, st.session_state.get("last_retrieved_ids", []))

# ═════════════════════════ TAB 4: HISTORY AND UNDO ═════════════════════════
elif active_tab == "history":
    with st.container(border=True):
        h1, h2 = st.columns([3.7, 1.3])
        with h1:
            st.markdown(
                f'<div class="ar-card-title" style="font-size:15px;">Reasoning timeline and undo</div>'
                f'<div style="margin-top:6px;">'
                f'<span class="ar-pill ar-pill-mint">Linked list: {mgr.history.size()} nodes</span> '
                f'<span class="ar-pill ar-pill-muted">Undo stack: {mgr.history.undo_stack.size()}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with h2:
            undo_btn = st.button("Undo last step", type="primary", width="stretch")

    if undo_btn:
        undone = mgr.undo_last_action()
        if undone is None:
            st.session_state["flash_msg"] = ("warn", "Undo stack is empty.")
        else:
            extra = undone.get("extra") or {}
            if extra.get("evicted_snapshot") is not None:
                ev_id = extra["evicted_snapshot"]["id"]
                st.session_state["flash_msg"] = ("ok", f"Undid step {undone['step']} · Restored #{ev_id}")
            else:
                st.session_state["flash_msg"] = ("ok", f"Undid step {undone['step']} ({undone['action']})")
            st.session_state["last_retrieved_ids"] = [
                mid for mid in st.session_state.get("last_retrieved_ids", []) if mid in mgr.memories
            ]
        st.rerun()

    timeline = mgr.history.get_timeline()
    if not timeline:
        st.markdown(
            '<div class="ar-card"><div class="empty-box">'
            '<div class="empty-title">No steps recorded yet</div>'
            '<div>Run a search or insert a memory to populate the linked list timeline and undo stack.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    else:
        rows = "".join(
            f'<div class="tl-row" style="--tcolor:{"#0B7A6A" if step["action"] == "ADD" else "#72B5A6"};">'
            f'<span class="tl-step">STEP {step["step"]}</span>'
            f'<span class="ar-pill {"ar-pill-mint" if step["action"] == "ADD" else "ar-pill-amber"}">{html.escape(step["action"])}</span>'
            f'<span>{html.escape(step["description"])}</span>'
            f'</div>'
            for step in reversed(timeline)
        )
        st.markdown(
            f'<div class="ar-card">'
            f'<div class="ar-card-head"><div class="ar-card-title">Recorded actions</div>'
            f'<span class="ar-pill ar-pill-muted">Newest first</span></div>'
            f'{rows}</div>',
            unsafe_allow_html=True,
        )

# ═════════════════════════ TAB 5: BENCHMARKS ═════════════════════════
elif active_tab == "benchmarks":
    plots_dir = os.path.join(ROOT_DIR, "benchmark", "plots")
    if not bench:
        st.warning("Run `benchmark/run_benchmarks.py` first to generate results and plots.")
    else:
        cfg = bench.get("config", {})
        sc_n = bench.get("scaling_n", {})
        max_n = sc_n.get("n_values", [0])[-1] if sc_n.get("n_values") else 0
        bf_t = sc_n.get("time_ms", {}).get("Brute Force", [0])[-1]
        kd_t = sc_n.get("time_ms", {}).get("KD-Tree", [0])[-1]
        lsh_t = sc_n.get("time_ms", {}).get("LSH", [0])[-1]
        lsh_r = sc_n.get("recall", {}).get("LSH", [0])[-1]
        bf_m = sc_n.get("memory_kb", {}).get("Brute Force", [0])[-1]
        speedup = (bf_t / lsh_t) if lsh_t else 0.0

        st.markdown(
            f'<div class="kpi-strip">'
            f'<div class="kpi-box"><div class="kpi-k">Dataset</div><div class="kpi-v">{cfg.get("total_records", max_n)}</div><div class="kpi-d">Official UET records</div></div>'
            f'<div class="kpi-box"><div class="kpi-k">Brute force (N={max_n})</div><div class="kpi-v">{bf_t:.2f} ms</div><div class="kpi-d">1.00 recall · {bf_m:.1f} KB</div></div>'
            f'<div class="kpi-box"><div class="kpi-k">KD-Tree (N={max_n})</div><div class="kpi-v">{kd_t:.2f} ms</div><div class="kpi-d">1.00 exact recall</div></div>'
            f'<div class="kpi-box"><div class="kpi-k">LSH (N={max_n})</div><div class="kpi-v">{lsh_t:.2f} ms</div><div class="kpi-d">{speedup:.1f}× faster · {lsh_r:.2f} recall</div></div>'
            f'</div>',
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

        with st.expander("View raw benchmark data (benchmark/results.json)"):
            st.json(bench)
