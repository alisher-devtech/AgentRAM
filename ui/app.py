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
    if not bench:
        return None
    scaling_dim = bench.get("scaling_dim", {})
    dim_vals = scaling_dim.get("dim_values", [])
    n_used = bench.get("config", {}).get("n_dim_test", 0)
    if not dim_vals:
        return None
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


def short_label_from_text(text, max_len=48):
    clean = " ".join(text.replace("\n", " ").split())
    if clean.startswith("[") and "]" in clean:
        bracket = clean[1 : clean.index("]")]
        if "|" in bracket:
            clean = bracket.split("|", 1)[1].strip()
        else:
            clean = clean[clean.index("]") + 1 :].strip()
    return clean[:max_len] + ("…" if len(clean) > max_len else "")


def render_memory_map(mgr, retrieved_ids):
    used = len(mgr.memories)
    capacity = mgr.max_memories
    min_entry = mgr.avl.findMin()
    next_evict_id = min_entry[1] if min_entry is not None else None
    retrieved_set = set(retrieved_ids or [])

    cells = []
    for mem_id in sorted(mgr.memories.keys()):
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

    map_html = (
        f'<div class="ar-card">'
        f'<div class="ar-card-head">'
        f'<div class="ar-card-title">Memory map: {used} of {capacity} slots</div>'
        f'</div>'
        f'<div class="mmap-grid">{"".join(cells)}</div>'
        f'<div class="mmap-legend">'
        f'<span class="leg-item"><span class="leg-sw" style="background:#C5DDD6;"></span>1–3</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#72B5A6;"></span>4–7</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#0B7A6A;"></span>8–10</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#FFFFFF;border:1px dashed #9DB4AC;"></span>Empty</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#FFFFFF;border:2px solid #E8A317;"></span>Retrieved</span>'
        f'<span class="leg-item"><span class="leg-sw" style="background:#FFFFFF;border:2px solid #C93B3B;"></span>Evict next (#{next_evict_id if next_evict_id is not None else "—"})</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(map_html, unsafe_allow_html=True)


def set_active_tab(tab_key):
    st.session_state["active_tab"] = tab_key


def select_index(index_name):
    st.session_state["selected_index"] = index_name


def distance_to_score(dist):
    return max(0.0, min(1.0, 1.0 - float(dist) / 2.0))


load_stylesheet()
metadata, queries, encoder, embeddings = load_dataset()
bench = load_benchmark_results()
actual_max_dim = int(embeddings["mem_384"].shape[1])
total_dataset_len = len(metadata)

# Persistent session state across tabs
st.session_state.setdefault("active_tab", "ask")
st.session_state.setdefault("selected_index", "LSH")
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

# ───────────────────────── FULL-WIDTH HEADER + 5 ROUND PILLS ─────────────────────────
header_slot = st.empty()

nav_specs = [
    ("ask", "Ask", "nav_ask"),
    ("compare", "Compare indexes", "nav_compare"),
    ("memory", "Memory internals", "nav_memory"),
    ("history", "History and undo", "nav_history"),
    ("benchmarks", "Benchmarks", "nav_benchmarks"),
]
nav_cols = st.columns(5, gap="small")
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
body_left, body_right = st.columns([0.21, 0.79], gap="medium")

# ───────────────────────── LEFT SETTINGS CARD (SS5 style, under pills) ─────────────────────────
with body_left:
    with st.container(border=True, key="left_settings_card"):
        cur_dim = min(st.session_state.get("cfg_dim", 384), actual_max_dim)
        st.markdown(
            f'<div class="sl-head"><span>Vector dimensions</span><b>{cur_dim}</b></div>',
            unsafe_allow_html=True,
        )
        dim = st.selectbox(
            "Vector dimensions",
            [8, 32, 64, 128, 384],
            index=4,
            key="cfg_dim",
            format_func=lambda d: f"{min(d, actual_max_dim)}D (max)" if d == 384 else f"{min(d, actual_max_dim)}D",
            label_visibility="collapsed",
        )
        cur_cap = st.session_state.get("cfg_max_mem", total_dataset_len)
        st.markdown(
            f'<div class="sl-head"><span>AVL capacity</span><b>{cur_cap}</b></div>',
            unsafe_allow_html=True,
        )
        max_memories = st.slider(
            "AVL capacity",
            min_value=20,
            max_value=total_dataset_len,
            value=total_dataset_len,
            step=10,
            key="cfg_max_mem",
            label_visibility="collapsed",
        )
        cur_q = st.session_state.get("cfg_recent_cap", 8)
        st.markdown(
            f'<div class="sl-head"><span>Queue size</span><b>{cur_q}</b></div>',
            unsafe_allow_html=True,
        )
        recent_cap = st.slider("Queue size", 3, 25, 8, key="cfg_recent_cap", label_visibility="collapsed")
        cur_k = st.session_state.get("cfg_top_k", 4)
        st.markdown(
            f'<div class="sl-head"><span>Top-K results</span><b>{cur_k}</b></div>',
            unsafe_allow_html=True,
        )
        top_k = st.slider("Top-K results", 1, 10, 4, key="cfg_top_k", label_visibility="collapsed")
        auto_store = st.checkbox("Auto-save Q&A", value=True, key="cfg_auto_store")

        st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)

        default_model = PROVIDER_DEFAULTS["Gemini"]
        env_key = get_env_api_key("Gemini")
        api_key = st.text_input(
            "Gemini API key",
            value=env_key,
            type="password",
            placeholder="Leave blank for offline",
            help="Session only — never saved to disk.",
            key="cfg_api_key",
        )
        model_name = st.text_input("Model name", value=default_model, key="model_Gemini")

        if api_key.strip():
            provider = "Gemini"
            st.markdown('<span class="status-pill status-online">● Online · Gemini</span>', unsafe_allow_html=True)
        else:
            provider = "Offline Preview (No API)"
            st.markdown('<span class="status-pill status-offline">○ Offline preview</span>', unsafe_allow_html=True)

        st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
        reset_btn = st.button("Reset memory store", key="sb_reset_btn", width="stretch")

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

header_slot.markdown(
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

active_tab = st.session_state["active_tab"]

with body_right:
    # ═════════════════════════ TAB 1: ASK (SS1 + SS2) ═════════════════════════
    if active_tab == "ask":
        left_col, right_col = st.columns([2.3, 1], gap="medium")

        with left_col:
            # Compact query card keeping Most asked FAQ / Custom question option + quick chips
            with st.container(border=True):
                q_source = st.radio(
                    "Question source",
                    ["Most asked FAQ", "Custom question"],
                    horizontal=True,
                    key="ask_q_source",
                    label_visibility="collapsed",
                )
                qi_col, imp_col, qb_col = st.columns([3.3, 1.25, 1.3], gap="small")
                with qi_col:
                    if q_source == "Most asked FAQ":
                        active_question = st.selectbox(
                            "Official UET Lahore FAQ",
                            [q["question"] for q in queries],
                            key="ask_faq_select",
                            label_visibility="collapsed",
                        )
                    else:
                        active_question = st.text_input(
                            "Custom question",
                            key="ask_question_input",
                            placeholder="Type a question about UET Lahore...",
                            label_visibility="collapsed",
                        )
                with imp_col:
                    cur_q_imp = st.session_state.get("ask_qa_importance", 7)
                    st.markdown(
                        f'<div class="sl-head" style="margin:0 0 2px 0;"><span>Q&amp;A importance</span><b>{cur_q_imp}</b></div>',
                        unsafe_allow_html=True,
                    )
                    save_importance = st.slider(
                        "Q&A importance",
                        1,
                        10,
                        7,
                        key="ask_qa_importance",
                        label_visibility="collapsed",
                        help="Importance (1–10) used when auto-saving this Q&A into the AVL tree.",
                    )
                with qb_col:
                    ask_btn = st.button("Retrieve and ask", type="primary", width="stretch")

            # 3 slim pill-style selectable index cards directly below query bar (SS1)
            idx_cols = st.columns(3, gap="small")
            idx_specs = [
                ("Brute Force", "Brute force", "idx_sel_bf"),
                ("KD-Tree", "KD-Tree", "idx_sel_kd"),
                ("LSH", "LSH", "idx_sel_lsh"),
            ]
            for col, (name, label, btn_key) in zip(idx_cols, idx_specs):
                is_sel = st.session_state["selected_index"] == name
                with col:
                    st.button(
                        label,
                        key=btn_key,
                        type="primary" if is_sel else "secondary",
                        on_click=select_index,
                        args=(name,),
                        width="stretch",
                    )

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
                        save_note = "Not auto-saved (offline preview)."
                    else:
                        save_note = "Not auto-saved (answer not in context)."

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

            last = st.session_state.get("last_ask")
            if last is None:
                st.markdown(
                    '<div class="ar-card" style="margin-top:10px;">'
                    '<div class="ar-card-head">'
                    '<div class="ar-card-title">Live token reduction</div>'
                    '<span class="ar-pill ar-pill-muted">Waiting for search</span>'
                    '</div>'
                    '<div class="empty-box">'
                    '<div class="empty-title">No search run yet</div>'
                    '<div>Pick an FAQ or type a custom question and click <b>Retrieve and ask</b>.</div>'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                # 1) Answer card right below index pills (SS1)
                if last["mode_label"] == "live":
                    ans_cls, ans_pill = "ar-answer", '<span class="ar-pill ar-pill-muted">Online, Gemini</span>'
                    ans_body = html.escape(last["answer"]).replace("\n", "<br>")
                elif last["mode_label"] == "error":
                    ans_cls, ans_pill = "ar-answer ar-answer-err", '<span class="ar-pill ar-pill-red">API error</span>'
                    ans_body = html.escape(last["error"] or "Unknown error")
                else:
                    ans_cls, ans_pill = "ar-answer ar-answer-amber", '<span class="ar-pill ar-pill-amber">Offline preview</span>'
                    ans_body = html.escape(last["answer"]).replace("\n", "<br>")

                if last["stored_id"] is not None:
                    if last["evicted_id"] is not None:
                        cap_txt = f"Saved as #{last['stored_id']}. AVL evicted #{last['evicted_id']}."
                    else:
                        cap_txt = f"Saved as #{last['stored_id']}."
                else:
                    cap_txt = last.get("save_note", "")

                st.markdown(
                    f'<div class="ar-card" style="margin-top:10px;">'
                    f'<div class="ar-card-head">'
                    f'<div class="ar-card-title">Answer</div>'
                    f'{ans_pill}'
                    f'</div>'
                    f'<div class="{ans_cls}">{ans_body}</div>'
                    f'{f"<div class=ar-caption>{html.escape(cap_txt)}</div>" if cap_txt else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # 2) Live token reduction card (SS1)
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
                sent_label = f"{sent_tok:,}" if last["actual_prompt_tokens"] is not None else f"~{sent_tok:,}"

                st.markdown(
                    f'<div class="ar-card">'
                    f'<div class="ar-card-head">'
                    f'<div class="ar-card-title">Live token reduction</div>'
                    f'<div style="display:flex;gap:6px;align-items:center;">'
                    f'<span class="ar-pill ar-pill-muted">{html.escape(last["index"])} · {last["elapsed_ms"]:.2f} ms</span>'
                    f'<span class="ar-pill ar-pill-mint">-{saved_pct:.1f}% saved</span>'
                    f'</div>'
                    f'</div>'
                    f'<div class="tok-row">'
                    f'<span>Full memory</span>'
                    f'<div class="tok-track"><div class="tok-fill-full"></div></div>'
                    f'<span class="tok-val">{full_tok:,}</span>'
                    f'</div>'
                    f'<div class="tok-row">'
                    f'<span>Sent to model</span>'
                    f'<div class="tok-track"><div class="tok-fill-sent {anim_cls}" style="--target-w:{bar_w:.2f}%;"></div></div>'
                    f'<span class="tok-val">{sent_label}</span>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # 3) Top-K matches slim table card (SS1)
                match_rows = []
                if not last["retrieved"]:
                    match_rows.append(
                        f'<div class="note-muted">No matches returned by {html.escape(last["index"])}.</div>'
                    )
                else:
                    for rm in last["retrieved"]:
                        score_pct = rm["score"] * 100.0
                        short_txt = html.escape(rm["text"].replace("\n", " "))
                        tip = html.escape(f"ID {rm['id']} · Imp {rm['importance']} · {rm['text'][:240]}", quote=True)
                        match_rows.append(
                            f'<div class="m-row" title="{tip}">'
                            f'<span class="m-id">ID {rm["id"]}</span>'
                            f'<span class="m-text">{short_txt}</span>'
                            f'<div class="m-track"><div class="m-fill" style="width:{score_pct:.1f}%;"></div></div>'
                            f'<span class="m-score">{rm["score"]:.2f}</span>'
                            f'</div>'
                        )
                st.markdown(
                    f'<div class="ar-card">'
                    f'<div class="ar-card-head">'
                    f'<div class="ar-card-title">Top {len(last["retrieved"])} matches</div>'
                    f'<span class="ar-pill ar-pill-muted">Cosine score</span>'
                    f'</div>'
                    f'{"".join(match_rows)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                with st.expander("Assembled prompt"):
                    st.code(last["stats"]["prompt"], language="text")

        # Right rail: Memory map, Circular queue amber ID chips, AVL evictions (SS1)
        with right_col:
            render_memory_map(mgr, st.session_state.get("last_retrieved_ids", []))

            recent_list = mgr.get_recent_memories()
            if not recent_list:
                chips_html = '<div class="note-muted">Queue is empty.</div>'
            else:
                chips = []
                for mem in recent_list:
                    tip = html.escape(f"ID #{mem['id']} · Imp {mem['importance']}: {mem['text'][:90]}", quote=True)
                    chips.append(f'<span class="cq-chip" title="{tip}">{mem["id"]}</span>')
                chips_html = f'<div class="cq-chips">{"".join(chips)}</div>'

            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">Circular queue</div>'
                f'<span class="ar-pill ar-pill-muted">{mgr.recent_queue.size()} of {mgr.recent_queue.capacity}</span>'
                f'</div>'
                f'{chips_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            if not mgr.evicted_log:
                ev_html = '<div class="note-muted">No evictions yet.</div>'
            else:
                ev_lines = []
                for ev in reversed(mgr.evicted_log[-5:]):
                    label = html.escape(short_label_from_text(ev["text"], max_len=36))
                    ev_lines.append(
                        f'<div class="note-muted" style="padding:3px 0;border-top:1px solid #E8EFEC;">'
                        f'<b>#{ev["id"]}</b>, importance {ev["importance"]}: {label}'
                        f'</div>'
                    )
                ev_html = "".join(ev_lines)

            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">AVL evictions</div>'
                f'<span class="ar-pill ar-pill-muted">{len(mgr.evicted_log)} total</span>'
                f'</div>'
                f'{ev_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ═════════════════════════ TAB 2: COMPARE INDEXES (SS3) ═════════════════════════
    elif active_tab == "compare":
        with st.container(border=True):
            cmp_mode = st.radio(
                "Question source",
                ["Most asked FAQ", "Custom question"],
                horizontal=True,
                key="cmp_q_mode",
                label_visibility="collapsed",
            )
            ci_col, cb_col = st.columns([4.4, 1.35], gap="small")
            with ci_col:
                if cmp_mode == "Most asked FAQ":
                    query_text = st.selectbox(
                        "Official UET Lahore FAQ",
                        [q["question"] for q in queries],
                        key="cmp_faq_select",
                        label_visibility="collapsed",
                    )
                else:
                    query_text = st.text_input(
                        "Custom UET Lahore question",
                        value="What are the hostel facilities at UET Lahore?",
                        key="cmp_custom_input",
                        label_visibility="collapsed",
                    )
            with cb_col:
                run_cmp = st.button("Search all 3 indexes", type="primary", width="stretch")

            if run_cmp and query_text.strip():
                q_vec = encode_text(query_text, encoder, dim)
                st.session_state["compare_out"] = mgr.query_all(q_vec, k=top_k, query_text=query_text)
                st.session_state["compare_q"] = query_text
                st.session_state["last_retrieved_ids"] = [m[1] for m in st.session_state["compare_out"]["brute_force"]]
                st.rerun()

        bench_stats = get_index_bench_stats(bench, active_dim)
        if bench_stats:
            st.markdown(
                f'<div class="note-muted" style="margin:8px 2px 10px 2px;">'
                f'Times, recall and memory from <code>results.json</code>, D={bench_stats["d_used"]}, N={bench_stats["n_used"]}.'
                f'</div>',
                unsafe_allow_html=True,
            )

        out = st.session_state.get("compare_out")
        if out is None:
            # Automatically show a clean empty prompt card
            st.markdown(
                '<div class="ar-card"><div class="empty-box">'
                '<div class="empty-title">No comparison run yet</div>'
                '<div>Click <b>Search all 3 indexes</b> to compare Brute force, KD-Tree, and LSH side by side.</div>'
                '</div></div>',
                unsafe_allow_html=True,
            )
        else:
            c1, c2, c3 = st.columns(3, gap="medium")
            specs = [
                ("Brute Force", "Brute force", out["brute_force"], out["timings_ms"]["brute_force"], 1.0, c1),
                ("KD-Tree", "KD-Tree", out["kd_tree"], out["timings_ms"]["kd_tree"], out["recall"]["kd_tree"], c2),
                ("LSH", "LSH", out["lsh"], out["timings_ms"]["lsh"], out["recall"]["lsh"], c3),
            ]
            for key_name, display_name, items, live_ms, live_rec, col in specs:
                b_info = bench_stats["methods"].get(key_name, {}) if bench_stats else {}
                ms_show = f'{b_info["time_ms"]:.2f}' if b_info.get("time_ms") is not None else f'{live_ms:.2f}'
                rec_show = f'{b_info["recall"]:.2f}' if b_info.get("recall") is not None else f'{live_rec:.2f}'
                kb_show = f'{b_info["memory_kb"]:.0f}' if b_info.get("memory_kb") is not None else "—"

                rows = []
                if not items:
                    rows.append('<div class="note-muted">No matches returned.</div>')
                for dist, mem_id in items:
                    mem = mgr.memories.get(mem_id)
                    if mem is None:
                        continue
                    score = distance_to_score(dist)
                    tip = html.escape(f"ID {mem_id} · Imp {mem['importance']} · {mem['text'][:200]}", quote=True)
                    rows.append(
                        f'<div class="cmp-m-row" title="{tip}">'
                        f'<span class="cmp-m-id">ID {mem_id}</span>'
                        f'<span class="cmp-m-sc">score {score:.2f}</span>'
                        f'<div class="m-track"><div class="m-fill" style="width:{score * 100:.1f}%;"></div></div>'
                        f'</div>'
                    )
                with col:
                    st.markdown(
                        f'<div class="ar-card">'
                        f'<div class="ar-card-title" style="margin-bottom:8px;">{display_name}</div>'
                        f'<div class="cmp-metrics">'
                        f'<div><div class="cmp-mv">{ms_show}</div><div class="cmp-mk">ms (live {live_ms:.2f})</div></div>'
                        f'<div><div class="cmp-mv">{rec_show}</div><div class="cmp-mk">recall@5</div></div>'
                        f'<div><div class="cmp-mv">{kb_show}</div><div class="cmp-mk">KB</div></div>'
                        f'</div>'
                        f'{"".join(rows)}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # ═════════════════════════ TAB 3: MEMORY INTERNALS (SS4) ═════════════════════════
    elif active_tab == "memory":
        # Exact 2x2 balanced grid matching SS4
        r1_l, r1_r = st.columns(2, gap="medium")
        with r1_l:
            with st.container(border=True):
                st.markdown(
                    '<div class="ar-card-head">'
                    '<div class="ar-card-title">Insert new memory</div>'
                    '<span class="ar-pill ar-pill-muted">AVL bounded</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                new_text = st.text_area(
                    "Memory text",
                    value="UET Lahore CS Department offers BS, MS, and PhD programs with a 75% attendance requirement.",
                    height=115,
                    label_visibility="collapsed",
                )
                new_imp = st.slider("Importance", 1, 10, 8, key="mem_insert_imp")
                add_btn = st.button("Add memory", type="primary")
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
            counts = {lvl: 0 for lvl in range(1, 11)}
            for mem in grouped:
                lvl = mem["importance"]
                if lvl in counts:
                    counts[lvl] += 1
            max_c = max(counts.values()) if counts else 1
            hist_html = "".join(
                f'<div class="hist-row">'
                f'<span class="hist-lbl">Importance {lvl}</span>'
                f'<div class="hist-track"><div class="hist-fill" style="width:{(counts[lvl] / max(1, max_c)) * 100:.1f}%;"></div></div>'
                f'<span class="hist-cnt">{counts[lvl]}</span>'
                f'</div>'
                for lvl in range(1, 11)
            )
            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">Importance distribution</div>'
                f'<span class="ar-pill ar-pill-muted">Counting sort</span>'
                f'</div>'
                f'{hist_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        r2_l, r2_r = st.columns(2, gap="medium")
        with r2_l:
            recent_list = mgr.get_recent_memories()
            if not recent_list:
                buf_rows = '<div class="note-muted">Queue is empty.</div>'
            else:
                buf_rows = "".join(
                    f'<div class="list-row" title="{html.escape(mem["text"][:200], quote=True)}">'
                    f'<span class="list-id">#{mem["id"]}</span>'
                    f'<span class="list-txt">{html.escape(short_label_from_text(mem["text"], max_len=52))}</span>'
                    f'<span class="list-imp">Imp {mem["importance"]}</span>'
                    f'</div>'
                    for mem in reversed(recent_list)
                )
            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">Recent buffer</div>'
                f'<span class="ar-pill ar-pill-muted">Circular queue, {mgr.recent_queue.size()} of {mgr.recent_queue.capacity}</span>'
                f'</div>'
                f'{buf_rows}'
                f'</div>',
                unsafe_allow_html=True,
            )

        with r2_r:
            if not mgr.evicted_log:
                ev_rows = '<div class="note-muted" style="padding:8px 0;">No evictions yet. Insert when at capacity to watch AVL eviction.</div>'
            else:
                ev_rows = "".join(
                    f'<div class="list-row" title="{html.escape(ev["text"][:200], quote=True)}">'
                    f'<span class="list-id">#{ev["id"]}</span>'
                    f'<span class="list-txt">{html.escape(short_label_from_text(ev["text"], max_len=52))}</span>'
                    f'<span class="list-imp">Imp {ev["importance"]}</span>'
                    f'</div>'
                    for ev in reversed(mgr.evicted_log[-8:])
                )
            st.markdown(
                f'<div class="ar-card">'
                f'<div class="ar-card-head">'
                f'<div class="ar-card-title">AVL eviction log</div>'
                f'<span class="ar-pill ar-pill-muted">{len(mgr.evicted_log)} total</span>'
                f'</div>'
                f'{ev_rows}'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ═════════════════════════ TAB 4: HISTORY AND UNDO ═════════════════════════
    elif active_tab == "history":
        with st.container(border=True):
            h1, h2 = st.columns([3.8, 1.2])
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
                '<div class="ar-card" style="margin-top:10px;"><div class="empty-box">'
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
                f'<div class="ar-card" style="margin-top:10px;">'
                f'<div class="ar-card-head"><div class="ar-card-title">Recorded actions</div>'
                f'<span class="ar-pill ar-pill-muted">Newest first</span></div>'
                f'{rows}</div>',
                unsafe_allow_html=True,
            )

    # ═════════════════════════ TAB 5: BENCHMARKS (SS5 — compact grid + live dimension selector) ═════════════════════════
    elif active_tab == "benchmarks":
        plots_dir = os.path.join(ROOT_DIR, "benchmark", "plots")
        cur_bench_key = bench.get("config", {}).get("scaling_n_dim_key", 32) if bench else 32
        cur_bench_dim = bench.get("config", {}).get("scaling_n_dim", 32) if bench else 32

        bl_col, bd_col, br_col = st.columns([2.6, 1.35, 1.25], gap="small")
        with bl_col:
            st.markdown(
                f'<div class="bench-legend" style="margin-top:8px;">'
                f'<span class="bl-item"><span class="bl-sw" style="background:#2563EB;"></span>Brute Force</span>'
                f'<span class="bl-item"><span class="bl-sw" style="background:#16A34A;"></span>KD-Tree</span>'
                f'<span class="bl-item"><span class="bl-sw" style="background:#EA580C;"></span>LSH</span>'
                f'<span class="ar-pill ar-pill-muted">Scaling-N: {cur_bench_dim}D</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with bd_col:
            bench_dim_keys = [8, 32, 64, 128, 384]
            default_bi = bench_dim_keys.index(cur_bench_key) if cur_bench_key in bench_dim_keys else 1
            chosen_bench_dim = st.selectbox(
                "Benchmark dimension",
                bench_dim_keys,
                index=default_bi,
                key="bench_dim_select",
                format_func=lambda d: f"{min(d, actual_max_dim)}D (max)" if d == 384 else f"{min(d, actual_max_dim)}D",
                label_visibility="collapsed",
            )
        with br_col:
            run_bench_btn = st.button("Run live benchmark", key="run_live_bench_btn", type="primary", width="stretch")

        if run_bench_btn:
            from benchmark.run_benchmarks import run_all as run_benchmarks_all
            with st.spinner(f"Running benchmarks at {min(chosen_bench_dim, actual_max_dim)}D..."):
                new_res = run_benchmarks_all(dim_key=chosen_bench_dim, base_dir=ROOT_DIR)
            st.session_state["flash_msg"] = (
                "ok",
                f"Benchmarks updated at {new_res['config']['scaling_n_dim']}D",
            )
            st.rerun()

        if not bench:
            st.warning("Click **Run live benchmark** or run `benchmark/run_benchmarks.py` first.")
        else:

            # Compact 3x2 grid using the exact existing benchmark PNGs unchanged
            row1 = st.columns(3, gap="small")
            with row1[0]:
                with st.container(border=True):
                    st.image(os.path.join(plots_dir, "time_vs_n.png"), width="stretch")
            with row1[1]:
                with st.container(border=True):
                    st.image(os.path.join(plots_dir, "recall_vs_n.png"), width="stretch")
            with row1[2]:
                with st.container(border=True):
                    st.image(os.path.join(plots_dir, "memory_vs_n.png"), width="stretch")

            sc_dim = bench.get("scaling_dim", {})
            dims = sc_dim.get("dim_values", [])
            last_d = dims[-1] if dims else 0
            lsh_rec_last = sc_dim.get("recall", {}).get("LSH", [0])[-1] if dims else 0
            bf_t_last = sc_dim.get("time_ms", {}).get("Brute Force", [0])[-1] if dims else 0
            kd_t_last = sc_dim.get("time_ms", {}).get("KD-Tree", [0])[-1] if dims else 0
            lsh_t_last = sc_dim.get("time_ms", {}).get("LSH", [0])[-1] if dims else 0

            row2 = st.columns(3, gap="small")
            with row2[0]:
                with st.container(border=True):
                    st.image(os.path.join(plots_dir, "recall_vs_dim.png"), width="stretch")
            with row2[1]:
                with st.container(border=True):
                    st.image(os.path.join(plots_dir, "time_vs_dim.png"), width="stretch")
            with row2[2]:
                st.markdown(
                    f'<div class="ar-card" style="height:100%;">'
                    f'<div class="ar-card-title" style="margin-bottom:8px;">What this shows</div>'
                    f'<div style="font-size:12.5px;color:#5C716B;line-height:1.55;">'
                    f'At <b style="color:#10231F;">{last_d}D</b> (N={bench.get("config", {}).get("n_dim_test", 0)}), '
                    f'<b style="color:#10231F;">LSH</b> is fastest ({lsh_t_last:.2f} ms) but Recall@5 drops to '
                    f'<b style="color:#10231F;">{lsh_rec_last:.2f}</b>. '
                    f'<b style="color:#10231F;">KD-Tree</b> stays exact (1.00) but takes {kd_t_last:.2f} ms vs. '
                    f'Brute Force at {bf_t_last:.2f} ms.'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            with st.expander("View raw benchmark data (benchmark/results.json)"):
                st.json(bench)
