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

st.set_page_config(page_title="AgentRAM - DSA Memory Engine", layout="wide")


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
        num_bits=6,
    )
    vecs = embeddings[f"mem_{dim}"]
    limit = min(max_memories, len(metadata))
    ids = []
    texts = []
    imps = []
    for i in range(limit):
        ids.append(metadata[i]["id"])
        texts.append(metadata[i]["text"])
        imps.append(metadata[i]["importance"])
    mgr.load_initial(ids, texts, vecs[:limit], imps)
    return mgr


metadata, queries, encoder, embeddings = load_dataset()

st.title("AgentRAM: From-Scratch AI Agent Memory Engine")
st.caption("Built with custom LinkedList, Stack, CircularQueue, AVLTree, Quickselect, MergeSort, CountingSort, KD-Tree, and LSH")

with st.sidebar:
    st.header("Memory Configuration")
    dim = st.selectbox("Vector Dimensions", [8, 32, 64, 128, 384], index=1)
    max_memories = st.slider("Max Memory Capacity (AVL Bound)", 50, 2000, 300, step=50)
    recent_cap = st.slider("Circular Queue Size", 3, 25, 8)
    top_k = st.slider("Top-K Results", 1, 10, 5)
    reset_btn = st.button("Load / Reset Memory Store", use_container_width=True)

config_key = (dim, max_memories, recent_cap)
if "manager" not in st.session_state or st.session_state.get("config_key") != config_key or reset_btn:
    st.session_state["manager"] = build_manager(metadata, embeddings, dim, max_memories, recent_cap)
    st.session_state["config_key"] = config_key

mgr = st.session_state["manager"]

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Stored Memories", f"{len(mgr.memories)} / {mgr.max_memories}")
col_b.metric("Recent Queue", f"{mgr.recent_queue.size()} / {mgr.recent_queue.capacity}")
col_c.metric("Evicted (AVL)", len(mgr.evicted_log))
col_d.metric("Reasoning Steps", mgr.history.size())

tab1, tab2, tab3, tab4 = st.tabs([
    "Live Query Comparison",
    "Memory Manager & Internals",
    "Reasoning History & Undo",
    "Benchmarks & Plots",
])

with tab1:
    st.subheader("Compare Brute Force vs KD-Tree vs LSH")
    sample_questions = ["(Type my own question)"] + [q["question"] for q in queries[:30]]
    chosen_sample = st.selectbox("Pick a sample SQuAD question or type your own:", sample_questions)

    if chosen_sample == "(Type my own question)":
        query_text = st.text_input("Enter your question:", value="Who won Super Bowl 50?")
    else:
        query_text = st.text_input("Enter your question:", value=chosen_sample)

    if st.button("Search All 3 Indexes", type="primary"):
        q_vec = encode_text(query_text, encoder, dim)
        out = mgr.query_all(q_vec, k=top_k, query_text=query_text)

        m1, m2, m3 = st.columns(3)
        m1.metric("Brute Force Time", f"{out['timings_ms']['brute_force']:.3f} ms", "Recall: 1.00")
        m2.metric("KD-Tree Time", f"{out['timings_ms']['kd_tree']:.3f} ms", f"Recall: {out['recall']['kd_tree']:.2f}")
        m3.metric("LSH Time", f"{out['timings_ms']['lsh']:.3f} ms", f"Recall: {out['recall']['lsh']:.2f}")

        c1, c2, c3 = st.columns(3)
        method_cols = [
            ("Brute Force (Quickselect)", out["brute_force"], c1),
            ("KD-Tree", out["kd_tree"], c2),
            ("LSH (LinkedList Buckets)", out["lsh"], c3),
        ]

        for title, items, col in method_cols:
            with col:
                st.markdown(f"**{title}**")
                if len(items) == 0:
                    st.info("No candidate matches found in LSH buckets.")
                for rank, (dist, mem_id) in enumerate(items, start=1):
                    mem = mgr.memories.get(mem_id)
                    if mem is not None:
                        with st.expander(f"#{rank} | ID {mem_id} | Imp {mem['importance']} | Dist {dist:.4f}"):
                            st.write(mem["text"])

with tab2:
    st.subheader("Add New Memory (Bounded by AVL Tree)")
    new_text = st.text_area("Memory text:", value="AgentRAM uses an AVL tree to evict the lowest importance memory in O(log n) time.")
    new_imp = st.slider("Importance Level (1 = Least Useful, 10 = Critical)", 1, 10, 8)

    if st.button("Add Memory"):
        vec = encode_text(new_text, encoder, dim)
        new_id, evicted_id = mgr.add_memory(new_text, vec, importance=new_imp)
        if evicted_id is not None:
            st.warning(f"Memory full! Added memory #{new_id} and evicted lowest-importance memory #{evicted_id} via AVL Tree.")
        else:
            st.success(f"Added memory #{new_id} (importance={new_imp}).")

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Circular Queue (Most Recent Memories)**")
        recent_list = mgr.get_recent_memories()
        for mem in reversed(recent_list):
            st.write(f"- **#{mem['id']}** (Imp {mem['importance']}): {mem['text'][:100]}...")

        st.markdown("**AVL Eviction Log**")
        if len(mgr.evicted_log) == 0:
            st.info("No memories evicted yet.")
        else:
            for ev in reversed(mgr.evicted_log[-10:]):
                st.write(f"- Evicted **#{ev['id']}** (Imp {ev['importance']}): {ev['text'][:80]}...")

    with right_col:
        st.markdown("**Counting Sort: Memories Grouped by Importance**")
        grouped = mgr.group_by_importance()
        counts = {}
        for level in range(1, 11):
            counts[level] = 0
        for mem in grouped:
            lvl = mem["importance"]
            if lvl in counts:
                counts[lvl] += 1
        st.bar_chart(counts)

with tab3:
    st.subheader("Reasoning Timeline (Linked List) & Undo (Stack)")
    if st.button("Undo Last Step"):
        undone = mgr.undo_last_action()
        if undone is None:
            st.info("Stack is empty. Nothing to undo.")
        else:
            st.success(f"Undid Step {undone['step']} ({undone['action']}): {undone['description']}")

    timeline = mgr.history.get_timeline()
    if len(timeline) == 0:
        st.info("No reasoning steps recorded yet. Run a query or add a memory.")
    else:
        for step in reversed(timeline):
            st.write(f"**Step {step['step']} [{step['action']}]** — {step['description']}")

with tab4:
    st.subheader("Empirical Benchmarks (SQuAD v1.1)")
    results_path = os.path.join(ROOT_DIR, "benchmark", "results.json")
    plots_dir = os.path.join(ROOT_DIR, "benchmark", "plots")

    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            bench = json.load(f)

        p1, p2 = st.columns(2)
        with p1:
            st.image(os.path.join(plots_dir, "time_vs_n.png"), caption="Query Time vs N (32D)")
            st.image(os.path.join(plots_dir, "memory_vs_n.png"), caption="Memory Usage vs N (32D)")
            st.image(os.path.join(plots_dir, "time_vs_dim.png"), caption="Query Time vs Dimensions (N=1500)")
        with p2:
            st.image(os.path.join(plots_dir, "recall_vs_n.png"), caption="Recall@5 vs N (32D)")
            st.image(os.path.join(plots_dir, "recall_vs_dim.png"), caption="Recall@5 vs Dimensions (N=1500)")

        st.markdown("**Measured Results: Scaling N (32D)**")
        st.json(bench["scaling_n"])
        st.markdown("**Measured Results: Scaling Dimensions (N=1500)**")
        st.json(bench["scaling_dim"])
    else:
        st.warning("Run `benchmark/run_benchmarks.py` first to generate results and plots.")
