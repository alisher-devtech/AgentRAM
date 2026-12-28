import argparse
import gc
import json
import os
import time
import tracemalloc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from indexes.brute_force import BruteForceIndex
from indexes.kd_tree import KDTreeIndex
from indexes.lsh import LSHIndex


def compute_recall(gt_list, approx_list):
    if len(gt_list) == 0:
        return 1.0
    gt_ids = set()
    for item in gt_list:
        gt_ids.add(item[1])
    hits = 0
    for item in approx_list:
        if item[1] in gt_ids:
            hits += 1
    return hits / len(gt_list)


def measure_build_and_memory(index_obj, ids, vectors):
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    index_obj.build(ids, vectors)
    build_ms = (time.perf_counter() - t0) * 1000.0
    current_bytes, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem_kb = current_bytes / 1024.0
    return build_ms, mem_kb


def measure_queries(index_obj, query_vectors, k, ground_truth=None):
    total_ms = 0.0
    total_recall = 0.0
    all_results = []

    for i in range(len(query_vectors)):
        q = query_vectors[i]
        t0 = time.perf_counter()
        res = index_obj.search(q, k)
        total_ms += (time.perf_counter() - t0) * 1000.0
        all_results.append(res)
        if ground_truth is not None:
            total_recall += compute_recall(ground_truth[i], res)

    avg_ms = total_ms / len(query_vectors)
    avg_recall = 1.0
    if ground_truth is not None:
        avg_recall = total_recall / len(query_vectors)
    return avg_ms, avg_recall, all_results


def save_line_plot(x_vals, y_series, title, xlabel, ylabel, out_path):
    plt.figure(figsize=(7, 4.5), facecolor="#FFFFFF")
    ax = plt.gca()
    ax.set_facecolor("#FFFFFF")

    colors = {
        "Brute Force": "#2563EB",
        "KD-Tree": "#16A34A",
        "LSH": "#EA580C",
    }
    markers = {
        "Brute Force": "o",
        "KD-Tree": "s",
        "LSH": "^",
    }

    for label, y_vals in y_series.items():
        plt.plot(
            x_vals,
            y_vals,
            marker=markers[label],
            color=colors[label],
            linewidth=2,
            label=label,
        )

    plt.title(title, fontsize=12, fontweight="bold", color="#1F2937")
    plt.xlabel(xlabel, fontsize=10, color="#374151")
    plt.ylabel(ylabel, fontsize=10, color="#374151")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_all(dim_key=32, base_dir="."):
    plots_dir = os.path.join(base_dir, "benchmark", "plots")
    results_path = os.path.join(base_dir, "benchmark", "results.json")
    os.makedirs(plots_dir, exist_ok=True)
    data = np.load(os.path.join(base_dir, "data", "embeddings.npz"))
    k = 5
    mem_full = data["mem_384"]
    qry_full = data["qry_384"]
    total_n = mem_full.shape[0]
    num_queries = min(33, qry_full.shape[0])
    lsh_tables = 12
    lsh_bits = 6 if total_n < 1000 else 8

    # Normalize requested dimension key to one stored in embeddings.npz
    valid_keys = [8, 32, 64, 128, 384]
    if dim_key not in valid_keys:
        dim_key = min(valid_keys, key=lambda dk: abs(int(data[f"mem_{dk}"].shape[1]) - dim_key))
    mem_n = data[f"mem_{dim_key}"]
    qry_n = data[f"qry_{dim_key}"][:num_queries]
    scaling_n_dim = int(mem_n.shape[1])

    # Warm up NumPy / RNG / index classes so first tracemalloc reading is clean
    warm_n = min(20, total_n)
    warm_ids = list(range(warm_n))
    warm_vecs = mem_n[:warm_n]
    warm_q = qry_n[0]
    for warm_idx in [
        BruteForceIndex(),
        KDTreeIndex(),
        LSHIndex(num_tables=lsh_tables, num_bits=lsh_bits, seed=42),
    ]:
        warm_idx.build(warm_ids, warm_vecs)
        warm_idx.search(warm_q, k)
    gc.collect()

    base_ns = [50, 100, 150, 200, 250, 290] if total_n <= 500 else [200, 500, 1000, 2000, 3500, 5000]
    n_values = sorted({min(n, total_n) for n in base_ns if n <= total_n} | {total_n})

    scaling_n = {
        "n_values": n_values,
        "time_ms": {"Brute Force": [], "KD-Tree": [], "LSH": []},
        "recall": {"Brute Force": [], "KD-Tree": [], "LSH": []},
        "memory_kb": {"Brute Force": [], "KD-Tree": [], "LSH": []},
    }

    for n in n_values:
        print(f"Benchmarking N={n} ({scaling_n_dim}D)...")
        ids = list(range(n))
        vecs = mem_n[:n]

        bf = BruteForceIndex()
        _, bf_mem = measure_build_and_memory(bf, ids, vecs)
        bf_time, _, gt = measure_queries(bf, qry_n, k)

        kd = KDTreeIndex()
        _, kd_mem = measure_build_and_memory(kd, ids, vecs)
        kd_time, kd_rec, _ = measure_queries(kd, qry_n, k, gt)

        lsh = LSHIndex(num_tables=lsh_tables, num_bits=lsh_bits, seed=42)
        _, lsh_mem = measure_build_and_memory(lsh, ids, vecs)
        lsh_time, lsh_rec, _ = measure_queries(lsh, qry_n, k, gt)

        scaling_n["time_ms"]["Brute Force"].append(round(bf_time, 4))
        scaling_n["time_ms"]["KD-Tree"].append(round(kd_time, 4))
        scaling_n["time_ms"]["LSH"].append(round(lsh_time, 4))

        scaling_n["recall"]["Brute Force"].append(1.0)
        scaling_n["recall"]["KD-Tree"].append(round(kd_rec, 4))
        scaling_n["recall"]["LSH"].append(round(lsh_rec, 4))

        scaling_n["memory_kb"]["Brute Force"].append(round(bf_mem, 2))
        scaling_n["memory_kb"]["KD-Tree"].append(round(kd_mem, 2))
        scaling_n["memory_kb"]["LSH"].append(round(lsh_mem, 2))

    dim_keys = [8, 32, 64, 128, 384]
    dim_values = [int(data[f"mem_{dk}"].shape[1]) for dk in dim_keys]
    n_dim_test = min(1500, total_n)
    ids_dim = list(range(n_dim_test))

    scaling_dim = {
        "dim_values": dim_values,
        "time_ms": {"Brute Force": [], "KD-Tree": [], "LSH": []},
        "recall": {"Brute Force": [], "KD-Tree": [], "LSH": []},
        "memory_kb": {"Brute Force": [], "KD-Tree": [], "LSH": []},
    }

    for dk, actual_dim in zip(dim_keys, dim_values):
        print(f"Benchmarking D={actual_dim} (N={n_dim_test})...")
        vecs = data[f"mem_{dk}"][:n_dim_test]
        qrys = data[f"qry_{dk}"][:num_queries]

        bf = BruteForceIndex()
        _, bf_mem = measure_build_and_memory(bf, ids_dim, vecs)
        bf_time, _, gt = measure_queries(bf, qrys, k)

        kd = KDTreeIndex()
        _, kd_mem = measure_build_and_memory(kd, ids_dim, vecs)
        kd_time, kd_rec, _ = measure_queries(kd, qrys, k, gt)

        lsh = LSHIndex(num_tables=lsh_tables, num_bits=lsh_bits, seed=42)
        _, lsh_mem = measure_build_and_memory(lsh, ids_dim, vecs)
        lsh_time, lsh_rec, _ = measure_queries(lsh, qrys, k, gt)

        scaling_dim["time_ms"]["Brute Force"].append(round(bf_time, 4))
        scaling_dim["time_ms"]["KD-Tree"].append(round(kd_time, 4))
        scaling_dim["time_ms"]["LSH"].append(round(lsh_time, 4))

        scaling_dim["recall"]["Brute Force"].append(1.0)
        scaling_dim["recall"]["KD-Tree"].append(round(kd_rec, 4))
        scaling_dim["recall"]["LSH"].append(round(lsh_rec, 4))

        scaling_dim["memory_kb"]["Brute Force"].append(round(bf_mem, 2))
        scaling_dim["memory_kb"]["KD-Tree"].append(round(kd_mem, 2))
        scaling_dim["memory_kb"]["LSH"].append(round(lsh_mem, 2))

    results = {
        "config": {
            "dataset": "Official UET Lahore (uet.edu.pk + Wikipedia)",
            "total_records": total_n,
            "k": k,
            "num_queries": num_queries,
            "lsh_num_tables": lsh_tables,
            "lsh_num_bits": lsh_bits,
            "scaling_n_dim": scaling_n_dim,
            "scaling_n_dim_key": dim_key,
            "n_dim_test": n_dim_test,
        },
        "scaling_n": scaling_n,
        "scaling_dim": scaling_dim,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    save_line_plot(
        n_values,
        scaling_n["time_ms"],
        f"Query Time vs Number of Memories (UET Lahore, {scaling_n_dim}D)",
        "Number of Memories (N)",
        "Avg Query Time (ms)",
        os.path.join(plots_dir, "time_vs_n.png"),
    )
    save_line_plot(
        n_values,
        scaling_n["recall"],
        f"Recall@5 vs Number of Memories (UET Lahore, {scaling_n_dim}D)",
        "Number of Memories (N)",
        "Recall@5",
        os.path.join(plots_dir, "recall_vs_n.png"),
    )
    save_line_plot(
        n_values,
        scaling_n["memory_kb"],
        f"Index Memory Usage vs Number of Memories (UET Lahore, {scaling_n_dim}D)",
        "Number of Memories (N)",
        "Memory (KB)",
        os.path.join(plots_dir, "memory_vs_n.png"),
    )
    save_line_plot(
        dim_values,
        scaling_dim["time_ms"],
        f"Query Time vs Vector Dimensions (UET Lahore, N={n_dim_test})",
        "Dimensions (D)",
        "Avg Query Time (ms)",
        os.path.join(plots_dir, "time_vs_dim.png"),
    )
    save_line_plot(
        dim_values,
        scaling_dim["recall"],
        f"Recall@5 vs Vector Dimensions (UET Lahore, N={n_dim_test})",
        "Dimensions (D)",
        "Recall@5",
        os.path.join(plots_dir, "recall_vs_dim.png"),
    )
    print("Benchmarks complete and plots saved!")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AgentRAM scaling benchmarks.")
    parser.add_argument(
        "--dim",
        type=int,
        default=32,
        help="Dimension used for scaling-N plots (8, 32, 64, 128, 289/384).",
    )
    args = parser.parse_args()
    run_all(dim_key=args.dim)
