import time
from dsa.circular_queue import CircularQueue
from dsa.avl_tree import AVLTree
from dsa.sorting import counting_sort_by_importance
from indexes.brute_force import BruteForceIndex
from indexes.kd_tree import KDTreeIndex
from indexes.lsh import LSHIndex
from memory.reasoning_history import ReasoningHistory


class AgentMemoryManager:
    def __init__(self, max_memories=200, recent_capacity=10, num_tables=10, num_bits=8):
        self.max_memories = max_memories
        self.recent_queue = CircularQueue(recent_capacity)
        self.avl = AVLTree()
        self.brute_force = BruteForceIndex()
        self.kd_tree = KDTreeIndex()
        self.lsh = LSHIndex(num_tables=num_tables, num_bits=num_bits)
        self.memories = {}
        self.history = ReasoningHistory()
        self.next_id = 0
        self.evicted_log = []

    def load_initial(self, ids, texts, vectors, importances):
        limit = min(len(ids), self.max_memories)
        load_ids = []
        load_vecs = []

        for i in range(limit):
            mem_id = ids[i]
            text = texts[i]
            vec = vectors[i]
            imp = importances[i]

            self.memories[mem_id] = {
                "id": mem_id,
                "text": text,
                "importance": imp,
                "vector": vec,
            }
            self.avl.insert((imp, mem_id), mem_id)

            if self.recent_queue.isFull():
                self.recent_queue.dequeue()
            self.recent_queue.enqueue(mem_id)

            load_ids.append(mem_id)
            load_vecs.append(vec)
            if mem_id >= self.next_id:
                self.next_id = mem_id + 1

        self.brute_force.build(load_ids, load_vecs)
        self.kd_tree.build(load_ids, load_vecs)
        self.lsh.build(load_ids, load_vecs)

    def add_memory(self, text, vector, importance=5, record_history=True):
        evicted_id = None
        evicted_snapshot = None
        queue_removed_id = None

        if len(self.memories) >= self.max_memories:
            popped = self.avl.popMin()
            if popped is not None:
                evicted_key, evicted_id = popped
                if evicted_id in self.memories:
                    evicted_item = self.memories[evicted_id]
                    evicted_snapshot = {
                        "id": evicted_id,
                        "importance": evicted_item["importance"],
                        "text": evicted_item["text"],
                        "vector": evicted_item["vector"],
                    }
                    self.evicted_log.append({
                        "id": evicted_id,
                        "importance": evicted_item["importance"],
                        "text": evicted_item["text"],
                    })
                    del self.memories[evicted_id]
                self.brute_force.delete(evicted_id)
                self.kd_tree.delete(evicted_id)
                self.lsh.delete(evicted_id)

        mem_id = self.next_id
        self.next_id += 1

        self.memories[mem_id] = {
            "id": mem_id,
            "text": text,
            "importance": importance,
            "vector": vector,
        }
        self.avl.insert((importance, mem_id), mem_id)
        self.brute_force.insert(mem_id, vector)
        self.kd_tree.insert(mem_id, vector)
        self.lsh.insert(mem_id, vector)

        if self.recent_queue.isFull():
            queue_removed_id = self.recent_queue.dequeue()
        self.recent_queue.enqueue(mem_id)

        if record_history:
            short_text = text[:60]
            self.history.add_step(
                "ADD",
                f"Added memory #{mem_id} (importance={importance}): {short_text}",
                memory_id=mem_id,
                extra={
                    "evicted_snapshot": evicted_snapshot,
                    "queue_removed_id": queue_removed_id,
                },
            )

        return mem_id, evicted_id

    def undo_last_action(self):
        step = self.history.undo()
        if step is None:
            return None

        if step["action"] == "ADD":
            mem_id = step["memory_id"]
            if mem_id in self.memories:
                imp = self.memories[mem_id]["importance"]
                self.avl.delete((imp, mem_id))
                self.brute_force.delete(mem_id)
                self.kd_tree.delete(mem_id)
                self.lsh.delete(mem_id)
                del self.memories[mem_id]

            extra = step.get("extra") or {}
            queue_removed_id = extra.get("queue_removed_id")
            remaining_q = [qid for qid in self.recent_queue.toList() if qid != mem_id]
            if queue_removed_id is not None:
                remaining_q.insert(0, queue_removed_id)
            rebuilt_q = CircularQueue(self.recent_queue.capacity)
            for qid in remaining_q[-self.recent_queue.capacity:]:
                rebuilt_q.enqueue(qid)
            self.recent_queue = rebuilt_q

            evicted_snapshot = extra.get("evicted_snapshot")
            if evicted_snapshot is not None:
                ev_id = evicted_snapshot["id"]
                ev_imp = evicted_snapshot["importance"]
                ev_text = evicted_snapshot["text"]
                ev_vec = evicted_snapshot["vector"]
                self.memories[ev_id] = {
                    "id": ev_id,
                    "text": ev_text,
                    "importance": ev_imp,
                    "vector": ev_vec,
                }
                self.avl.insert((ev_imp, ev_id), ev_id)
                self.brute_force.insert(ev_id, ev_vec)
                self.kd_tree.insert(ev_id, ev_vec)
                self.lsh.insert(ev_id, ev_vec)
                if len(self.evicted_log) > 0 and self.evicted_log[-1]["id"] == ev_id:
                    self.evicted_log.pop()

        return step

    def _compute_recall(self, ground_truth, approx_results):
        if len(ground_truth) == 0:
            return 1.0
        gt_ids = set()
        for item in ground_truth:
            gt_ids.add(item[1])
        hits = 0
        for item in approx_results:
            if item[1] in gt_ids:
                hits += 1
        return hits / len(ground_truth)

    def query_all(self, query_vector, k=5, query_text=""):
        t0 = time.perf_counter()
        bf_res = self.brute_force.search(query_vector, k)
        bf_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        kd_res = self.kd_tree.search(query_vector, k)
        kd_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lsh_res = self.lsh.search(query_vector, k)
        lsh_ms = (time.perf_counter() - t0) * 1000.0

        kd_recall = self._compute_recall(bf_res, kd_res)
        lsh_recall = self._compute_recall(bf_res, lsh_res)

        top_id = None
        if len(bf_res) > 0:
            top_id = bf_res[0][1]

        short_q = query_text[:50] if query_text else "vector query"
        self.history.add_step(
            "QUERY",
            f"Queried '{short_q}' -> top match #{top_id}",
            memory_id=top_id,
        )

        return {
            "brute_force": bf_res,
            "kd_tree": kd_res,
            "lsh": lsh_res,
            "timings_ms": {
                "brute_force": bf_ms,
                "kd_tree": kd_ms,
                "lsh": lsh_ms,
            },
            "recall": {
                "brute_force": 1.0,
                "kd_tree": kd_recall,
                "lsh": lsh_recall,
            },
        }

    def query_index(self, method, query_vector, k=5, query_text="", record_history=True):
        index_map = {
            "Brute Force": self.brute_force,
            "KD-Tree": self.kd_tree,
            "LSH": self.lsh,
        }
        index_obj = index_map.get(method, self.brute_force)

        t0 = time.perf_counter()
        results = index_obj.search(query_vector, k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        top_id = results[0][1] if len(results) > 0 else None
        if record_history:
            short_q = query_text[:50] if query_text else "vector query"
            self.history.add_step(
                "QUERY",
                f"[{method}] Queried '{short_q}' -> top match #{top_id}",
                memory_id=top_id,
            )

        return results, elapsed_ms

    def get_total_stored_chars(self):
        return sum(len(mem["text"]) for mem in self.memories.values())

    def get_recent_memories(self):
        recent_ids = self.recent_queue.toList()
        result = []
        for mem_id in recent_ids:
            if mem_id in self.memories:
                result.append(self.memories[mem_id])
        return result

    def group_by_importance(self):
        all_mems = list(self.memories.values())
        return counting_sort_by_importance(all_mems, 10)
