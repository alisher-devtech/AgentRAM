import numpy as np
from dsa.linked_list import LinkedList
from dsa.sorting import quickselect, merge_sort


class LSHIndex:
    def __init__(self, num_tables=10, num_bits=8, seed=42):
        self.num_tables = num_tables
        self.num_bits = num_bits
        self.seed = seed
        self.dim = 0
        self.hyperplanes = []
        self.tables = []
        self.vectors = {}

    def _initTables(self, dim):
        self.dim = dim
        rng = np.random.RandomState(self.seed)
        self.hyperplanes = []
        self.tables = []
        for _ in range(self.num_tables):
            planes = rng.randn(self.num_bits, dim).astype(np.float32)
            self.hyperplanes.append(planes)
            self.tables.append({})

    def _hash(self, vector, table_idx):
        planes = self.hyperplanes[table_idx]
        dots = np.dot(planes, vector)
        bits = []
        for val in dots:
            if val >= 0:
                bits.append("1")
            else:
                bits.append("0")
        return "".join(bits)

    def build(self, ids, vectors):
        self.vectors = {}
        if len(ids) == 0:
            self.tables = []
            return
        self._initTables(len(vectors[0]))
        for i in range(len(ids)):
            self.insert(ids[i], vectors[i])

    def insert(self, memory_id, vector):
        if len(self.tables) == 0:
            self._initTables(len(vector))
        self.vectors[memory_id] = vector
        for t in range(self.num_tables):
            code = self._hash(vector, t)
            if code not in self.tables[t]:
                self.tables[t][code] = LinkedList()
            self.tables[t][code].insertAtEnd(memory_id)

    def delete(self, memory_id):
        if memory_id not in self.vectors:
            return False
        vector = self.vectors[memory_id]
        del self.vectors[memory_id]
        for t in range(self.num_tables):
            code = self._hash(vector, t)
            if code in self.tables[t]:
                self.tables[t][code].deleteValue(memory_id)
        return True

    def search(self, query_vector, k):
        if len(self.vectors) == 0 or k <= 0:
            return []

        candidates = set()
        for t in range(self.num_tables):
            code = self._hash(query_vector, t)
            if code in self.tables[t]:
                bucket_items = self.tables[t][code].toList()
                for mem_id in bucket_items:
                    if mem_id in self.vectors:
                        candidates.add(mem_id)

        distances = []
        for mem_id in candidates:
            vec = self.vectors[mem_id]
            diff = vec - query_vector
            dist = float(np.dot(diff, diff))
            distances.append((dist, mem_id))

        top_k = quickselect(distances, k)
        return merge_sort(top_k)
