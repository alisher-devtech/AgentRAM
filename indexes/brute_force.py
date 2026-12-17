import numpy as np
from dsa.sorting import quickselect, merge_sort


class BruteForceIndex:
    def __init__(self):
        self.vectors = {}

    def build(self, ids, vectors):
        self.vectors = {}
        for i in range(len(ids)):
            self.vectors[ids[i]] = vectors[i]

    def insert(self, memory_id, vector):
        self.vectors[memory_id] = vector

    def delete(self, memory_id):
        if memory_id in self.vectors:
            del self.vectors[memory_id]
            return True
        return False

    def search(self, query_vector, k):
        if len(self.vectors) == 0 or k <= 0:
            return []

        distances = []
        for mem_id, vec in self.vectors.items():
            diff = vec - query_vector
            dist = float(np.dot(diff, diff))
            distances.append((dist, mem_id))

        top_k = quickselect(distances, k)
        return merge_sort(top_k)
