import numpy as np
from dsa.sorting import merge_sort


class KDNode:
    def __init__(self, memory_id, vector, axis):
        self.memory_id = memory_id
        self.vector = vector
        self.axis = axis
        self.left = None
        self.right = None


class KDTreeIndex:
    def __init__(self):
        self.root = None
        self.vectors = {}
        self.deleted = set()
        self.dim = 0

    def build(self, ids, vectors):
        self.vectors = {}
        self.deleted = set()
        if len(ids) == 0:
            self.root = None
            return

        self.dim = len(vectors[0])
        points = []
        for i in range(len(ids)):
            mem_id = ids[i]
            vec = vectors[i]
            self.vectors[mem_id] = vec
            points.append((mem_id, vec))

        self.root = self._buildTree(points, 0)

    def _buildTree(self, points, depth):
        if len(points) == 0:
            return None

        axis = depth % self.dim
        keyed = []
        for i in range(len(points)):
            val = float(points[i][1][axis])
            keyed.append((val, i))

        sorted_keyed = merge_sort(keyed)
        mid = len(sorted_keyed) // 2
        mid_index = sorted_keyed[mid][1]
        mid_id, mid_vec = points[mid_index]

        left_points = []
        for i in range(mid):
            left_points.append(points[sorted_keyed[i][1]])

        right_points = []
        for i in range(mid + 1, len(sorted_keyed)):
            right_points.append(points[sorted_keyed[i][1]])

        node = KDNode(mid_id, mid_vec, axis)
        node.left = self._buildTree(left_points, depth + 1)
        node.right = self._buildTree(right_points, depth + 1)
        return node

    def insert(self, memory_id, vector):
        if self.dim == 0:
            self.dim = len(vector)
        self.vectors[memory_id] = vector
        if memory_id in self.deleted:
            self.deleted.remove(memory_id)
        self.root = self._insertNode(self.root, memory_id, vector, 0)

    def _insertNode(self, node, memory_id, vector, depth):
        axis = depth % self.dim
        if node is None:
            return KDNode(memory_id, vector, axis)
        if vector[node.axis] < node.vector[node.axis]:
            node.left = self._insertNode(node.left, memory_id, vector, depth + 1)
        else:
            node.right = self._insertNode(node.right, memory_id, vector, depth + 1)
        return node

    def delete(self, memory_id):
        if memory_id not in self.vectors:
            return False
        del self.vectors[memory_id]
        self.deleted.add(memory_id)
        return True

    def _addBest(self, best, dist, mem_id, k):
        if len(best) < k:
            best.append((dist, mem_id))
            best.sort()
        elif dist < best[-1][0]:
            best[-1] = (dist, mem_id)
            best.sort()

    def search(self, query_vector, k):
        if self.root is None or k <= 0:
            return []
        best = []
        self._searchNode(self.root, query_vector, k, best)
        return best

    def _searchNode(self, node, query_vector, k, best):
        if node is None:
            return

        if node.memory_id not in self.deleted:
            diff_vec = node.vector - query_vector
            dist = float(np.dot(diff_vec, diff_vec))
            self._addBest(best, dist, node.memory_id, k)

        axis = node.axis
        diff = float(query_vector[axis] - node.vector[axis])

        if diff < 0:
            near_branch = node.left
            far_branch = node.right
        else:
            near_branch = node.right
            far_branch = node.left

        self._searchNode(near_branch, query_vector, k, best)

        if len(best) < k or (diff * diff) < best[-1][0]:
            self._searchNode(far_branch, query_vector, k, best)
