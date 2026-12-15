class AVLNode:
    def __init__(self, key, data=None):
        self.key = key
        self.data = data
        self.left = None
        self.right = None
        self.height = 1


class AVLTree:
    def __init__(self):
        self.root = None
        self.count = 0

    def isEmpty(self):
        return self.root is None

    def size(self):
        return self.count

    def getHeight(self, node):
        if node is None:
            return 0
        return node.height

    def getBalance(self, node):
        if node is None:
            return 0
        return self.getHeight(node.left) - self.getHeight(node.right)

    def updateHeight(self, node):
        left_h = self.getHeight(node.left)
        right_h = self.getHeight(node.right)
        if left_h > right_h:
            node.height = 1 + left_h
        else:
            node.height = 1 + right_h

    def rotateRight(self, y):
        x = y.left
        t2 = x.right
        x.right = y
        y.left = t2
        self.updateHeight(y)
        self.updateHeight(x)
        return x

    def rotateLeft(self, x):
        y = x.right
        t2 = y.left
        y.left = x
        x.right = t2
        self.updateHeight(x)
        self.updateHeight(y)
        return y

    def insert(self, key, data=None):
        self.root, inserted = self._insertNode(self.root, key, data)
        if inserted:
            self.count += 1

    def _insertNode(self, node, key, data):
        if node is None:
            return AVLNode(key, data), True

        if key < node.key:
            node.left, inserted = self._insertNode(node.left, key, data)
        elif key > node.key:
            node.right, inserted = self._insertNode(node.right, key, data)
        else:
            node.data = data
            return node, False

        self.updateHeight(node)
        balance = self.getBalance(node)

        if balance > 1 and key < node.left.key:
            return self.rotateRight(node), inserted

        if balance < -1 and key > node.right.key:
            return self.rotateLeft(node), inserted

        if balance > 1 and key > node.left.key:
            node.left = self.rotateLeft(node.left)
            return self.rotateRight(node), inserted

        if balance < -1 and key < node.right.key:
            node.right = self.rotateRight(node.right)
            return self.rotateLeft(node), inserted

        return node, inserted

    def _minNode(self, node):
        temp = node
        while temp.left is not None:
            temp = temp.left
        return temp

    def findMin(self):
        if self.root is None:
            return None
        min_node = self._minNode(self.root)
        return min_node.key, min_node.data

    def delete(self, key):
        self.root, deleted = self._deleteNode(self.root, key)
        if deleted:
            self.count -= 1
        return deleted

    def _deleteNode(self, node, key):
        if node is None:
            return None, False

        if key < node.key:
            node.left, deleted = self._deleteNode(node.left, key)
        elif key > node.key:
            node.right, deleted = self._deleteNode(node.right, key)
        else:
            deleted = True
            if node.left is None:
                return node.right, True
            elif node.right is None:
                return node.left, True
            succ = self._minNode(node.right)
            node.key = succ.key
            node.data = succ.data
            node.right, _ = self._deleteNode(node.right, succ.key)

        if node is None:
            return None, deleted

        self.updateHeight(node)
        balance = self.getBalance(node)

        if balance > 1 and self.getBalance(node.left) >= 0:
            return self.rotateRight(node), deleted

        if balance > 1 and self.getBalance(node.left) < 0:
            node.left = self.rotateLeft(node.left)
            return self.rotateRight(node), deleted

        if balance < -1 and self.getBalance(node.right) <= 0:
            return self.rotateLeft(node), deleted

        if balance < -1 and self.getBalance(node.right) > 0:
            node.right = self.rotateRight(node.right)
            return self.rotateLeft(node), deleted

        return node, deleted

    def popMin(self):
        if self.root is None:
            return None
        min_key, min_data = self.findMin()
        self.delete(min_key)
        return min_key, min_data

    def inOrder(self):
        result = []
        self._inOrderHelper(self.root, result)
        return result

    def _inOrderHelper(self, node, result):
        if node is None:
            return
        self._inOrderHelper(node.left, result)
        result.append((node.key, node.data))
        self._inOrderHelper(node.right, result)
