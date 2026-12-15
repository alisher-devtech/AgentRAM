class CircularQueue:
    def __init__(self, capacity=50):
        self.capacity = capacity
        self.arr = [None] * capacity
        self.front = 0
        self.rear = -1
        self.count = 0

    def isEmpty(self):
        return self.count == 0

    def isFull(self):
        return self.count == self.capacity

    def size(self):
        return self.count

    def enqueue(self, item):
        if self.isFull():
            return False
        self.rear = (self.rear + 1) % self.capacity
        self.arr[self.rear] = item
        self.count += 1
        return True

    def dequeue(self):
        if self.isEmpty():
            return None
        item = self.arr[self.front]
        self.arr[self.front] = None
        self.front = (self.front + 1) % self.capacity
        self.count -= 1
        return item

    def peekFront(self):
        if self.isEmpty():
            return None
        return self.arr[self.front]

    def toList(self):
        result = []
        for i in range(self.count):
            index = (self.front + i) % self.capacity
            result.append(self.arr[index])
        return result
