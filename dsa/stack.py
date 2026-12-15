class Stack:
    def __init__(self, capacity=1000):
        self.capacity = capacity
        self.arr = [None] * capacity
        self.top = -1

    def isEmpty(self):
        return self.top == -1

    def isFull(self):
        return self.top == self.capacity - 1

    def size(self):
        return self.top + 1

    def push(self, item):
        if self.isFull():
            return False
        self.top += 1
        self.arr[self.top] = item
        return True

    def pop(self):
        if self.isEmpty():
            return None
        item = self.arr[self.top]
        self.arr[self.top] = None
        self.top -= 1
        return item

    def peek(self):
        if self.isEmpty():
            return None
        return self.arr[self.top]

    def clear(self):
        while not self.isEmpty():
            self.pop()

    def toList(self):
        result = []
        for i in range(self.top + 1):
            result.append(self.arr[i])
        return result
