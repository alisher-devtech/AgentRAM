from dsa.linked_list import LinkedList
from dsa.stack import Stack


class ReasoningHistory:
    def __init__(self, capacity=500):
        self.timeline = LinkedList()
        self.undo_stack = Stack(capacity)
        self.step_counter = 0

    def add_step(self, action, description, memory_id=None, extra=None):
        self.step_counter += 1
        step = {
            "step": self.step_counter,
            "action": action,
            "description": description,
            "memory_id": memory_id,
            "extra": extra,
        }
        self.timeline.insertAtEnd(step)
        self.undo_stack.push(step)
        return step

    def undo(self):
        if self.undo_stack.isEmpty():
            return None
        last_step = self.undo_stack.pop()
        self.timeline.deleteValue(last_step)
        return last_step

    def get_timeline(self):
        return self.timeline.toList()

    def get_stack(self):
        return self.undo_stack.toList()

    def size(self):
        return self.timeline.size()
