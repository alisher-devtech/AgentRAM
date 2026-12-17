def partition(arr, left, right):
    mid = (left + right) // 2
    arr[mid], arr[right] = arr[right], arr[mid]
    pivot = arr[right]
    i = left
    for j in range(left, right):
        if arr[j] <= pivot:
            arr[i], arr[j] = arr[j], arr[i]
            i += 1
    arr[i], arr[right] = arr[right], arr[i]
    return i


def quickselect(items, k):
    if k <= 0:
        return []
    arr = list(items)
    if k >= len(arr):
        return arr

    left = 0
    right = len(arr) - 1
    target = k - 1

    while left <= right:
        pivot_index = partition(arr, left, right)
        if pivot_index == target:
            break
        elif pivot_index < target:
            left = pivot_index + 1
        else:
            right = pivot_index - 1

    return arr[:k]


def merge(left_list, right_list):
    result = []
    i = 0
    j = 0
    while i < len(left_list) and j < len(right_list):
        if left_list[i] <= right_list[j]:
            result.append(left_list[i])
            i += 1
        else:
            result.append(right_list[j])
            j += 1
    while i < len(left_list):
        result.append(left_list[i])
        i += 1
    while j < len(right_list):
        result.append(right_list[j])
        j += 1
    return result


def merge_sort(items):
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left_half = merge_sort(items[:mid])
    right_half = merge_sort(items[mid:])
    return merge(left_half, right_half)


def counting_sort_by_importance(memories, max_level=10):
    if len(memories) == 0:
        return []

    counts = [0] * (max_level + 1)
    for mem in memories:
        level = mem["importance"]
        if level < 1:
            level = 1
        if level > max_level:
            level = max_level
        counts[level] += 1

    for i in range(1, max_level + 1):
        counts[i] += counts[i - 1]

    output = [None] * len(memories)
    for i in range(len(memories) - 1, -1, -1):
        mem = memories[i]
        level = mem["importance"]
        if level < 1:
            level = 1
        if level > max_level:
            level = max_level
        pos = counts[level] - 1
        output[pos] = mem
        counts[level] -= 1

    return output
