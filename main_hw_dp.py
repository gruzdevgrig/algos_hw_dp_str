def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """
    Наивный поиск всех вхождений pattern в text (включая перекрывающиеся).
    Временная сложность: O(N * M) в худшем случае, O(N) в среднем на большом алфавите.
    Пространственная сложность: O(1) доп. памяти (без учёта списка ответа).
    """
    if not pattern:
        return [], 0
    n, m = len(text), len(pattern)
    if m > n:
        return [], 0

    occurrences: list[int] = []
    comparisons = 0

    for i in range(n - m + 1):
        match = True
        for j in range(m):
            comparisons += 1
            if text[i + j] != pattern[j]:
                match = False
                break
        if match:
            occurrences.append(i)

    return occurrences, comparisons