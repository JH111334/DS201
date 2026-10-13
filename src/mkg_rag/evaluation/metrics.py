"""Metric retrieval cho gold đã judged; không thay evaluator paper."""


def recall_at_k(ranking: list[str], gold: set[str], k: int) -> float:
    """Tính recall với denominator explicit và không nhận gold rỗng."""
    if not gold or type(k) is not int or k <= 0:
        raise ValueError("Recall cần gold đã judged và k dương")
    return len(set(ranking[:k]) & gold) / len(gold)
