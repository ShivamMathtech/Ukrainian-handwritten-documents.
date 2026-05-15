from __future__ import annotations


def levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (left_char != right_char)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def character_error_rate(prediction: str, target: str) -> float:
    if not target:
        return 0.0 if not prediction else 1.0
    return levenshtein_distance(prediction, target) / len(target)


def page_character_error_rate(predictions: list[str], targets: list[str]) -> float:
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have the same length.")
    total_distance = sum(levenshtein_distance(pred, target) for pred, target in zip(predictions, targets))
    total_chars = sum(len(target) for target in targets)
    return total_distance / total_chars if total_chars else 0.0
