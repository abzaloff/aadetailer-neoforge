"""Display folder-aware checkpoint labels without changing unique legacy IDs."""
from collections import Counter

SAME = "Use same checkpoint"


def checkpoint_choices(full_names, short_names):
    full_names, short_names = list(full_names), list(short_names)
    if len(full_names) != len(short_names):
        # A concurrent rescan could invalidate positional correspondence.
        return [(SAME, SAME)] + [(name, name) for name in full_names]
    counts = Counter(short_names)
    return [(SAME, SAME)] + [
        (full, short if counts[short] == 1 else full)
        for full, short in zip(full_names, short_names)
    ]


def filter_checkpoint_choices(choices, query, selected):
    def normalized(value):
        return str(value or "").casefold().replace("\\", "/")

    tokens = normalized(query).split()
    return [
        (label, value) for label, value in choices
        if value == SAME or value == selected
        or all(token in normalized(label + " " + value) for token in tokens)
    ]
