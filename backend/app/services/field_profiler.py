import re
import pandas as pd
from collections import Counter


def is_missing(value) -> bool:
    return pd.isna(value) or str(value).strip() == ""


def get_pattern_shape(value: str) -> str:
    """
    MNHL     -> AAAA
    TXPR     -> AAAA
    MAT-001  -> AAA-NNN
    """

    result = []

    for char in str(value):
        if char.isalpha():
            result.append("A")
        elif char.isdigit():
            result.append("N")
        else:
            result.append(char)

    return "".join(result)


def profile_column(
    df: pd.DataFrame,
    column_name: str
):
    series = df[column_name]

    missing_count = int(series.apply(is_missing).sum())

    values = [
        str(v).strip()
        for v in series
        if not is_missing(v)
    ]

    unique_count = len(set(values))

    avg_length = (
        round(sum(len(v) for v in values) / len(values), 2)
        if values
        else 0
    )

    pattern_counter = Counter(
        get_pattern_shape(v)
        for v in values[:10000]
    )

    top_values = Counter(values).most_common(10)

    field_type = "unknown"

    if all(v.replace(".", "", 1).isdigit() for v in values[:1000]):
        field_type = "numeric"

    elif avg_length <= 8 and unique_count < len(values) * 0.25:
        field_type = "categorical_code"

    elif avg_length > 15:
        field_type = "description"

    strategy = {
        "categorical_code": "classification",
        "description": "semantic_similarity",
        "numeric": "statistical_inference",
        "unknown": "manual_review"
    }.get(field_type, "manual_review")

    return {
        "column": column_name,
        "field_type": field_type,
        "missing_count": missing_count,
        "unique_count": unique_count,
        "average_length": avg_length,
        "top_patterns": [
            {
                "pattern": pattern,
                "count": count
            }
            for pattern, count in pattern_counter.most_common(10)
        ],
        "top_values": [
            {
                "value": value,
                "count": count
            }
            for value, count in top_values
        ],
        "recommended_strategy": strategy
    }