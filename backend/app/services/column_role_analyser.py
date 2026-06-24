import pandas as pd


def is_missing(value) -> bool:
    return pd.isna(value) or str(value).strip() == ""


def looks_numeric(values: list[str]) -> bool:
    if not values:
        return False

    numeric_count = 0

    for value in values[:1000]:
        try:
            float(value)
            numeric_count += 1
        except ValueError:
            pass

    return numeric_count / min(len(values), 1000) > 0.8


def average_length(values: list[str]) -> float:
    if not values:
        return 0

    return sum(len(v) for v in values) / len(values)


def analyse_column_role(df: pd.DataFrame, column_name: str):
    series = df[column_name]

    values = [
        str(v).strip()
        for v in series
        if not is_missing(v)
    ]

    total_rows = len(series)
    non_missing_count = len(values)
    unique_count = len(set(values))
    avg_len = average_length(values)

    unique_ratio = unique_count / non_missing_count if non_missing_count else 0

    lower_name = column_name.lower()

    role = "unknown_field"
    reason = "Could not confidently determine role."

    if looks_numeric(values):
        role = "numeric_field"
        reason = "Most values are numeric."

    elif "description" in lower_name or "desc" in lower_name:
        role = "description_field"
        reason = "Column name suggests a description field."

    elif unique_ratio > 0.85 and avg_len > 8:
        role = "identifier_field"
        reason = "Most values are unique and relatively long."

    elif unique_count <= 20:
        role = "categorical_field"
        reason = "Column has a small number of repeated values."

    elif avg_len <= 8 and unique_ratio < 0.4:
        role = "categorical_code_field"
        reason = "Values are short, repeated, and code-like."

    elif avg_len > 20:
        role = "description_field"
        reason = "Values are long text-like entries."

    return {
        "column": column_name,
        "role": role,
        "reason": reason,
        "non_missing_count": non_missing_count,
        "missing_count": total_rows - non_missing_count,
        "unique_count": unique_count,
        "unique_ratio": round(unique_ratio, 3),
        "average_length": round(avg_len, 2)
    }


def analyse_dataset_roles(df: pd.DataFrame):
    return [
        analyse_column_role(df, column)
        for column in df.columns
    ]