import pandas as pd

from app.services.column_role_analyser import analyse_dataset_roles

def build_prediction_context(
    df: pd.DataFrame,
    target_column: str
):
    roles = analyse_dataset_roles(df)

    target_info = next(
        (col for col in roles if col["column"] == target_column),
        None
    )

    if target_info is None:
        return {
            "error": "Target column not found",
            "available_columns": [col["column"] for col in roles]
        }

    helper_columns = []
    ignored_columns = []

    for col in roles:
        column_name = col["column"]
        role = col["role"]

        if column_name == target_column:
            ignored_columns.append({
                "column": column_name,
                "role": role,
                "reason": "This is the target column."
            })
            continue

        column_name_clean = column_name.lower().replace("_", " ")

        target_leak_terms = [
            "object type",
            "object types",
            "obj type",
            "obj types",
            "type description",
            "types description",
            "types_description",
        ]

        is_target_leak = any(
            term in column_name_clean
            for term in target_leak_terms
        )

        if is_target_leak:
            ignored_columns.append({
                "column": column_name,
                "role": role,
                "reason": "Ignored because it appears to describe the target value and may leak the answer."
            })
            continue

        if role == "description_field":
            helper_columns.append({
                "column": column_name,
                "role": role,
                "weight": 1.0,
                "reason": "Description fields are useful for semantic prediction."
            })

        elif role == "identifier_field":
            helper_columns.append({
                "column": column_name,
                "role": role,
                "weight": 0.4,
                "reason": "Identifier fields may contain useful patterns, but can be noisy."
            })

        elif role in ["categorical_field", "categorical_code_field"]:
            helper_columns.append({
                "column": column_name,
                "role": role,
                "weight": 0.6,
                "reason": "Categorical fields can provide useful context."
            })

        elif role == "numeric_field":
            helper_columns.append({
                "column": column_name,
                "role": role,
                "weight": 0.2,
                "reason": "Numeric fields may provide weak supporting context."
            })

        else:
            ignored_columns.append({
                "column": column_name,
                "role": role,
                "reason": "Column role is unclear."
            })

    return {
        "target_column": target_column,
        "target_role": target_info["role"],
        "helper_columns": helper_columns,
        "ignored_columns": ignored_columns
    }