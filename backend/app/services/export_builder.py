import json
from io import BytesIO, StringIO
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd


def parse_approved_selections(selections_json: str) -> list[dict]:
    try:
        selections = json.loads(selections_json)
    except json.JSONDecodeError as exc:
        raise ValueError("Selections must be valid JSON.") from exc

    if not isinstance(selections, list):
        raise ValueError("Selections JSON must be a list.")

    parsed = []

    for selection in selections:
        if not isinstance(selection, dict):
            raise ValueError("Each selection must be an object.")

        if "row_index" not in selection or "value" not in selection:
            raise ValueError("Each selection must include row_index and value.")

        parsed.append({
            "row_index": int(selection["row_index"]),
            "value": str(selection["value"]).strip(),
            "status": selection.get("status", ""),
            "source": selection.get("source", ""),
            "confidence": selection.get("confidence", ""),
            "evidence": selection.get("evidence", "")
        })

    return parsed


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def build_completed_dataset_export(
    df: pd.DataFrame,
    target_column: str,
    selections_json: str
) -> bytes:
    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    selections = parse_approved_selections(selections_json)
    completed_df = df.copy()
    review_rows = []

    for selection in selections:
        row_index = selection["row_index"]

        if row_index not in completed_df.index:
            review_rows.append({
                **selection,
                "applied": False,
                "reason": "Row index not found.",
                "previous_value": ""
            })
            continue

        previous_value = completed_df.at[row_index, target_column]
        completed_df.at[row_index, target_column] = selection["value"]

        review_rows.append({
            **selection,
            "applied": True,
            "reason": "Applied to target column.",
            "previous_value": "" if pd.isna(previous_value) else previous_value
        })

    review_df = pd.DataFrame(review_rows)
    zip_buffer = BytesIO()

    with ZipFile(zip_buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("completed_dataset.csv", dataframe_to_csv_bytes(completed_df))
        archive.writestr("review_results.csv", dataframe_to_csv_bytes(review_df))

    zip_buffer.seek(0)
    return zip_buffer.getvalue()
