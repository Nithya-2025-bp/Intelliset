from fastapi import APIRouter, UploadFile, File, Form

from app.services.file_parser import parse_uploaded_file

router = APIRouter()


def find_matching_column(columns, requested_column: str):
    requested_clean = requested_column.strip().lower()

    for column in columns:
        if str(column).strip().lower() == requested_clean:
            return column

    return None


@router.post("/missing-fields")
async def get_missing_fields(
    file: UploadFile = File(...),
    missing_column: str = Form(...),
):
    content = await file.read()
    df, detected_format = parse_uploaded_file(file.filename, content)

    matched_column = find_matching_column(df.columns, missing_column)

    if matched_column is None:
        return {
            "error": "Column not found",
            "requested_column": missing_column,
            "available_columns": list(df.columns)
        }

    missing_df = df[
        df[matched_column].isna()
        | (df[matched_column].astype(str).str.strip() == "")
    ]

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        "missing_column": matched_column,
        "missing_count": int(len(missing_df)),
        "missing_rows_preview": (
            missing_df
            .head(50)
            .fillna("")
            .to_dict(orient="records")
        )
    }