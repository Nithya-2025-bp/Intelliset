from fastapi import APIRouter, UploadFile, File, Form

from app.services.file_parser import parse_uploaded_file
from app.services.field_profiler import profile_column

router = APIRouter()


@router.post("/profile-column")
async def profile_field(
    file: UploadFile = File(...),
    column_name: str = Form(...)
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    if column_name not in df.columns:
        return {
            "error": "Column not found",
            "available_columns": list(df.columns)
        }

    profile = profile_column(
        df,
        column_name
    )

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        "profile": profile
    }