from fastapi import APIRouter, UploadFile, File

from app.services.file_parser import parse_uploaded_file
from app.services.column_role_analyser import analyse_dataset_roles

router = APIRouter()


@router.post("/column-roles")
async def column_roles(
    file: UploadFile = File(...)
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    roles = analyse_dataset_roles(df)

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        "columns": roles
    }