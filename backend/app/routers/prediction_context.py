from fastapi import APIRouter, UploadFile, File, Form

from app.services.file_parser import parse_uploaded_file
from app.services.prediction_context_builder import build_prediction_context

router = APIRouter()


@router.post("/prediction-context")
async def prediction_context(
    file: UploadFile = File(...),
    target_column: str = Form(...)
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    context = build_prediction_context(
        df=df,
        target_column=target_column
    )

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        "context": context
    }