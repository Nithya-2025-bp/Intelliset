from fastapi import APIRouter, UploadFile, File, Form

from app.services.code_suggester import suggest_new_values_for_missing_rows
from app.services.file_parser import parse_uploaded_file

router = APIRouter()


@router.post("/codes/suggest-new")
async def suggest_new_codes(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    source_column: str = Form(""),
    max_rows: int = Form(50),
    sample_rows: bool = Form(False),
    random_seed: int = Form(42),
    max_suggestions: int = Form(5),
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    result = suggest_new_values_for_missing_rows(
        df=df,
        target_column=target_column,
        source_column=source_column or None,
        max_rows=max_rows,
        sample_rows=sample_rows,
        random_seed=random_seed,
        max_suggestions=max_suggestions
    )

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        **result
    }
