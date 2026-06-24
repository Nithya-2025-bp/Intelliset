from fastapi import APIRouter, UploadFile, File, Form

from app.services.file_parser import parse_uploaded_file
from app.services.candidate_generator import (
    evaluate_candidate_baseline,
    generate_candidates_for_missing_rows,
)

router = APIRouter()


@router.post("/candidates")
async def candidates(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    max_rows: int = Form(50),
    sample_rows: bool = Form(False),
    random_seed: int = Form(42),
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    result = generate_candidates_for_missing_rows(
        df=df,
        target_column=target_column,
        max_rows=max_rows,
        sample_rows=sample_rows,
        random_seed=random_seed
    )

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        **result
    }


@router.post("/candidates/evaluate")
async def evaluate_candidates(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    max_rows: int = Form(200),
    random_seed: int = Form(42),
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    result = evaluate_candidate_baseline(
        df=df,
        target_column=target_column,
        max_rows=max_rows,
        random_seed=random_seed
    )

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        **result
    }
