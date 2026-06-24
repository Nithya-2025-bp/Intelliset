from fastapi import APIRouter, UploadFile, File, Form

from app.services.file_parser import parse_uploaded_file
from app.services.ml_prediction_engine import (
    evaluate_categorical_model,
    predict_missing_with_categorical_model,
)

router = APIRouter()


@router.post("/ml/evaluate")
async def evaluate_ml_model(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    max_train_rows: int = Form(10000),
    max_eval_rows: int = Form(5000),
    random_seed: int = Form(42),
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    result = evaluate_categorical_model(
        df=df,
        target_column=target_column,
        max_train_rows=max_train_rows,
        max_eval_rows=max_eval_rows,
        random_seed=random_seed
    )

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        **result
    }


@router.post("/ml/predict-missing")
async def predict_missing_with_ml_model(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    max_train_rows: int = Form(10000),
    max_rows: int = Form(50),
    sample_rows: bool = Form(False),
    random_seed: int = Form(42),
):
    content = await file.read()

    df, detected_format = parse_uploaded_file(
        file.filename,
        content
    )

    result = predict_missing_with_categorical_model(
        df=df,
        target_column=target_column,
        max_train_rows=max_train_rows,
        max_rows=max_rows,
        sample_rows_for_prediction=sample_rows,
        random_seed=random_seed
    )

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        **result
    }
