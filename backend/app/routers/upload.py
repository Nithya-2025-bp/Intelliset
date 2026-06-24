from fastapi import APIRouter, UploadFile, File

from app.services.file_analyser import analyse_dataframe
from app.services.file_parser import parse_uploaded_file

router = APIRouter()


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()

    try:
        df, detected_format = parse_uploaded_file(file.filename, content)

    except Exception as e:
        return {
            "error": "Could not read file",
            "details": str(e)
        }

    analysis = analyse_dataframe(df)

    return {
        "filename": file.filename,
        "detected_format": detected_format,
        "headers": list(df.columns),
        "preview": df.head(20).fillna("").to_dict(orient="records"),
        **analysis
    }