from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse

from app.services.export_builder import build_completed_dataset_export
from app.services.file_parser import parse_uploaded_file

router = APIRouter()


@router.post("/exports/completed-dataset")
async def export_completed_dataset(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    selections_json: str = Form(...),
):
    content = await file.read()

    try:
        df, _ = parse_uploaded_file(file.filename, content)
        export_bytes = build_completed_dataset_export(
            df=df,
            target_column=target_column,
            selections_json=selections_json
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return StreamingResponse(
        iter([export_bytes]),
        media_type="application/zip",
        headers={
            "Content-Disposition": "attachment; filename=intelliset_export.zip"
        }
    )
