from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.upload import router as upload_router
from app.routers.missing_fields import router as missing_fields_router
from app.routers.profile import router as profile_router
from app.routers.column_roles import router as column_roles_router
from app.routers.prediction_context import router as prediction_context_router
from app.routers.candidates import router as candidates_router
from app.routers.ml_predictions import router as ml_predictions_router
from app.routers.code_suggestions import router as code_suggestions_router
from app.routers.exports import router as exports_router

app = FastAPI(
    title="IntelliSet API",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router)
app.include_router(missing_fields_router)
app.include_router(profile_router)
app.include_router(column_roles_router)
app.include_router(prediction_context_router)
app.include_router(candidates_router)
app.include_router(ml_predictions_router)
app.include_router(code_suggestions_router)
app.include_router(exports_router)

@app.get("/")
def root():
    return {
        "application": "IntelliSet",
        "status": "running"
    }
