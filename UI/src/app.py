import sys
from contextlib import contextmanager
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

folderPath = Path(__file__).resolve().parent
sys.path.append(str(folderPath.parent.parent))   # project root, so `backend` is importable
from backend import main as backend   # noqa: E402

# Models are loaded lazily by the backend on their first request, then shared.
# No interactive API docs on the public site: the UI is the only intended client.
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class LensRequest(BaseModel):
    prompt: str = Field(max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    model: str = Field(max_length=10, default="gpt2")
    max_new_tokens: int = Field(default=1, ge=0, le=1)


class AttentionRequest(BaseModel):
    prompt: str = Field(max_length=500)
    model: str = Field(max_length=10, default="gpt2")


class PatchRequest(BaseModel):
    operation: Literal["prepare", "patch", "patch_detail"] = "patch"
    model: str = Field(max_length=10, default="gpt2")
    source_prompt: str = Field(max_length=500)
    target_prompt: str = Field(max_length=500)
    source_position: int | None = Field(default=None, ge=0)   # required for patch and patch_detail
    target_position: int | None = Field(default=None, ge=0)
    layer: int | None = Field(default=None, ge=0)             # required for patch_detail


# The model runs one request at a time (ModelEngine's lock), so requests queue. Allow
# at most this many model requests at once (running + waiting) and turn the rest
# away at once, so one visitor sending heavy requests cannot hold up everyone else.
# Static files are not limited: the page itself always loads.
MAX_MODEL_REQUESTS = 8
_model_slots = BoundedSemaphore(MAX_MODEL_REQUESTS)


@contextmanager
def model_slot():
    if not _model_slots.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="The server is busy with other requests. Try again in a few seconds.")
    try:
        yield
    finally:
        _model_slots.release()


@app.exception_handler(ValueError)
async def request_error(_req: Request, exc: ValueError):
    # The backend raises ValueError for invalid requests (bad positions, too many tokens, ...)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.post("/api/logit_lens")
def logit_lens(req: LensRequest):
    with model_slot():
        return backend.run({"operation": "logit_lens", **req.model_dump()})


@app.post("/api/attention")
def attention(req: AttentionRequest):
    with model_slot():
        return backend.run({"operation": "attention_flow", **req.model_dump()})


@app.post("/api/patching")
def patching(req: PatchRequest):
    with model_slot():
        return _patching(req)


def _patching(req: PatchRequest):
    if req.operation == "prepare":
        # Tokens and unpatched prediction of each prompt, for the token pickers
        sides = [backend.run({"operation": "predict", "model": req.model, "prompt": prompt})
                 for prompt in (req.source_prompt, req.target_prompt)]
        return {"source": sides[0], "target": sides[1],
                "compute_seconds": sum(side["compute_seconds"] for side in sides)}
    return backend.run(req.model_dump(exclude_none=True))


app.mount("/", StaticFiles(directory=str(folderPath / "static"), html=True), name="static")

if __name__ == "__main__":
    import os
    import uvicorn
    if os.environ.get("SPACE_ID"):
        # Hugging Face Space (Gradio SDK, which runs this file): serve the FastAPI app itself
        # on the port the Space expects, on all interfaces, without auto-reload.
        uvicorn.run(app, host="0.0.0.0", port=7860)
    else:
        # Local development server (auto-reload). For a public deployment see the README.
        uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True, reload_dirs=[str(folderPath.parent.parent)])
