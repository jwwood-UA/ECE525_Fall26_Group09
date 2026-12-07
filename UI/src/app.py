import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

folderPath = Path(__file__).resolve().parent
sys.path.append(str(folderPath.parent.parent))   # project root, so `backend` is importable
from backend import main as backend   # noqa: E402

# Models are loaded lazily by the backend on their first request, then shared
app = FastAPI()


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


@app.exception_handler(ValueError)
async def request_error(_req: Request, exc: ValueError):
    # The backend raises ValueError for invalid requests (bad positions, too many tokens, ...)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.post("/api/logit_lens")
def logit_lens(req: LensRequest):
    return backend.run({"operation": "logit_lens", **req.model_dump()})


@app.post("/api/attention")
def attention(req: AttentionRequest):
    return backend.run({"operation": "attention_flow", **req.model_dump()})


@app.post("/api/patching")
def patching(req: PatchRequest):
    if req.operation == "prepare":
        # Tokens and unpatched prediction of each prompt, for the token pickers
        sides = [backend.run({"operation": "predict", "model": req.model, "prompt": prompt})
                 for prompt in (req.source_prompt, req.target_prompt)]
        return {"source": sides[0], "target": sides[1],
                "compute_seconds": sum(side["compute_seconds"] for side in sides)}
    return backend.run(req.model_dump(exclude_none=True))


app.mount("/", StaticFiles(directory=str(folderPath / "static"), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True, reload_dirs=[str(folderPath.parent.parent)])
