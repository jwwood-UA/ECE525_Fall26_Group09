from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import sys
from pathlib import Path
from threading import Lock
from time import time
folderPath = Path(__file__).resolve().parent
sys.path.append(str(folderPath.parent.parent / "backend"))
from logit_lens import LogitLens
from model import ModelEngine, RequestError
from patching import Patching

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models are loaded lazily on first request (see getModel), then shared
    gpt2_model = None
    qwen3_model = None
    app.state.engines = {"gpt2": gpt2_model,
                         "qwen3": qwen3_model,}
    # One lock per model so loading Qwen doesn't block a GPT-2 load
    app.state.load_locks = {name: Lock() for name in app.state.engines}
    yield

def getModel(model: str):
    if model not in app.state.engines:
        raise RequestError(f"Model not recognized: {model}")
    engine = app.state.engines[model]
    if engine is None:
        # Endpoints run in a thread pool; without the lock, two early requests
        # could each load their own copy of the model
        with app.state.load_locks[model]:
            engine = app.state.engines[model]   # re-check: another thread may have loaded it
            if engine is None:
                engine = ModelEngine(
                    model=model,
                    device="cpu",
                    cache_dir=None,
                    local_files_only=False,
                )
                app.state.engines[model] = engine
    return engine
    

app = FastAPI(lifespan=lifespan)

class LensRequest(BaseModel):
    prompt: str = Field(max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    model: str = Field(max_length=10, default="gpt2")
    max_new_tokens: int = Field(default=1, ge=0, le=1)

class PatchRequest(BaseModel):
    operation: Literal["prepare", "patch", "patch_detail"] = "patch"
    model: str = Field(max_length=10, default="gpt2")
    source_prompt: str = Field(max_length=500)
    target_prompt: str = Field(max_length=500)
    source_position: int | None = Field(default=None, ge=0)
    target_position: int | None = Field(default=None, ge=0)
    layer: int | None = Field(default=None, ge=0)   # required for patch_detail

@app.exception_handler(RequestError)
async def request_error(_req: Request, exc: RequestError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})

@app.post("/api/logit_lens")
def logit_lens(req: LensRequest):
    backendModel = getModel(req.model)
    t_start = time()
    model = LogitLens(backendModel)
    analysis = model.analyze(
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        model=req.model,
        top_k=req.top_k,
    )
    latency = (time()-t_start)*1000 # return in ms
    analysis["latency"] = latency
    return analysis

@app.post("/api/patching")
def patching(req: PatchRequest):
    backendModel = getModel(req.model)
    model = Patching(backendModel)
    if req.operation=="prepare":
        outp = model.prepare(req.source_prompt, req.target_prompt, req.model)
    else:
        if req.source_position is None or req.target_position is None:
            raise RequestError(f"source_position and target_position are required for {req.operation} request")
        if req.operation=="patch":
            outp = model.patch(req.source_prompt, req.target_prompt, req.source_position, req.target_position, req.model)
        else:
            if req.layer is None:
                raise RequestError("layer is required for patch_detail request")
            outp = model.patch_detail(req.source_prompt, req.target_prompt, req.source_position, req.target_position, req.layer, req.model)
    return outp
    

app.mount("/", StaticFiles(directory=str(folderPath / "static"),html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True, reload_dirs=[str(folderPath.parent.parent)])