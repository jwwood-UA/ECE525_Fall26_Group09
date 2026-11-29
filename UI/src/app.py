from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import sys
from pathlib import Path
from time import time
folderPath = Path(__file__).resolve().parent
sys.path.append(str(folderPath.parent.parent / "backend"))
from logit_lens import LogitLens
from model import ModelEngine, RequestError
from patching import Patching

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, never per request
    gpt2_model = None
    qwen3_model = None
    app.state.engines = {"gpt2": gpt2_model,
                         "qwen3": qwen3_model,}
    yield

def getModel(model: str):
    if model not in app.state.engines:
        raise RequestError(f"Model not recognized: {model}")
    if app.state.engines[model] is None:
        app.state.engines[model] = ModelEngine(
            model=model,
            device="cpu",
            cache_dir=None,
            local_files_only=False,
        )
    return app.state.engines[model]
    

app = FastAPI(lifespan=lifespan)

class LensRequest(BaseModel):
    prompt: str = Field(max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    model: str = Field(max_length=10, default="gpt2")
    max_new_tokens: int = Field(default=1, ge=0, le=1)

class PatchRequest(BaseModel):
    operation: Literal["prepare","patch"] = "patch"
    model: str = Field(max_length=10, default="gpt2")
    source_prompt: str = Field(max_length=500)
    target_prompt: str = Field(max_length=500)
    source_position: int | None = Field(default=None, ge=0)
    target_position: int | None = Field(default=None, ge=0)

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
    t_start = time()
    model = Patching(backendModel)
    if req.operation=="prepare":
        outp = model.prepare(req.source_prompt, req.target_prompt, req.model)
    elif req.operation=="patch":
        if req.source_position is None or req.target_position is None:
            raise RequestError("source_position and target_position are required for patch request")
        outp = model.patch(req.source_prompt, req.target_prompt, req.source_position, req.target_position, req.model)
    latency = (time()-t_start)*1000
    outp["latency"] = latency
    return outp
    

app.mount("/", StaticFiles(directory=str(folderPath / "static"),html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True, reload_dirs=[str(folderPath.parent.parent)])