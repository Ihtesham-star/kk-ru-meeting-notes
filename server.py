"""Local web page and API: upload a recording, get the transcript and the minutes.

    python server.py            # then open http://127.0.0.1:8756

Everything stays on this machine: files are kept under data/jobs/<id>/ and the only network call is
to Ollama on localhost. One recording is processed at a time; others wait in the queue.
Requests are accepted only when addressed to localhost and, for changes, sent from this page.

API
  GET    /api/jobs            list of recordings
  POST   /api/jobs            form: file, language (ru|kk), minutes (true|false)  -> {"id": ...}
  GET    /api/jobs/{id}       status and progress; with ?result=1 also the result when done
  GET    /api/jobs/{id}/audio the uploaded recording (for playback)
  GET    /api/jobs/{id}/download/{transcript.txt|transcript.srt|minutes.md|result.json}
  DELETE /api/jobs/{id}       remove the recording and its results
"""
import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse

from notes import minutes as M
from notes import transcribe as T

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "data" / "jobs"
MODEL_DIR = Path(os.environ.get("NOTES_ASR_MODEL", ROOT / "models" / "ai-sage__GigaAM-Multilingual-large"))
LLM = os.environ.get("NOTES_LLM", M.DEFAULT_MODEL)
PORT = int(os.environ.get("NOTES_PORT", "8756"))
MAX_BYTES = 2 * 1024 ** 3
ALLOWED = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma", ".webm", ".mp4", ".mkv", ".mov", ".avi"}
ID_RE = re.compile(r"^[0-9a-f]{32}$")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
BUSY = ("loading the recogniser", "transcribing", "writing minutes")

# No /api/docs page: it would load scripts from a public CDN. The API is described above.
app = FastAPI(title="Kazakh-Russian meeting notes", docs_url=None, redoc_url=None, openapi_url=None)
jobs, lock, todo = {}, threading.Lock(), queue.Queue()
recogniser = None


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Refuse requests not addressed to localhost (DNS rebinding) and changes sent from other sites."""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0] if not (request.headers.get("host") or "").startswith("[") \
        else (request.headers.get("host") or "").rsplit("]", 1)[0] + "]"
    if host not in LOCAL_HOSTS:
        return JSONResponse({"detail": "this server answers only on localhost"}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin is not None:
            m = re.match(r"^https?://(\[[^\]]+\]|[^/:]+)(?::(\d+))?$", origin)
            if not m or m.group(1) not in LOCAL_HOSTS or (m.group(2) or "80") != str(request.url.port or 80):
                return JSONResponse({"detail": "request from another site refused"}, status_code=403)
        size = request.headers.get("content-length")
        if size and size.isdigit() and int(size) > MAX_BYTES + 1024 * 1024:      # before the body is read
            return JSONResponse({"detail": "file is larger than the upload limit"}, status_code=413)
    return await call_next(request)


def job_dir(job_id):
    if not ID_RE.match(job_id):
        raise HTTPException(404, "no such job")
    return JOBS / job_id


def save(job_id):
    """Write the job's state next to its files. Safe to call for a job that was just deleted."""
    with lock:
        state = dict(jobs[job_id]) if job_id in jobs else None
    d = JOBS / job_id
    if state is None or not d.is_dir():
        return
    try:
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, d / "job.json")
    except OSError:
        pass


def update(job_id, **kw):
    with lock:
        if job_id in jobs:
            jobs[job_id].update(kw)


def write_results(d, result):
    (d / "transcript.txt").write_text(T.as_text(result), encoding="utf-8")
    (d / "transcript.srt").write_text(T.as_srt(result), encoding="utf-8")
    tmp = d / "result.json.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, d / "result.json")


def process(job_id, job):
    global recogniser
    d = JOBS / job_id
    if recogniser is None:
        update(job_id, status="loading the recogniser")
        recogniser = T.Recogniser(MODEL_DIR)
    update(job_id, status="transcribing", progress=0.0)
    result = recogniser.transcribe_file(d / job["stored"], lambda p: update(job_id, progress=round(0.7 * p, 3)))
    result["file"] = job["name"]
    write_results(d, result)                                # the transcript is safe before the minutes start
    note = None
    if job["want_minutes"] and result["segments"]:
        update(job_id, status="writing minutes", progress=0.7)
        t0 = time.perf_counter()
        try:
            result["minutes"] = M.make_minutes(result, job["language"], LLM,
                                               lambda p: update(job_id, progress=round(0.7 + 0.3 * p, 3)))
            result["minutes_s"] = round(time.perf_counter() - t0, 2)
            (d / "minutes.md").write_text(M.as_markdown(result["minutes"], T.clock), encoding="utf-8")
            write_results(d, result)
        except Exception as e:                              # the transcript stays; the page shows why there are no minutes
            note = str(e) if isinstance(e, M.ModelError) else f"{type(e).__name__}: {e}"
    update(job_id, status="done", progress=1.0, minutes_error=note)


def worker():
    while True:
        job_id = todo.get()
        try:
            with lock:
                job = dict(jobs[job_id]) if job_id in jobs else None
            if job is None:                                 # deleted while waiting
                continue
            try:
                process(job_id, job)
            except (T.AudioError, M.ModelError) as e:
                update(job_id, status="failed", error=str(e))
            except Exception as e:
                update(job_id, status="failed", error=f"{type(e).__name__}: {e}")
            save(job_id)
        except Exception:                                   # the one worker must survive anything
            pass


@app.on_event("startup")
def startup():
    JOBS.mkdir(parents=True, exist_ok=True)
    waiting = []
    for d in sorted(p for p in JOBS.iterdir() if p.is_dir() and ID_RE.match(p.name)):
        try:
            state = json.loads((d / "job.json").read_text(encoding="utf-8"))
            assert isinstance(state, dict) and (d / str(state.get("stored"))).is_file()
        except (OSError, json.JSONDecodeError, AssertionError):
            # an upload that never finished: show it as failed so it can be deleted from the page
            state = {"name": "(incomplete upload)", "stored": "", "language": "ru", "want_minutes": False,
                     "status": "failed", "progress": 0.0, "created": d.stat().st_mtime, "error": "incomplete upload"}
        if state.get("status") not in ("done", "failed"):
            if (d / "result.json").is_file():               # finished just before the stop
                state.update(status="done", progress=1.0)
            else:                                           # was waiting or in progress: run it again
                state.update(status="waiting", progress=0.0)
                waiting.append((state.get("created") or 0, d.name))
        jobs[d.name] = state
    for _, job_id in sorted(waiting):
        todo.put(job_id)
    threading.Thread(target=worker, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/api/info")
def info():
    return {"recogniser": MODEL_DIR.name, "language_model": LLM, "max_upload_mb": MAX_BYTES // 1024 ** 2}


@app.get("/api/jobs")
def list_jobs():
    with lock:
        rows = [{"id": k, **{f: v.get(f) for f in ("name", "status", "created", "language")}} for k, v in jobs.items()]
    return sorted(rows, key=lambda r: r["created"] or 0, reverse=True)


@app.post("/api/jobs")
async def create(file: UploadFile = File(...), language: str = Form("ru"), minutes: bool = Form(True)):
    if language not in M.LANG:
        raise HTTPException(400, "language must be ru or kk")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, "unsupported file type; allowed: " + " ".join(sorted(ALLOWED)))
    job_id = uuid.uuid4().hex
    d = JOBS / job_id
    d.mkdir(parents=True)
    stored, size, ok = "input" + suffix, 0, False
    try:
        with (d / stored).open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "file is larger than the upload limit")
                out.write(chunk)
        if size == 0:
            raise HTTPException(400, "the file is empty")
        ok = True
    finally:
        if not ok:                                          # whatever went wrong, leave no partial file behind
            shutil.rmtree(d, ignore_errors=True)
    name = re.sub(r"[\x00-\x1f<>:\"/\\|?*]", "_", Path(file.filename).name)[:120]
    with lock:
        jobs[job_id] = {"name": name, "stored": stored, "language": language, "want_minutes": bool(minutes),
                        "status": "waiting", "progress": 0.0, "created": time.time(), "error": None, "minutes_error": None}
    save(job_id)
    todo.put(job_id)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def status(job_id: str, result: int = 0):
    d = job_dir(job_id)
    with lock:
        job = dict(jobs.get(job_id) or {})
    if not job:
        raise HTTPException(404, "no such job")
    out = {"id": job_id, **{k: job.get(k) for k in ("name", "status", "progress", "error", "minutes_error", "language", "created")}}
    if job["status"] == "done" and result:
        try:
            out["result"] = json.loads((d / "result.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out.update(status="failed", error="the result file is missing or damaged")
    return out


@app.get("/api/jobs/{job_id}/audio")
def audio(job_id: str):
    d = job_dir(job_id)
    with lock:
        job = jobs.get(job_id)
    if not job or not job.get("stored") or not (d / job["stored"]).is_file():
        raise HTTPException(404, "no such job")
    return FileResponse(d / job["stored"])


@app.get("/api/jobs/{job_id}/download/{name}")
def download(job_id: str, name: str):
    if name not in ("transcript.txt", "transcript.srt", "minutes.md", "result.json"):
        raise HTTPException(404, "no such file")
    f = job_dir(job_id) / name
    if not f.is_file():
        raise HTTPException(404, "not ready")
    return FileResponse(f, filename=name)


@app.delete("/api/jobs/{job_id}", response_class=PlainTextResponse)
def delete(job_id: str):
    d = job_dir(job_id)
    with lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        if job["status"] in BUSY:
            raise HTTPException(409, "this recording is being processed; delete it when it finishes")
        jobs.pop(job_id)
    shutil.rmtree(d, ignore_errors=True)
    return "deleted"


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
