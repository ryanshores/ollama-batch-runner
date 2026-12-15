"""Single-process durable batch API. Run one ASGI worker per volume."""

import asyncio
import json
import logging
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel

from .engine import AsyncBatchClient, prepare, records

terminal = {"completed", "expired", "cancelled", "failed"}
completed = Counter("batch_requests", "Finished requests", ["status"])
tokens = Counter("batch_tokens", "Reported total tokens")
latency = Histogram("batch_inference_seconds", "Upstream call time")


def now():
    return int(time.time())


def uid(prefix):
    return prefix + uuid.uuid4().hex


def env(name, default):
    return int(os.getenv("BATCH_" + name, default))


def root():
    return Path(os.getenv("BATCH_DATA_DIR", "data"))


def path(id):
    return root() / id


def connection():
    db = sqlite3.connect(path("batch.db"), isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    return db


def save(obj):
    with closing(connection()) as db:
        db.execute(
            "INSERT INTO objects VALUES(?, ?, ?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
            (obj["id"], obj["object"], json.dumps(obj)),
        )
    return obj


def get(id, kind="batch"):
    with closing(connection()) as db:
        row = db.execute(
            "SELECT data FROM objects WHERE id=? AND kind=?", (id, kind)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Unknown " + kind)
    return json.loads(row[0])


def objects(kind="batch"):
    with closing(connection()) as db:
        return [
            json.loads(r[0])
            for r in db.execute(
                "SELECT data FROM objects WHERE kind=? ORDER BY rowid", (kind,)
            )
        ]


def remove(id):
    with closing(connection()) as db:
        db.execute("DELETE FROM objects WHERE id=?", (id,))
    for suffix in ("", "-wal", "-shm"):
        path(id + suffix).unlink(missing_ok=True)


def filemeta(id, name, purpose="batch"):
    return save(
        dict(
            id=id,
            object="file",
            bytes=path(id).stat().st_size,
            created_at=now(),
            filename=name,
            purpose=purpose,
            status="processed",
        )
    )


class Create(BaseModel):
    input_file_id: str
    endpoint: Literal["/v1/chat/completions", "/v1/embeddings"]
    completion_window: Literal["24h"]
    metadata: dict[str, str] | None = None
    auto_start: bool = True


def enqueue(req):
    if get(req.input_file_id, "file")["purpose"] != "batch":
        raise HTTPException(400, "Expected batch input")
    return save(
        dict(
            **req.model_dump(),
            object="batch",
            id=uid("batch_"),
            status="validating",
            created_at=now(),
            expires_at=now() + 86400,
            request_counts=dict(total=0, completed=0, failed=0),
            output_file_id=None,
            error_file_id=None,
            errors=None,
            held=not req.auto_start,
        )
    )


def validate(job, config):
    def checked():
        for r, simple in records(
            file=path(job["input_file_id"]),
            endpoint=job["endpoint"],
            limit=env("MAX_REQUESTS", 50000),
        ):
            if config[0] == "litellm":
                allowed = {
                    "model",
                    "input",
                    "messages",
                    "temperature",
                    "max_tokens",
                    "top_p",
                    "seed",
                    "stop",
                    "response_format",
                    "encoding_format",
                    "dimensions",
                    "stream",
                }
                if set(r.body) - allowed or not r.body["model"].startswith(
                    ("ollama/", "ollama_chat/")
                ):
                    raise ValueError("Unsupported direct Ollama request")
            yield r, simple

    with closing(sqlite3.connect(path(job["id"]))) as db:
        prepare(db, checked(), config)
        return db.execute("SELECT count(*) FROM items").fetchone()[0]


def export(id):
    files = []
    with closing(sqlite3.connect(path(id))) as db:
        for failed in (False, True):
            fid = uid("file-")
            with path(fid).open("w") as f:
                for (raw,) in db.execute(
                    "SELECT result FROM items WHERE result IS NOT NULL AND (json_extract(result,'$.error') IS NOT NULL)=? ORDER BY seq",
                    (failed,),
                ):
                    print(raw, file=f)
            if not path(fid).stat().st_size:
                path(fid).unlink()
                fid = None
            files.append(fid)
    return files


async def work(id, client):
    try:
        j = get(id)
        total = await asyncio.to_thread(
            validate,
            j,
            [
                client.transport,
                client.base,
                client.retries,
                client.timeout,
                client.concurrency,
            ],
        )
        j = get(id)
        j["request_counts"]["total"] = total
        if j["held"] and j["status"] != "cancelling" and now() < j["expires_at"]:
            save({**j, "validated": True})
            return
        if j["status"] != "cancelling" and now() < j["expires_at"]:
            save(
                {
                    **j,
                    "status": "in_progress",
                    "in_progress_at": j.get("in_progress_at", now()),
                }
            )
            with closing(sqlite3.connect(path(id))) as db:
                async for result in client.execute(db):
                    j = get(id)
                    if j["status"] == "cancelling" or now() >= j["expires_at"]:
                        break
                    field = "failed" if result.error else "completed"
                    completed.labels(field).inc()
                    tokens.inc((result.usage or {}).get("total_tokens") or 0)
                    j["request_counts"][field] += 1
                    save(j)
        j = get(id)
        status = (
            "cancelled"
            if j["status"] == "cancelling"
            else "expired"
            if now() >= j["expires_at"]
            else "completed"
        )
        if status == "completed":
            save({**j, "status": "finalizing", "finalizing_at": now()})
        out, err = await asyncio.to_thread(export, id)
        for fid in (out, err):
            if fid:
                filemeta(fid, fid + ".jsonl", "batch_output")
        with closing(sqlite3.connect(path(id))) as db:
            for flag, count in db.execute(
                "SELECT json_extract(result,'$.error') IS NOT NULL,count(*) FROM items WHERE result IS NOT NULL GROUP BY 1"
            ):
                j["request_counts"]["failed" if flag else "completed"] = count
        save(
            {
                **j,
                "status": status,
                status + "_at": now(),
                "output_file_id": out,
                "error_file_id": err,
            }
        )
    except Exception as exc:
        msg = (
            str(exc).splitlines()[0]
            if isinstance(exc, ValueError)
            else "Batch processing failed"
        )
        logging.error("Batch %s failed (%s)", id, type(exc).__name__)
        save(
            {
                **get(id),
                "status": "failed",
                "failed_at": now(),
                "errors": {
                    "object": "list",
                    "data": [{"code": "batch_error", "message": msg}],
                },
            }
        )


async def scheduler(client):
    active = {}
    cleanup = 0
    try:
        while True:
            for id, task in list(active.items()):
                if task.done():
                    if not task.cancelled():
                        task.result()
                    del active[id]
            jobs = objects()
            for j in jobs:
                id = j["id"]
                if j["status"] in terminal:
                    continue
                stop = j["status"] == "cancelling" or now() >= j["expires_at"]
                if id in active:
                    if (
                        stop
                        and j["status"] in ("in_progress", "cancelling")
                        and not getattr(active[id], "stopping", False)
                    ):
                        active[id].cancel()
                        active[id].stopping = True
                    continue
                if j["held"] and j.get("validated") and not stop:
                    continue
                if len(active) < env("MAX_ACTIVE_JOBS", 2):
                    active[id] = asyncio.create_task(work(id, client))
                    active[id].stopping = stop
            if now() >= cleanup:
                cutoff = now() - 86400 * env("RETENTION_DAYS", 30)
                for j in jobs:
                    if (
                        j["status"] in terminal
                        and j.get(j["status"] + "_at", now()) < cutoff
                    ):
                        remove(j["id"])
                used = {
                    j.get(k)
                    for j in objects()
                    for k in ("input_file_id", "output_file_id", "error_file_id")
                }
                for f in objects("file"):
                    if f["created_at"] < cutoff and f["id"] not in used:
                        remove(f["id"])
                cleanup = now() + 3600
            await asyncio.sleep(0.25)
    finally:
        for task in active.values():
            task.cancel()
        await asyncio.gather(*active.values(), return_exceptions=True)


@asynccontextmanager
async def lifespan(app):
    if not os.getenv("BATCH_API_KEY"):
        raise RuntimeError("Set BATCH_API_KEY")
    root().mkdir(parents=True, exist_ok=True)
    with closing(connection()) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS objects(id TEXT PRIMARY KEY,kind TEXT,data TEXT)"
        )
    concurrency = env("CONCURRENCY", 4)
    for setting in ["MAX_ACTIVE_JOBS", "RETENTION_DAYS", "MAX_REQUESTS", "MAX_BYTES"]:
        if env(setting, 1) < 1:
            raise ValueError(f"BATCH_{setting} must be positive")
    gate = asyncio.Semaphore(concurrency)
    limits = {
        k: asyncio.Semaphore(int(v))
        for k, v in json.loads(os.getenv("BATCH_MODEL_LIMITS", "{}")).items()
    }

    if any(v.locked() for v in limits.values()):
        raise ValueError("Model limits must be positive")

    @asynccontextmanager
    async def acquire(model):
        async with limits.get(model, asyncio.Semaphore(concurrency)), gate:
            with latency.time():
                yield

    client = AsyncBatchClient(
        transport=os.getenv("BATCH_TRANSPORT", "proxy"),
        base_url=os.getenv("LITELLM_BASE_URL"),
        concurrency=concurrency,
        gate=acquire,
        timeout=env("TIMEOUT", 300),
        retries=env("RETRIES", 3),
    )
    app.state.worker = asyncio.create_task(scheduler(client))
    try:
        yield
    finally:
        app.state.worker.cancel()
        await asyncio.gather(app.state.worker, return_exceptions=True)


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def authorize(request: Request, call_next):
    if request.url.path not in ("/ready", "/health") and not secrets.compare_digest(
        request.headers.get("authorization", "").encode(),
        ("Bearer " + os.environ["BATCH_API_KEY"]).encode(),
    ):
        return JSONResponse({"error": {"message": "Unauthorized"}}, 401)
    if request.method == "POST" and request.url.path == "/v1/files":
        size = request.headers.get("content-length")
        if size and int(size) > env("MAX_BYTES", 200_000_000) + 65536:
            return JSONResponse({"error": {"message": "File too large"}}, 413)
    return await call_next(request)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/ready")
def ready():
    if app.state.worker.done():
        raise HTTPException(503, "Worker stopped")
    with closing(connection()) as db:
        db.execute("SELECT count(*) FROM objects")
    return health()


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type="text/plain")


@app.post("/v1/files")
async def upload(file: UploadFile, purpose: str = Form(...)):
    if purpose != "batch":
        raise HTTPException(400, "Expected batch purpose")
    id = uid("file-")
    try:
        with path(id).open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                if f.tell() + len(chunk) > env("MAX_BYTES", 200_000_000):
                    raise HTTPException(413, "File too large")
                f.write(chunk)
        return filemeta(id, file.filename or "input.jsonl")
    except BaseException:
        path(id).unlink(missing_ok=True)
        raise


def page(kind, after, limit, order, purpose=None):
    rows = [x for x in objects(kind) if not purpose or x.get("purpose") == purpose]
    if order == "desc":
        rows.reverse()
    if after:
        ids = [x["id"] for x in rows]
        if after not in ids:
            raise HTTPException(400, "Unknown cursor")
        rows = rows[ids.index(after) + 1 :]
    if not 1 <= limit <= 10000:
        raise HTTPException(400, "Invalid limit")
    data = rows[:limit]
    return dict(
        object="list",
        data=data,
        has_more=len(rows) > limit,
        first_id=data[0]["id"] if data else None,
        last_id=data[-1]["id"] if data else None,
    )


@app.get("/v1/files")
def files(
    after: str | None = None,
    limit: int = 100,
    order: str = "desc",
    purpose: str | None = None,
):
    return page("file", after, limit, order, purpose)


@app.get("/v1/files/{id}")
def info(id: str):
    return get(id, "file")


@app.get("/v1/files/{id}/content")
def content(id: str):
    info(id)
    return FileResponse(path(id), media_type="application/octet-stream")


@app.delete("/v1/files/{id}")
async def delete(id: str):
    info(id)
    if any(j["input_file_id"] == id and j["status"] not in terminal for j in objects()):
        raise HTTPException(409, "File in use")
    remove(id)
    return dict(id=id, object="file", deleted=True)


@app.post("/v1/batches")
async def create(req: Create):
    return enqueue(req)


@app.get("/v1/batches")
def batches(after: str | None = None, limit: int = 20):
    return page("batch", after, limit, "desc")


@app.get("/v1/batches/{id}")
def retrieve(id: str):
    return get(id)


@app.post("/v1/batches/{id}/start")
async def start(id: str):
    j = get(id)
    if not j["held"] or j["status"] != "validating":
        raise HTTPException(409, "Not held")
    return save({**j, "held": False})


@app.post("/v1/batches/{id}/cancel")
async def cancel(id: str):
    j = get(id)
    if j["status"] in terminal | {"finalizing"}:
        raise HTTPException(409, "Already finished")
    return save({**j, "status": "cancelling", "cancelling_at": now()})


@app.post("/v1/batches/{id}/retry")
def retry(id: str):
    j = get(id)
    if not j["error_file_id"]:
        raise HTTPException(409, "No failed requests")
    fid = uid("file-")
    with closing(sqlite3.connect(path(id))) as db, path(fid).open("w") as f:
        for (raw,) in db.execute(
            "SELECT req FROM items WHERE json_extract(result,'$.error') IS NOT NULL"
        ):
            print(raw, file=f)
    filemeta(fid, "retry.jsonl")
    return enqueue(
        Create(input_file_id=fid, endpoint=j["endpoint"], completion_window="24h")
    )


@app.get("/v1/batches/{id}/events")
async def events(id: str, after: int = 0):
    get(id)

    async def feed(seq):
        while True:
            j = get(id)
            if path(id).exists():
                with closing(sqlite3.connect(path(id))) as db:
                    if db.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='items'"
                    ).fetchone():
                        for seq, raw in db.execute(
                            "SELECT seq,result FROM items WHERE seq>? ORDER BY seq",
                            (seq,),
                        ):
                            yield f"id: {seq}\nevent: result\ndata: {raw}\n\n"
            yield f"event: progress\ndata: {json.dumps(j)}\n\n"
            if j["status"] in terminal:
                return
            await asyncio.sleep(1)

    return StreamingResponse(feed(after), media_type="text/event-stream")
