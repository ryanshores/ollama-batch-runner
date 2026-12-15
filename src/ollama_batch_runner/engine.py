import asyncio
import hashlib
import json
import os
import random
import sqlite3
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

CHAT = "/v1/chat/completions"
EMBED = "/v1/embeddings"


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    custom_id: str
    method: str
    url: str
    body: dict[str, Any]


class BatchError(BaseModel):
    code: str
    message: str


class BatchResult(BaseModel):
    id: str
    custom_id: str
    response: dict[str, Any] | None = None
    error: BatchError | None = None

    @property
    def body(self):
        return (self.response or {}).get("body", {})

    @property
    def text(self):
        return self.body.get("choices", [{}])[0].get("message", {}).get("content")

    @property
    def embedding(self):
        return self.body.get("data", [{}])[0].get("embedding")

    @property
    def usage(self):
        return self.body.get("usage")


class BatchProgress(BaseModel):
    total: int
    completed: int
    failed: int


def records(inputs=None, file=None, model=None, endpoint=None, limit=None):
    if (inputs is None) == (file is None):
        raise ValueError("Supply inputs or file")
    with ExitStack() as stack:
        if file is not None:
            inputs = (
                file if hasattr(file, "read") else stack.enter_context(open(file, "rb"))
            )
        if isinstance(inputs, (str, dict, BatchRequest)):
            inputs = [inputs]
        n = 0
        for n, x in enumerate(inputs, 1):
            try:
                if limit and n > limit:
                    raise ValueError("Request limit exceeded")
                if file is not None:
                    x = json.loads(x)
                simple = isinstance(x, str) and file is None
                if isinstance(x, BatchRequest):
                    x = x.model_dump()
                if (
                    file is not None
                    or isinstance(x, dict)
                    and ("custom_id" in x or "body" in x)
                ):
                    r = BatchRequest.model_validate(x)
                else:
                    url = endpoint or CHAT
                    if simple:
                        x = (
                            {"input": x}
                            if url == EMBED
                            else {"messages": [{"role": "user", "content": x}]}
                        )
                    if not isinstance(x, dict):
                        raise ValueError("Expected request body")
                    r = BatchRequest(
                        custom_id=f"request-{n:06}",
                        method="POST",
                        url=url,
                        body={"model": model, **x},
                    )
                b = r.body
                endpoint = endpoint or r.url
                model = model or b.get("model")
                if (
                    not r.custom_id.strip()
                    or r.method != "POST"
                    or r.url != endpoint
                    or endpoint not in (CHAT, EMBED)
                ):
                    raise ValueError("Invalid id, method or endpoint")
                if not isinstance(model, str) or not model or model != b.get("model"):
                    raise ValueError("Missing or inconsistent model")
                if b.get("stream") or set(b) & {
                    "api_base",
                    "base_url",
                    "api_key",
                    "api_version",
                    "custom_llm_provider",
                    "extra_headers",
                    "extra_body",
                    "client",
                    "litellm_params",
                }:
                    raise ValueError("Unsupported request option")
                if endpoint == CHAT and not (
                    isinstance(b.get("messages"), list) and b["messages"]
                ):
                    raise ValueError("Expected messages")
                if endpoint == EMBED and not isinstance(b.get("input"), (str, list)):
                    raise ValueError("Expected embedding input")
                yield r, simple
            except (ValueError, TypeError) as e:
                raise ValueError(f"Line {n}: {e}") from e
        if not n:
            raise ValueError("Empty batch")


def prepare_local(checkpoint, source, config):
    with closing(sqlite3.connect(checkpoint)) as db:
        prepare(db, source, config)


def prepare(db, source, config):
    db.executescript("""PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS meta(hash TEXT);
    CREATE TABLE IF NOT EXISTS items(n INTEGER PRIMARY KEY, cid TEXT UNIQUE, req TEXT, simple INTEGER, result TEXT, seq INTEGER UNIQUE, attempts INTEGER DEFAULT 0);""")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    old = db.execute("SELECT hash FROM meta").fetchone()
    with db:
        for n, (r, simple) in enumerate(source, 1):
            raw = r.model_dump_json()
            digest.update((str(simple) + raw + "\n").encode())
            if not old:
                try:
                    db.execute(
                        "INSERT INTO items VALUES(?,?,?,?,NULL,NULL,0)",
                        (n, r.custom_id, raw, simple),
                    )
                except sqlite3.IntegrityError:
                    raise ValueError(f"Line {n}: duplicate custom_id") from None
        if old and old[0] != digest.hexdigest():
            raise ValueError("Checkpoint configuration or inputs changed")
        if not old:
            db.execute("INSERT INTO meta VALUES(?)", (digest.hexdigest(),))


class AsyncBatchClient:
    def __init__(
        self,
        base_url=None,
        api_key=None,
        transport="proxy",
        concurrency=4,
        chunk_size=32,
        timeout=300,
        retries=3,
        gate=None,
    ):
        if (
            transport not in ("proxy", "litellm")
            or min(concurrency, chunk_size, timeout) <= 0
            or retries < 0
        ):
            raise ValueError("Invalid client settings")
        if transport == "litellm":
            from importlib.util import find_spec

            if find_spec("litellm") is None:
                raise ImportError("Install ollama-batch-runner[litellm]")
        self.base = (
            base_url
            or (
                os.getenv("LITELLM_BASE_URL")
                or os.getenv("LITELLM_PROXY_API_BASE")
                or "http://localhost:4000/v1"
                if transport == "proxy"
                else "http://localhost:11434"
            )
        ).rstrip("/")
        self.key = (
            api_key
            or os.getenv("LITELLM_API_KEY")
            or os.getenv("LITELLM_PROXY_API_KEY")
        )
        (
            self.transport,
            self.concurrency,
            self.chunk_size,
            self.timeout,
            self.retries,
            self.gate,
        ) = transport, concurrency, chunk_size, timeout, retries, gate

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def _send(self, http, reqs, db):
        r = reqs[0]
        body = r.body.copy()
        if len(reqs) > 1:
            body["input"] = [q.body["input"] for q in reqs]
        for attempt in range(self.retries + 1):
            delay = 2**attempt + random.random()
            try:
                async with self.gate(body["model"]) if self.gate else nullcontext():
                    with db:
                        db.executemany(
                            "UPDATE items SET attempts=attempts+1 WHERE cid=?",
                            [(q.custom_id,) for q in reqs],
                        )
                    async with asyncio.timeout(self.timeout):
                        if self.transport == "proxy":
                            response = await http.post(
                                self.base.removesuffix("/v1") + r.url, json=body
                            )
                            response.raise_for_status()
                            data = response.json()
                        else:
                            import litellm

                            fn = (
                                litellm.acompletion
                                if r.url == CHAT
                                else litellm.aembedding
                            )
                            data = (
                                await fn(**body, api_base=self.base, num_retries=0)
                            ).model_dump(mode="json")
                if r.url == EMBED:
                    vectors = sorted(data["data"], key=lambda d: d["index"])
                    if len(reqs) > 1 and len(vectors) != len(reqs):
                        raise ValueError("Wrong vector count")
                else:
                    data["choices"][0]["message"]
                results = []
                for i, q in enumerate(reqs):
                    out = data
                    if len(reqs) > 1:
                        out = {**data, "data": [{**vectors[i], "index": 0}]}
                        if i:
                            out.pop("usage", None)
                    rid = "batch_req_" + uuid.uuid4().hex
                    results.append(
                        BatchResult(
                            id=rid,
                            custom_id=q.custom_id,
                            response=dict(status_code=200, request_id=rid, body=out),
                        )
                    )
                return results
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    retry = exc.response.headers.get("retry-after", "")
                    if retry.isdigit():
                        delay = int(retry)
                error = BatchError(
                    code=str(status or type(exc).__name__),
                    message=f"Inference failed ({status or type(exc).__name__})",
                )
                if attempt == self.retries or not (
                    isinstance(exc, (TimeoutError, httpx.TransportError))
                    or status in (408, 429)
                    or isinstance(status, int)
                    and status >= 500
                ):
                    break
                await asyncio.sleep(delay)
        return [
            BatchResult(
                id="batch_req_" + uuid.uuid4().hex, custom_id=q.custom_id, error=error
            )
            for q in reqs
        ]

    async def execute(self, db):
        seq = db.execute("SELECT coalesce(max(seq),0) FROM items").fetchone()[0]
        rows = iter(
            db.execute("SELECT req,simple FROM items WHERE result IS NULL ORDER BY n")
        )

        def groups():
            group = []
            for raw, simple in rows:
                r = BatchRequest.model_validate_json(raw)
                if group and not simple:
                    yield group
                    group = []
                group.append(r)
                if not simple or r.url != EMBED or len(group) >= self.chunk_size:
                    yield group
                    group = []
            if group:
                yield group

        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        pending = set()
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout) as http:
            try:
                queue = iter(groups())
                while True:
                    while len(pending) < self.concurrency and (
                        group := next(queue, None)
                    ):
                        pending.add(asyncio.create_task(self._send(http, group, db)))
                    if not pending:
                        break
                    done, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        for res in task.result():
                            seq += 1
                            with db:
                                db.execute(
                                    "UPDATE items SET result=?,seq=? WHERE cid=?",
                                    (res.model_dump_json(), seq, res.custom_id),
                                )
                            yield res
            finally:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    async def stream(
        self,
        inputs=None,
        *,
        file=None,
        model=None,
        endpoint=None,
        output_file=None,
        error_file=None,
        resume=False,
        checkpoint=None,
    ):
        with ExitStack() as stack:
            if resume and not checkpoint:
                if not isinstance(file, (str, Path)):
                    raise ValueError("Specify checkpoint")
                checkpoint = str(file) + ".sqlite"
            if not checkpoint:
                checkpoint = (
                    Path(stack.enter_context(tempfile.TemporaryDirectory()))
                    / "batch.db"
                )
            paths = [
                Path(p).resolve()
                for p in (checkpoint, file, output_file, error_file)
                if isinstance(p, (str, Path))
            ]
            if len(paths) != len(set(paths)):
                raise ValueError("Paths must be distinct")
            if Path(checkpoint).exists() and not resume:
                raise ValueError("Checkpoint exists, use resume=True")
            await asyncio.to_thread(
                prepare_local,
                checkpoint,
                records(inputs, file, model, endpoint),
                [
                    self.base,
                    self.transport,
                    self.chunk_size,
                    self.timeout,
                    self.retries,
                    self.concurrency,
                ],
            )
            db = stack.enter_context(closing(sqlite3.connect(checkpoint)))
            files = [
                stack.enter_context(open(p, "w")) if p else None
                for p in (output_file, error_file)
            ]

            async def all_results():
                for (raw,) in db.execute(
                    "SELECT result FROM items WHERE result IS NOT NULL ORDER BY seq"
                ):
                    yield BatchResult.model_validate_json(raw)
                async for result in self.execute(db):
                    yield result

            async for result in all_results():
                dest = files[int(bool(result.error))]
                if dest:
                    print(result.model_dump_json(), file=dest, flush=True)
                yield result

    async def run(self, *args, **kwargs):
        # Order collected results using the input index stored in the checkpoint.
        with tempfile.TemporaryDirectory() as tmp:
            if not kwargs.get("checkpoint") and not kwargs.get("resume"):
                kwargs["checkpoint"] = Path(tmp) / "batch.db"
            async for _ in self.stream(*args, **kwargs):
                pass
            with closing(
                sqlite3.connect(
                    kwargs.get("checkpoint") or str(kwargs.get("file")) + ".sqlite"
                )
            ) as db:
                return [
                    BatchResult.model_validate_json(row[0])
                    for row in db.execute("SELECT result FROM items ORDER BY n")
                ]

    def resume(self, *args, **kwargs):
        return self.run(*args, resume=True, **kwargs)


class BatchClient:
    def __init__(self, **kwargs):
        self.client = AsyncBatchClient(**kwargs)

    def run(self, *args, **kwargs):
        with ThreadPoolExecutor(1) as pool:
            return pool.submit(asyncio.run, self.client.run(*args, **kwargs)).result()

    def resume(self, *args, **kwargs):
        return self.run(*args, resume=True, **kwargs)

    def stream(self, *args, **kwargs):
        with ThreadPoolExecutor(1) as pool:
            runner = asyncio.Runner()
            gen = self.client.stream(*args, **kwargs)

            async def advance():
                return await anext(gen, None)

            try:
                while (item := pool.submit(runner.run, advance()).result()) is not None:
                    yield item
            finally:
                pool.submit(runner.close).result()
