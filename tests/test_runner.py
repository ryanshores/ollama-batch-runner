import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from ollama_batch_runner import AsyncBatchClient, BatchClient, RemoteBatchClient
from ollama_batch_runner.engine import CHAT, EMBED
from ollama_batch_runner.server import app


@pytest.fixture
def backend(monkeypatch, tmp_path):
    monkeypatch.setenv("BATCH_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BATCH_API_KEY", "test")
    monkeypatch.setenv("LITELLM_BASE_URL", "http://mock/v1")
    calls = []

    async def post(self, url, json):
        calls.append(json)
        assert url.startswith("http://mock/v1/")
        if "input" in json:
            items = json["input"]
            if isinstance(items, str):
                items = [items]
            body = {
                "data": [dict(index=i, embedding=[len(x)]) for i, x in enumerate(items)]
            }
        else:
            prompt = json["messages"][0]["content"]
            if prompt == "slow":
                await asyncio.sleep(0.15)
            if prompt == "hang":
                await asyncio.sleep(30)
            if prompt == "bad" or prompt == "retry" and len(calls) == 1:
                return httpx.Response(
                    400 if prompt == "bad" else 429,
                    headers={"retry-after": "0"},
                    request=httpx.Request("POST", url),
                )
            body = {"choices": [{"message": {"content": prompt}}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    return calls


def record(x="ok"):
    return dict(
        method="POST",
        url=CHAT,
        custom_id=x,
        body=dict(model="mock", messages=[dict(role="user", content=x)]),
    )


def test_inputs(backend, tmp_path):
    c = BatchClient()
    assert c.run(["retry"], model="mock")[0].text == "retry"
    assert len(backend) == 2
    assert [x.text for x in c.stream(["slow", "ok"], model="mock")] == ["ok", "slow"]
    assert [x.text for x in c.run(["slow", record()["body"]], model="mock")] == [
        "slow",
        "ok",
    ]
    source = tmp_path / "input.jsonl"
    source.write_text("\n".join(json.dumps(record(x)) for x in ("ok", "bad")))
    out = tmp_path / "output"
    err = tmp_path / "err"
    assert (
        c.run(file=source, resume=True, output_file=out, error_file=err)[1].error.code
        == "400"
    )
    assert json.loads(out.read_text())["custom_id"] == "ok"
    assert json.loads(err.read_text())["custom_id"] == "bad"
    n = len(backend)
    assert len(c.resume(file=source)) == 2 and len(backend) == n
    source.write_text(json.dumps(record("changed")))
    with pytest.raises(ValueError, match="changed"):
        c.resume(file=source)
    with pytest.raises(ValueError, match="duplicate"):
        c.run([record(), record()])
    source.write_text("oops")
    with pytest.raises(ValueError, match="Line 1"):
        c.run(file=source)


@pytest.mark.asyncio
async def test_embeddings(backend):
    c = AsyncBatchClient(chunk_size=2)
    results = await c.run((x for x in ["1", "12", "abc"]), model="m", endpoint=EMBED)
    assert [r.embedding for r in results] == [[1], [2], [3]]
    assert len(backend) == 2
    assert BatchClient().run([record()])[0].text == "ok"


def wait(fn):
    for _ in range(80):
        if fn():
            return
        time.sleep(0.1)
    pytest.fail("Timed out")


def test_service(backend, monkeypatch):
    with TestClient(app) as http:
        assert http.get("/v1/files").status_code == 401
        sdk = OpenAI(
            base_url="http://testserver/v1",
            api_key="test",
            http_client=http,
            max_retries=0,
        )
        f = sdk.files.create(
            file=("test.jsonl", json.dumps(record()).encode()), purpose="batch"
        )
        job = sdk.batches.create(
            input_file_id=f.id, endpoint=CHAT, completion_window="24h"
        )
        wait(lambda: sdk.batches.retrieve(job.id).status == "completed")
        job = sdk.batches.retrieve(job.id)
        assert job.request_counts.completed == 1
        assert (
            json.loads(sdk.files.content(job.output_file_id).read())["custom_id"]
            == "ok"
        )
        assert sdk.files.retrieve(f.id).id == f.id
        assert sdk.batches.list().data[0].id == job.id
        assert sdk.files.delete(f.id).deleted
        monkeypatch.setenv("BATCH_MAX_BYTES", "1")
        assert (
            http.post(
                "/v1/files",
                files={"file": ("foo", b"123")},
                data={"purpose": "batch"},
                headers={"Authorization": "Bearer test"},
            ).status_code
            == 413
        )


def remote(http):
    client = RemoteBatchClient()
    client.http.close()
    http.base_url = "http://testserver/v1/"
    http.headers["Authorization"] = "Bearer test"
    client.http = http
    return client


def test_remote(backend):
    with TestClient(app) as http:
        client = remote(http)
        job = client.submit(["ok", "bad"], model="m", auto_start=False)
        wait(lambda: job.refresh().data.get("validated"))
        assert not backend
        job.start()
        assert len(list(job.stream())) == 2
        assert len(list(job.results())) == len(list(job.errors())) == 1
        assert job.retry().wait(0.1).progress.failed == 1
        stuck = client.submit(["hang"], model="m")
        wait(lambda: stuck.refresh().status == "in_progress")
        stuck.cancel()
        wait(lambda: stuck.refresh().status == "cancelled")


def test_restart(backend):
    with TestClient(app) as http:
        job = remote(http).submit(["ok", "hang"], model="m")
        wait(lambda: job.refresh().progress.completed == 1)
    with TestClient(app) as http:
        j = remote(http).retrieve(job.id)
        wait(lambda: len(backend) >= 3)
        j.cancel()
        wait(lambda: j.refresh().status == "cancelled")
        assert [r.text for r in j.results()] == ["ok"]
        assert sum(b["messages"][0]["content"] == "ok" for b in backend) == 1


def test_mixed_embeddings(backend):
    results = BatchClient().run(
        ["a", {"input": "abc"}, "hi"], model="m", endpoint=EMBED
    )
    assert [r.embedding for r in results] == [[1], [3], [2]]
    assert len(backend) == 3


def test_bounded_dispatch(backend):
    client = BatchClient(concurrency=2)
    results = client.stream(("slow" for _ in range(20)), model="m")
    assert next(results).text == "slow"
    assert len(backend) == 2
    results.close()
