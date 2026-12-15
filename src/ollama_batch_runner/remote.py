import json
import os
import tempfile
import time

import httpx

from .engine import CHAT, BatchProgress, BatchResult, records


class BatchJob:
    def __init__(self, client, data):
        self.client, self.data = client, data

    @property
    def id(self):
        return self.data["id"]

    @property
    def status(self):
        return self.data["status"]

    @property
    def progress(self):
        return BatchProgress(**self.data["request_counts"])

    def _update(self, action=""):
        self.data = self.client.request(
            "POST" if action else "GET", f"/batches/{self.id}" + action
        )
        return self

    def start(self):
        return self._update("/start")

    def cancel(self):
        return self._update("/cancel")

    def refresh(self):
        return self._update()

    def retry(self):
        return BatchJob(
            self.client, self.client.request("POST", f"/batches/{self.id}/retry")
        )

    def wait(self, interval=1):
        while self.refresh().status not in (
            "completed",
            "failed",
            "expired",
            "cancelled",
        ):
            time.sleep(interval)
        return self

    def stream(self, after=0):
        with self.client.http.stream(
            "GET", f"/batches/{self.id}/events", params={"after": after}, timeout=None
        ) as resp:
            resp.raise_for_status()
            event = ""
            for line in resp.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                if line.startswith("data: "):
                    if event == "result":
                        yield BatchResult.model_validate_json(line[6:])
                    else:
                        self.data = json.loads(line[6:])

    def _read(self, key):
        fid = self.refresh().data[key]
        if fid:
            with self.client.http.stream("GET", f"/files/{fid}/content") as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    yield BatchResult.model_validate_json(line)

    def results(self):
        return self._read("output_file_id")

    def errors(self):
        return self._read("error_file_id")


class RemoteBatchClient:
    def __init__(self, base_url=None, api_key=None):
        self.http = httpx.Client(
            base_url=base_url
            or os.getenv("BATCH_BASE_URL", "http://localhost:8000/v1"),
            headers={
                "Authorization": "Bearer " + (api_key or os.environ["BATCH_API_KEY"])
            },
            timeout=300,
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.http.close()

    def request(self, method, url, **kwargs):
        return self.http.request(method, url, **kwargs).raise_for_status().json()

    def submit(
        self,
        inputs=None,
        *,
        file=None,
        model=None,
        endpoint=None,
        auto_start=True,
        metadata=None,
    ):
        with tempfile.TemporaryFile() as tmp:
            for r, _ in records(inputs, file, model, endpoint):
                endpoint = r.url
                tmp.write(r.model_dump_json().encode() + b"\n")
            tmp.seek(0)
            fid = self.request(
                "POST",
                "/files",
                data={"purpose": "batch"},
                files={"file": ("batch.jsonl", tmp)},
            )["id"]
        return BatchJob(
            self,
            self.request(
                "POST",
                "/batches",
                json=dict(
                    input_file_id=fid,
                    endpoint=endpoint or CHAT,
                    auto_start=auto_start,
                    completion_window="24h",
                    metadata=metadata,
                ),
            ),
        )

    def retrieve(self, id):
        return BatchJob(self, self.request("GET", "/batches/" + id))

    def cancel(self, id):
        return self.retrieve(id).cancel()

    def wait(self, id, interval=1):
        return self.retrieve(id).wait(interval)

    def results(self, id):
        return self.retrieve(id).results()

    def errors(self, id):
        return self.retrieve(id).errors()
