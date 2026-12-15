# Ollama Batch Runner

Run chat and embedding batches through a LiteLLM proxy or directly through LiteLLM's Python library. Use the same engine in a notebook or behind an OpenAI-compatible Files and Batches API.

## Install

Requires Python 3.11 or newer. Install the wheel from [GitHub Releases](https://github.com/ryanshores/ollama-batch-runner/releases) or install from a tag.

```sh
pip install 'ollama-batch-runner[litellm] @ git+https://github.com/ryanshores/ollama-batch-runner.git@v0.7.0'
```

Omit the extra for proxy-only clients. The `server` extra includes FastAPI and Uvicorn. Use `all` for both transports and the server.

## Python

```python
from ollama_batch_runner import BatchClient

client = BatchClient(transport="litellm", base_url="http://localhost:11434", concurrency=2)
for r in client.stream(["Explain RAG", "Explain attention"], model="ollama_chat/llama3.2"):
    print(r.custom_id, r.error or r.text)

vectors = client.run(["first", "second"], model="ollama/nomic-embed-text",
                     endpoint="/v1/embeddings")
print(vectors[0].embedding)
```

Pull models into Ollama before starting. For a LiteLLM proxy use its configured aliases instead.

```python
from ollama_batch_runner import BatchClient

client = BatchClient()  # LITELLM_BASE_URL and LITELLM_API_KEY
results = client.run(
    inputs=[{"messages": [{"role": "user", "content": "Say hi"}], "temperature": 0.2}],
    model="llama3.2",
)
print(results[0].response)
client.run(file="examples/requests.jsonl", output_file="success.jsonl",
           error_file="failed.jsonl", resume=True)
```

Proxy settings also accept LITELLM_PROXY_API_BASE and LITELLM_PROXY_API_KEY. The default URL is http://localhost:4000/v1. Constructor arguments override environment variables.

- Supply one of `inputs` or `file`. Inputs can be a string, dictionary, BatchRequest or iterable of these. Files can be paths or readable file objects. JSONL requires full records as in [the example](examples/requests.jsonl). Use a single model and endpoint, POST and unique custom IDs.
- Input validation spools the complete source to disk before sending requests. Use finite generators. `run` collects results in input order. `stream` bounds memory and yields whole responses in completion order. Each result has a custom ID, response or error, and text, embedding and usage helpers.
- `AsyncBatchClient` has the same parameters. Use `await client.run(...)` or `async for result in client.stream(...)` in notebooks and async applications.
- Local plain embedding strings are grouped in chunks of 32. Set `chunk_size=1` to disable. Usage for each group is attached to the first result. Full records and remote jobs preserve one upstream call per record.
- Pass `checkpoint="job.sqlite"` to retain state. Reuse the same input and settings with `resume=True` or `client.resume(...)`. File paths default to a sibling .sqlite when resuming. Completed records including errors are replayed, output files are rewritten. Use distinct paths for concurrent jobs. A crash can repeat an uncommitted inference.
- Defaults are four concurrent calls, a 300 second timeout per attempt and three retries on transient failures. Individual failures are returned in results. Invalid batches raise before execution.

## Service

Set BATCH_API_KEY to a private random value and keep it separate from provider credentials. With Docker Compose, set LITELLM_BASE_URL to the proxy URL reachable from the container and set LITELLM_API_KEY. Run `docker compose up -d`. For local Ollama without a proxy, set BATCH_TRANSPORT=litellm and LITELLM_BASE_URL=http://host.docker.internal:11434.

To start a development stack with its own Ollama instance from the repo root:

```sh
export BATCH_API_KEY="$(openssl rand -hex 32)"
docker compose -f compose.yaml -f examples/stack.yaml up -d
docker compose -f compose.yaml -f examples/stack.yaml exec ollama ollama pull llama3.2
```

For a local build run `uv build && docker build -t ghcr.io/ryanshores/ollama-batch-runner:latest .` first. Build with `--build-arg EXTRAS=server` for a smaller proxy-only image. Without Docker use `uv run --all-extras uvicorn ollama_batch_runner.server:app`.

### Remote Python client

```python
from ollama_batch_runner import RemoteBatchClient

with RemoteBatchClient() as client:  # BATCH_BASE_URL defaults to http://localhost:8000/v1
    job = client.submit(["Explain RAG", "Explain attention"],
                        model="ollama_chat/llama3.2", auto_start=False)
    print(job.id)
    job.start()
    for r in job.stream():
        print(r.custom_id, r.error or r.text)
    print(job.status, job.progress)
```

Reconnect with `client.retrieve(job_id)`. Jobs support refresh, wait, cancel, retry, results and errors. Retry creates a new job containing failed records. Events use SSE at GET /v1/batches/{id}/events?after=0. Resume after the last received sequence number. POST /start and /retry beneath the batch URL are extensions.

### Official OpenAI client

```python
import os
from openai import OpenAI

api = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["BATCH_API_KEY"])
with open("examples/requests.jsonl", "rb") as source:
    upload = api.files.create(file=source, purpose="batch")
job = api.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions",
                         completion_window="24h")
print(job.id)
# Retrieve again later
job = api.batches.retrieve(job.id)
if job.output_file_id:
    api.files.content(job.output_file_id).write_to_file("results.jsonl")
if job.error_file_id:
    api.files.content(job.error_file_id).write_to_file("errors.jsonl")
```

The sample JSONL uses a proxy alias. Change the model to ollama_chat/llama3.2 for direct mode. Files support create, list, retrieve, content and delete. Batches support create, list, retrieve and cancel. Only chat completions and embeddings are supported. Jobs auto-start by default. The 24-hour deadline includes held time. Held jobs report validating with held=true. Results may be unordered, so join by custom_id. Direct service mode restricts parameters to common Ollama options. There is no token streaming, hosted billing or throughput guarantee.

### CLI

```sh
ollama-batch run examples/requests.jsonl --resume
ollama-batch submit examples/requests.jsonl --hold
ollama-batch job BATCH_ID --action start
ollama-batch job BATCH_ID --action stream
```

Other actions include status, cancel, retry, wait, results and errors.

## Operations

Run one worker and one replica per local data volume. The service is designed for a trusted single tenant. Everyone with the bearer key can read all jobs. Keep the service on a private network, configure TLS and upload limits at the reverse proxy and protect the volume. SQLite stores request bodies, attempts and responses in plaintext. Deleting an uploaded file does not erase the job checkpoint. Back up the entire volume with the service stopped.

| Environment setting | Default |
| --- | --- |
| BATCH_DATA_DIR | /data in Docker, data locally |
| BATCH_CONCURRENCY | 4 global inference calls |
| BATCH_MODEL_LIMITS | {} e.g. {"llama3.2":2} |
| BATCH_MAX_ACTIVE_JOBS | 2 |
| BATCH_TIMEOUT / BATCH_RETRIES | 300 seconds / 3 |
| BATCH_MAX_BYTES / BATCH_MAX_REQUESTS | 200000000 / 50000 |
| BATCH_RETENTION_DAYS | 30 days after termination, hourly cleanup |

GET /health and /ready are public. GET /metrics requires authentication. Readiness checks the scheduler and database. Monitor provider connectivity separately. A restart revalidates unfinished jobs against the saved configuration.

## Development and release

Run `uv sync --all-extras` and `uv run --all-extras pytest`. Run `uv run --all-extras python examples/live.py` with local llama3.2 and nomic-embed-text to exercise 100 chats and 1,000 embeddings.

Set the project version, commit, and push a matching vX.Y.Z tag. GitHub Actions runs checks, builds the wheel and source archive, attaches them to a GitHub release, builds AMD64 and ARM64 images for GHCR, and publishes via PyPI Trusted Publishing. Configure owner ryanshores, repository ollama-batch-runner, workflow release.yml and environment pypi. Set the GHCR package visibility to public for anonymous pulls.
