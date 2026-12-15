from ollama_batch_runner import BatchClient

client = BatchClient(transport="litellm", concurrency=2)
for model, endpoint, inputs in [
    (
        "ollama/nomic-embed-text",
        "/v1/embeddings",
        [f"Document {i}" for i in range(1000)],
    ),
    (
        "ollama_chat/llama3.2",
        "/v1/chat/completions",
        [
            {"messages": [{"role": "user", "content": f"Say OK {i}"}], "max_tokens": 2}
            for i in range(100)
        ],
    ),
]:
    results = client.run(model=model, endpoint=endpoint, inputs=inputs)
    print(model, len(results), sum(r.error is None for r in results), flush=True)
    assert len(results) == len(inputs) and all(r.response for r in results)
