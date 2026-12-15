FROM python:3.12-slim
ARG EXTRAS=all
COPY dist/*.whl /tmp/
RUN pip install --no-cache-dir "$(echo /tmp/*.whl)[$EXTRAS]" && useradd --create-home runner && mkdir /data && chown runner /data
ENV BATCH_DATA_DIR=/data PYTHONUNBUFFERED=1
USER runner
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready', timeout=3)"
CMD ["uvicorn","ollama_batch_runner.server:app","--host","0.0.0.0","--port","8000","--no-access-log"]
