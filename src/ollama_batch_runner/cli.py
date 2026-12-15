import typer

from . import BatchClient, RemoteBatchClient

app = typer.Typer()


@app.command()
def run(file: str, resume: bool = False):
    for result in BatchClient().stream(file=file, resume=resume):
        typer.echo(result.model_dump_json())


@app.command()
def submit(file: str, hold: bool = False):
    with RemoteBatchClient() as client:
        typer.echo(client.submit(file=file, auto_start=not hold).id)


@app.command()
def job(id: str, action: str = "status"):
    with RemoteBatchClient() as client:
        batch = client.retrieve(id)
        if action in ("results", "errors", "stream"):
            for r in getattr(batch, action)():
                typer.echo(r.model_dump_json())
        elif action in ("cancel", "wait", "start", "retry"):
            typer.echo(getattr(batch, action)().data)
        elif action == "status":
            typer.echo(batch.data)
        else:
            raise typer.BadParameter("Unknown action")
