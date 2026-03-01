"""CLI for TEVEL Agents: tevel ingest / ask / status / reindex"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import click


def _base_url():
    from tevel_core.config import settings
    return f"http://{settings.api_host}:{settings.api_port}"


@click.group()
def cli():
    """TEVEL Agents — offline-first multi-agent knowledge system."""


@cli.command()
@click.argument("path")
@click.option("--text", is_flag=True, help="Treat PATH as raw text string rather than a file path")
def ingest(path: str, text: bool):
    """Ingest a file or raw text into the knowledge base."""
    import urllib.request, urllib.error
    if text:
        payload = json.dumps({"text": path}).encode()
        url = f"{_base_url()}/api/ingest/text"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.loads(r.read())
            click.secho(f"✅ Ingested doc_id={resp.get('doc_id')} status={resp.get('status')}", fg="green")
        except Exception as e:
            click.secho(f"❌ Error: {e}", fg="red")
            sys.exit(1)
    else:
        # Use multipart form upload
        import urllib.parse
        file_path = Path(path)
        if not file_path.exists():
            click.secho(f"❌ File not found: {path}", fg="red")
            sys.exit(1)
        # Fall back to direct pipeline call for simplicity
        try:
            from tevel_core.orchestration.pipelines import ingest_and_index
            result = ingest_and_index(source=path, source_type="file")
            click.secho(
                f"✅ run_id={result['run_id']} status={result['status']}",
                fg="green",
            )
            for step, info in result.get("trace", {}).items():
                icon = "✓" if info.get("status") == "ok" else "✗"
                click.echo(f"  {icon} {step}")
        except RuntimeError as e:
            click.secho(f"ℹ️  {e}", fg="yellow")
        except Exception as e:
            click.secho(f"❌ {e}", fg="red")
            sys.exit(1)


@cli.command()
@click.argument("question")
@click.option("--doc-id", multiple=True, help="Restrict search to specific doc_ids")
def ask(question: str, doc_id: tuple[str, ...]):
    """Ask a question and get a grounded answer."""
    try:
        from tevel_core.orchestration.pipelines import answer_query
        resp = answer_query(query=question, doc_ids=list(doc_id) or None)
    except Exception as e:
        click.secho(f"❌ {e}", fg="red")
        sys.exit(1)

    if resp.insufficient_data:
        click.secho("🛑 INSUFFICIENT DATA", fg="yellow", bold=True)
        click.echo(f"   Reason: {resp.insufficient_reason}")
    else:
        click.secho("📝 Answer:", fg="cyan", bold=True)
        click.echo(resp.answer)
        if resp.uncertainty:
            click.secho(f"\n⚠️  Uncertainty: {resp.uncertainty}", fg="yellow")
        if resp.citations:
            click.secho("\n📎 Citations:", fg="cyan")
            for cit in resp.citations:
                click.echo(f"  [{cit.doc_id[:8]}…] chunk={cit.chunk_id[:8]}… "{cit.snippet[:80]}…"")

    qa_icon = "✅" if resp.verifier_passed else "❌"
    click.secho(f"\n{qa_icon} QA Verifier: {'passed' if resp.verifier_passed else 'FAILED'}", bold=True)
    for note in resp.verifier_notes:
        click.echo(f"   • {note}")


@cli.command()
def status():
    """Show corpus and system status."""
    try:
        from tevel_core.storage.database import get_db
        from tevel_core.storage.vector_store import get_vector_store
        from tevel_core.config import settings
        db = get_db()
        docs = db.list_documents()
        vs = get_vector_store()
        click.secho("📊 TEVEL Status", fg="cyan", bold=True)
        click.echo(f"  Documents  : {len(docs)}")
        click.echo(f"  Entities   : {len(db.list_entities())}")
        click.echo(f"  Claims     : {len(db.list_claims())}")
        click.echo(f"  Vector store: {vs.count()} chunks")
        click.echo(f"  LLM        : {settings.llm_provider}/{settings.llm_model}")
        if docs:
            click.secho("\n📄 Documents:", fg="cyan")
            for d in docs[:10]:
                click.echo(f"  {d.doc_id[:8]}… {d.source_ref} [{d.source_type}]")
    except Exception as e:
        click.secho(f"❌ {e}", fg="red")
        sys.exit(1)


@cli.command()
@click.argument("doc_id")
def reindex(doc_id: str):
    """Re-extract entities and claims for a document."""
    try:
        from tevel_core.orchestration.pipelines import reindex as _reindex
        result = _reindex(doc_id=doc_id)
        click.secho(f"✅ Reindex done: run_id={result['run_id']}", fg="green")
    except Exception as e:
        click.secho(f"❌ {e}", fg="red")
        sys.exit(1)


if __name__ == "__main__":
    cli()
