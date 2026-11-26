"""Command-line interface: ``groundediq <command>``.

Commands:
  migrate                    Apply database migrations (alembic upgrade head)
  sync-sources               Load sources.toml and upsert sources into the database
  index [--source NAME]      Sync sources, then incrementally index them
  status                     Show index statistics and embedding-model consistency
  search QUERY               Retrieve chunks (no LLM)
  ask QUESTION               Retrieve + grounded answer with the configured LLM
  purge-source NAME --yes    Delete a source and all of its indexed data
  eval                       Run the retrieval/answer evaluation (see docs/evaluation.md)
  worker [--once]            Run the background indexing worker (GitHub jobs)
  jobs [--source NAME]       List recent indexing jobs
  gc [--apply]               Storage sweep: retention, orphan cleanup, Git cache limits
                             (dry run unless --apply)
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from groundediq.config import get_settings
from groundediq.db.models import Source
from groundediq.db.session import session_scope
from groundediq.errors import ConfigurationError, GroundedIQError
from groundediq.logging_setup import configure_logging


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def cmd_migrate(_: argparse.Namespace) -> int:
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(Path("alembic.ini").resolve()))
    command.upgrade(cfg, "head")
    print("migrations applied", file=sys.stderr)
    return 0


def _services(with_llm: bool = False) -> Any:
    from groundediq.services import build_services

    return build_services(get_settings(), with_llm=with_llm)


def cmd_sync_sources(_: argparse.Namespace) -> int:
    from groundediq.ingestion.sources import load_source_configs, sync_sources

    settings = get_settings()
    services = _services()
    try:
        configs = load_source_configs(settings)
        with session_scope(services.session_factory) as session:
            rows = sync_sources(session, configs)
            _print(
                [
                    {"id": str(r.id), "name": r.name, "type": r.source_type, "enabled": r.enabled}
                    for r in rows
                ]
            )
    finally:
        services.close()
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from groundediq.ingestion.sources import load_source_configs, sync_sources

    settings = get_settings()
    services = _services()
    exit_code = 0
    try:
        configs = load_source_configs(settings)
        with session_scope(services.session_factory) as session:
            rows = sync_sources(session, configs)
            targets = [(r.id, r.name) for r in rows if r.enabled]
        if args.source:
            targets = [t for t in targets if t[1] == args.source]
            if not targets:
                print(f"no enabled source named {args.source!r}", file=sys.stderr)
                return 2
        reports = []
        for source_id, _name in targets:
            report = services.indexer.index_source(source_id)
            reports.append(report.as_dict())
            if report.status in ("failed", "partial"):
                exit_code = 1
        _print(reports)
    finally:
        services.close()
    return exit_code


def cmd_status(_: argparse.Namespace) -> int:
    services = _services()
    try:
        status = services.catalog.index_status()
        _print(
            {
                "configured_embedding_model": services.embedder.model_id,
                "vector_dimensions_db": status.vector_dimensions,
                "vector_dimensions_configured": services.embedder.dimensions,
                "chunks_by_model": status.chunks_by_model,
                "documents": status.documents,
                "sources": [s.__dict__ for s in services.catalog.list_sources()],
            }
        )
    finally:
        services.close()
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    services = _services()
    try:
        result = services.retrieval.search(args.query, top_k=args.top_k, mode=args.mode)
        _print(
            {
                "query": result.query,
                "mode": result.mode,
                "embedding_model": result.embedding_model,
                "results": [
                    {k: v for k, v in r.as_dict().items() if args.full or k != "text"}
                    | ({} if args.full else {"preview": r.text[:160]})
                    for r in result.results
                ],
            }
        )
    finally:
        services.close()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    services = _services(with_llm=True)
    try:
        result = services.answers.answer(args.question, top_k=args.top_k, mode=args.mode)
        out = result.as_dict()
        out.pop("evidence", None)
        _print(out)
    finally:
        services.close()
    return 0


def cmd_purge(args: argparse.Namespace) -> int:
    if not args.yes:
        print("refusing to purge without --yes", file=sys.stderr)
        return 2
    from groundediq.ingestion.indexer import source_lock

    services = _services()
    try:
        with session_scope(services.session_factory) as session:
            row = session.execute(
                select(Source.id, Source.origin).where(Source.name == args.name)
            ).first()
        if row is None:
            print(f"no source named {args.name!r}", file=sys.stderr)
            return 2
        source_id, origin = row
        if origin == "api":
            if services.maintenance is None:
                raise ConfigurationError("maintenance service not configured")
            _print(services.maintenance.purge_source(source_id))
            return 0
        # Config source: hold its lock so a concurrent index run cannot interleave.
        with (
            source_lock(services.session_factory, source_id, purpose="purge"),
            session_scope(services.session_factory) as session,
        ):
            session.execute(delete(Source).where(Source.id == source_id))
        print(f"purged source {args.name} and its revisions/documents/chunks", file=sys.stderr)
    finally:
        services.close()
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    import signal

    services = _services()
    worker = services.new_worker()
    try:
        if args.once:
            processed = worker.run_once()
            print(json.dumps({"processed_job": processed}))
            return 0
        signal.signal(signal.SIGTERM, lambda *_: worker.request_stop())
        print(f"worker {worker.worker_id} running; Ctrl-C to stop", file=sys.stderr)
        try:
            worker.run_forever()
        except KeyboardInterrupt:
            worker.request_stop()
    finally:
        services.close()
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    services = _services()
    try:
        sources = services.catalog.list_sources()
        if args.source:
            sources = [s for s in sources if s.name == args.source]
        out = []
        for src in sources:
            for job in services.catalog.list_jobs(uuid.UUID(src.id), limit=args.limit):
                out.append({"source": src.name, **job.__dict__})
        _print(out)
    finally:
        services.close()
    return 0


def cmd_gc(args: argparse.Namespace) -> int:
    services = _services()
    try:
        if services.maintenance is None:
            raise ConfigurationError("maintenance service not configured")
        _print(services.maintenance.sweep(apply=args.apply).as_dict())
    finally:
        services.close()
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from groundediq.evaluation.runner import run_cli

    return run_cli(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="groundediq", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate").set_defaults(func=cmd_migrate)
    sub.add_parser("sync-sources").set_defaults(func=cmd_sync_sources)
    s = sub.add_parser("index")
    s.add_argument("--source", help="Index only this source name")
    s.set_defaults(func=cmd_index)
    sub.add_parser("status").set_defaults(func=cmd_status)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--top-k", type=int, default=None)
    s.add_argument("--mode", choices=["semantic", "hybrid"], default=None)
    s.add_argument("--full", action="store_true", help="Print full chunk text")
    s.set_defaults(func=cmd_search)
    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--top-k", type=int, default=None)
    s.add_argument("--mode", choices=["semantic", "hybrid"], default=None)
    s.set_defaults(func=cmd_ask)
    s = sub.add_parser("purge-source")
    s.add_argument("name")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_purge)
    s = sub.add_parser("worker")
    s.add_argument("--once", action="store_true", help="Process at most one job, then exit")
    s.set_defaults(func=cmd_worker)
    s = sub.add_parser("jobs")
    s.add_argument("--source", help="Only this source name")
    s.add_argument("--limit", type=int, default=10)
    s.set_defaults(func=cmd_jobs)
    s = sub.add_parser("gc")
    s.add_argument("--apply", action="store_true", help="Actually delete (default: dry run)")
    s.set_defaults(func=cmd_gc)
    s = sub.add_parser("eval")
    s.add_argument("--dataset", default="evals/questions.jsonl")
    s.add_argument("--modes", default="semantic", help="Comma list: semantic,hybrid")
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--with-answers", action="store_true", help="Also run the LLM answer pipeline")
    s.add_argument("--output-dir", default="evals/results")
    s.set_defaults(func=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        return int(args.func(args))
    except GroundedIQError as exc:
        print(f"error [{exc.code}]: {exc.public_message} ({exc})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
