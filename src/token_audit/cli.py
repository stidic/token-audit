"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from token_audit import __version__, analysis, filters, parser, pricing, render_text, report_html
from token_audit.analysis import Analysis
from token_audit.discovery import CONFIG_DIR_ENV, default_roots, resolve_root
from token_audit.findings import Thresholds

DEFAULT_REPORT = "token-audit-report.html"
DEFAULT_PRICING = "pricing.toml"

EXIT_OK = 0
EXIT_ERROR = 1


class CliError(Exception):
    """A problem to report to the user without a traceback."""


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except CliError as error:
        print(f"token-audit: {error}", file=sys.stderr)
        return EXIT_ERROR
    except BrokenPipeError:
        # Output was piped to something like `head` that closed early.
        sys.stderr.close()
        return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    source = common.add_argument_group("input")
    source.add_argument(
        "--path",
        action="append",
        type=Path,
        metavar="DIR",
        help="Claude config directory or its projects directory. Repeatable. "
        f"Default: ${CONFIG_DIR_ENV}, else ~/.config/claude and ~/.claude.",
    )
    selection = common.add_argument_group("filters")
    selection.add_argument("--since", type=_day, metavar="YYYY-MM-DD", help="First day to include.")
    selection.add_argument("--until", type=_day, metavar="YYYY-MM-DD", help="Last day to include.")
    selection.add_argument(
        "--project", metavar="TEXT", help="Only projects whose name or path contains TEXT."
    )
    selection.add_argument("--model", metavar="TEXT", help="Only models whose name contains TEXT.")
    selection.add_argument(
        "--utc", action="store_true", help="Bucket days in UTC instead of local time."
    )
    output = common.add_argument_group("output")
    output.add_argument(
        "--pricing", type=Path, metavar="FILE", help="Pricing file; adds cost estimates."
    )
    output.add_argument("--json", action="store_true", help="Print JSON instead of tables.")

    tuning = argparse.ArgumentParser(add_help=False)
    tuning.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a findings threshold. Repeatable. Names: "
        + ", ".join(Thresholds.__dataclass_fields__),
    )
    ranking = argparse.ArgumentParser(add_help=False)
    ranking.add_argument(
        "--top", type=_count, default=10, metavar="N", help="Sessions to list (default 10)."
    )

    root = argparse.ArgumentParser(
        prog="token-audit",
        description="Audit Claude Code token usage from local session transcript logs. "
        "Reads files only; nothing is sent anywhere.",
    )
    root.add_argument("--version", action="version", version=f"token-audit {__version__}")
    commands = root.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(
        name: str,
        text: str,
        handler: Callable[[argparse.Namespace], int],
        *parents: argparse.ArgumentParser,
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text, parents=[common, *parents])
        sub.set_defaults(handler=handler)
        return sub

    add("summary", "Overall totals, cache hit ratio, subagent share.", _summary, tuning, ranking)
    add("daily", "Tokens by day.", _section(render_text.daily, "days", analysis.days_json))
    add(
        "projects",
        "Tokens by project.",
        _section(render_text.projects, "projects", analysis.projects_json),
    )
    add("models", "Tokens by model.", _section(render_text.models, "models", analysis.models_json))
    add(
        "sessions",
        "Largest sessions.",
        _section(render_text.sessions, "top_sessions", analysis.sessions_json),
        ranking,
    )
    add(
        "tools",
        "Tool calls and the size of their results.",
        _section(render_text.tools, "tools", analysis.tools_json),
    )
    add(
        "findings",
        "Rule-based observations with their figures.",
        _section(render_text.findings, "findings", analysis.findings_json),
        tuning,
    )
    report = add("report", "Write a self-contained HTML report.", _report, tuning, ranking)
    report.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(DEFAULT_REPORT),
        metavar="FILE",
        help=f"Where to write the report (default {DEFAULT_REPORT}).",
    )

    template = commands.add_parser(
        "pricing-template",
        help="Write a pricing file with placeholder rates to fill in.",
        description="Write a pricing file with placeholder rates. The rates are not real "
        "prices; edit the file before using it.",
    )
    template.add_argument("output", nargs="?", type=Path, default=Path(DEFAULT_PRICING))
    template.add_argument("--force", action="store_true", help="Overwrite an existing file.")
    template.set_defaults(handler=_pricing_template)
    return root


def run_analysis(args: argparse.Namespace) -> tuple[Analysis, list[Path]]:
    """Load, filter, and aggregate according to the parsed arguments."""
    roots = _roots(args)
    selected = filters.Filters(
        since=args.since,
        until=args.until,
        project=args.project,
        model=args.model,
        tz=UTC if args.utc else None,
    )
    if selected.since and selected.until and selected.since > selected.until:
        raise CliError("--since is after --until")

    prices = None
    if args.pricing is not None:
        try:
            prices = pricing.load(args.pricing)
        except pricing.PricingError as error:
            raise CliError(str(error)) from error
        if prices.placeholder:
            print(
                f"token-audit: {args.pricing} still has placeholder rates; "
                "cost figures are not real.",
                file=sys.stderr,
            )

    try:
        thresholds = Thresholds().with_overrides(_overrides(getattr(args, "threshold", [])))
    except ValueError as error:
        raise CliError(str(error)) from error

    dataset = filters.apply(parser.load(roots), selected)
    result = analysis.analyze(
        dataset,
        filters=selected,
        pricing=prices,
        pricing_source=str(args.pricing) if args.pricing else "",
        thresholds=thresholds,
        top=getattr(args, "top", 10),
    )
    return result, roots


def _summary(args: argparse.Namespace) -> int:
    result, _ = run_analysis(args)
    if args.json:
        _print_json(analysis.full_json(result))
    else:
        _print_text(render_text.summary(result), result)
    return EXIT_OK


def _section(
    text: Callable[[Analysis], str], key: str, data: Callable[[Analysis], object]
) -> Callable[[argparse.Namespace], int]:
    """Build a handler for a command that shows one section of the analysis."""

    def handler(args: argparse.Namespace) -> int:
        result, _ = run_analysis(args)
        if args.json:
            _print_json(analysis.envelope(result, **{key: data(result)}))
        else:
            _print_text(text(result), result)
        return EXIT_OK

    return handler


def _report(args: argparse.Namespace) -> int:
    result, roots = run_analysis(args)
    html = report_html.render(
        result, generated=datetime.now().astimezone(), sources=[str(root) for root in roots]
    )
    try:
        args.output.write_text(html, encoding="utf-8")
    except OSError as error:
        raise CliError(f"cannot write {args.output}: {error.strerror}") from error
    if args.json:
        _print_json(analysis.full_json(result))
    else:
        print(f"Wrote {args.output} ({len(html.encode('utf-8')):,} bytes)")
    return EXIT_OK


def _pricing_template(args: argparse.Namespace) -> int:
    try:
        with args.output.open("w" if args.force else "x", encoding="utf-8") as handle:
            handle.write(pricing.TEMPLATE)
    except FileExistsError:
        raise CliError(f"{args.output} already exists; pass --force to overwrite") from None
    except OSError as error:
        raise CliError(f"cannot write {args.output}: {error.strerror}") from error
    print(
        f"Wrote {args.output}. Its rates are placeholders, not real prices. "
        "Fill in current rates and set placeholder = false before using it."
    )
    return EXIT_OK


def _roots(args: argparse.Namespace) -> list[Path]:
    if args.path:
        roots = [resolve_root(path.expanduser()) for path in args.path]
        missing = [str(root) for root in roots if not root.is_dir()]
        if missing:
            raise CliError("not a directory: " + ", ".join(missing))
        return roots
    roots = default_roots()
    if not roots:
        raise CliError(
            "no Claude Code log directory found. Looked in "
            f"${CONFIG_DIR_ENV}, ~/.config/claude/projects and ~/.claude/projects. "
            "Pass --path to point at one."
        )
    return roots


def _overrides(pairs: Sequence[str]) -> dict[str, str]:
    overrides = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator:
            raise ValueError(f"--threshold expects NAME=VALUE, got {pair!r}")
        overrides[name.strip().replace("-", "_")] = value.strip()
    return overrides


def _day(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a date like 2026-01-31, got {text!r}") from None


def _count(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or more")
    return value


def _print_text(text: str, result: Analysis) -> None:
    print(text)
    note = render_text.pricing_note(result)
    if note:
        print("\n" + note)


def _print_json(document: object) -> None:
    json.dump(document, sys.stdout, indent=2)
    sys.stdout.write("\n")
