"""Typer CLI entry point for the bank statement & invoice reconciliation agent."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
import logging
import os
from pathlib import Path
from typing import Annotated, Iterator

import typer
from langchain_core.language_models.chat_models import BaseChatModel
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from reconciler.excel_extractor import extract_bank_transactions
from reconciler.invoice_generator import GeneratedInvoice, ScanOptions, generate_random_invoice_pdf
from reconciler.llm import create_ollama_llm, ensure_ollama_running
from reconciler.matcher import reconcile
from reconciler.models import BankTransaction, InvoiceDocument
from reconciler.pdf_extractor import extract_invoice_from_pdf, extract_invoices_from_paths
from reconciler.reporter import (
    print_console_report,
    print_invoice_table,
    print_transactions_table,
    write_markdown_report,
    write_xlsx_report,
)

app = typer.Typer(
    name="reconcile",
    help="Reconcile an Excel bank statement against PDF invoice documents using LangChain + Ollama.",
    add_completion=False,
)

extract_invoice_app = typer.Typer(
    name="extract-invoice",
    help="Extract description, amount, and date from a single PDF invoice document.",
    add_completion=False,
)

extract_statement_app = typer.Typer(
    name="extract-statement",
    help="Extract transactions from an Excel bank statement.",
    add_completion=False,
)

generate_invoice_app = typer.Typer(
    name="generate-invoice",
    help="Generate one or more random invoice PDF documents.",
    add_completion=False,
)


@contextmanager
def _ollama_session(
    model: str,
    base_url: str,
    auto_start_ollama: bool,
    console: Console,
) -> Iterator[tuple[BaseChatModel | None, list[str]]]:
    """Initialize Ollama (auto-starting locally if configured) and clean up on exit."""
    llm = create_ollama_llm(model=model, base_url=base_url)
    startup_warnings: list[str] = []
    started_proc = None

    if llm is not None:
        ok, started_proc, ollama_msg = ensure_ollama_running(
            base_url=base_url,
            model=model,
            auto_start=auto_start_ollama,
        )
        if started_proc is not None:
            console.print(f"[green]Started local Ollama server[/green] for [cyan]{base_url}[/cyan].")
        if ollama_msg:
            console.print(f"[bold yellow]Warning:[/bold yellow] {ollama_msg}")
            startup_warnings.append(ollama_msg)
        if not ok:
            llm = None

    try:
        yield llm, startup_warnings
    finally:
        if started_proc is not None:
            started_proc.terminate()
            try:
                started_proc.wait(timeout=5)
            except Exception:
                started_proc.kill()


def run_reconciliation(
    bank_statement: Path,
    invoices_dir: Path | Sequence[Path],
    model: str = "bonsai-2",
    base_url: str = "http://localhost:11434",
    output: Path = Path("reconciliation_report.md"),
    output_xlsx: Path | None = None,
    amount_tolerance: float = 0.01,
    date_window_days: int = 14,
    max_group_size: int = 5,
    default_currency: str | None = None,
    auto_start_ollama: bool = True,
    console: Console | None = None,
) -> Path:
    """Execute the full reconciliation pipeline and write the Markdown report."""
    out = console or Console()
    invoices_dirs = [invoices_dir] if isinstance(invoices_dir, Path) else list(invoices_dir)
    with _ollama_session(model=model, base_url=base_url, auto_start_ollama=auto_start_ollama, console=out) as (
        llm,
        startup_warnings,
    ):
        out.print(f"[bold]1/3[/bold] Extracting bank transactions from [cyan]{bank_statement}[/cyan]...")
        transactions, txn_warnings = extract_bank_transactions(
            bank_statement,
            llm=llm,
            default_currency=default_currency,
        )

        dirs_display = ", ".join(f"[cyan]{escape(str(d))}[/cyan]" for d in invoices_dirs)
        out.print(f"[bold]2/3[/bold] Extracting PDF invoices from {dirs_display}...")
        invoices, inv_warnings = extract_invoices_from_paths(
            invoices_dirs,
            llm=llm,
            on_file=lambda pdf_path, idx, total: out.print(
                f"  ({idx}/{total}) Extracting [cyan]{escape(pdf_path.name)}[/cyan]..."
            ),
        )

        out.print(f"[bold]3/3[/bold] Reconciling {len(transactions)} transactions with {len(invoices)} invoices using [cyan]{model}[/cyan]...")
        report = reconcile(
            transactions=transactions,
            invoices=invoices,
            bank_statement_path=str(bank_statement),
            invoices_dir=[str(d) for d in invoices_dirs],
            model_name=model,
            llm=llm,
            amount_tolerance=amount_tolerance,
            date_window_days=date_window_days,
            max_group_size=max_group_size,
            warnings=startup_warnings + txn_warnings + inv_warnings,
        )

        written_path = write_markdown_report(report, output)
        written_xlsx_path = (
            write_xlsx_report(report, output_xlsx) if output_xlsx is not None else None
        )
        print_console_report(
            report,
            output_path=written_path,
            xlsx_output_path=written_xlsx_path,
            console=out,
        )
        return written_path


class _RichDebugHandler(logging.Handler):
    """Forward debug log records to a Rich Console."""

    def __init__(self, console: Console) -> None:
        super().__init__(level=logging.DEBUG)
        self._console = console

    def emit(self, record: logging.LogRecord) -> None:
        self._console.print(
            f"[dim]\\[debug][/dim] {escape(record.getMessage())}",
            soft_wrap=True,
        )


@contextmanager
def _extraction_debug_logging(enabled: bool, console: Console) -> Iterator[None]:
    """Temporarily stream DEBUG logs from invoice extraction modules to `console`."""
    if not enabled:
        yield
        return

    logger_names = ("reconciler.pdf_extractor", "reconciler.llm")
    handler = _RichDebugHandler(console)
    previous_levels: list[tuple[logging.Logger, int]] = []
    for name in logger_names:
        log = logging.getLogger(name)
        previous_levels.append((log, log.level))
        log.setLevel(logging.DEBUG)
        log.addHandler(handler)
    try:
        yield
    finally:
        for log, prev_level in previous_levels:
            log.removeHandler(handler)
            log.setLevel(prev_level)


def run_extract_invoice(
    invoice_file: Path,
    model: str = "bonsai-2",
    base_url: str = "http://localhost:11434",
    auto_start_ollama: bool = True,
    debug: bool = False,
    console: Console | None = None,
) -> InvoiceDocument:
    """Extract data from a single PDF invoice and print it as a table."""
    out = console or Console()
    with _ollama_session(model=model, base_url=base_url, auto_start_ollama=auto_start_ollama, console=out) as (
        llm,
        _,
    ):
        out.print(f"Extracting PDF invoice [cyan]{escape(invoice_file.name)}[/cyan]...")
        with _extraction_debug_logging(enabled=debug, console=out):
            invoice, warnings = extract_invoice_from_pdf(invoice_file, invoice_id="INV-001", llm=llm)
        print_invoice_table(invoice, warnings=warnings, console=out)
        return invoice


def run_extract_statement(
    bank_statement: Path,
    model: str = "bonsai-2",
    base_url: str = "http://localhost:11434",
    default_currency: str | None = None,
    auto_start_ollama: bool = True,
    console: Console | None = None,
) -> list[BankTransaction]:
    """Extract transactions from an Excel bank statement and print them as a table."""
    out = console or Console()
    with _ollama_session(model=model, base_url=base_url, auto_start_ollama=auto_start_ollama, console=out) as (
        llm,
        _,
    ):
        transactions, warnings = extract_bank_transactions(
            bank_statement,
            llm=llm,
            default_currency=default_currency,
        )
        print_transactions_table(
            transactions,
            source_name=bank_statement.name,
            warnings=warnings,
            console=out,
        )
        return transactions


def run_generate_invoices(
    output: Path | None = None,
    count: int = 1,
    currency: str | None = None,
    seed: int | None = None,
    items: int | None = None,
    scan_opts: ScanOptions | None = None,
    console: Console | None = None,
) -> list[tuple[Path, GeneratedInvoice]]:
    """Generate one or more random invoice PDFs and print a summary table."""
    if count < 1:
        raise ValueError("count must be at least 1")
    if count > 1 and output is not None and output.suffix.lower() == ".pdf":
        raise ValueError("When generating multiple invoices (--count > 1), --output must be a directory.")

    out = console or Console()
    results: list[tuple[Path, GeneratedInvoice]] = []
    for idx in range(count):
        item_seed = seed + idx if seed is not None else None
        pdf_path, invoice = generate_random_invoice_pdf(
            output_path=output,
            seed=item_seed,
            currency=currency,
            num_items=items,
            scan_opts=scan_opts,
        )
        results.append((pdf_path, invoice))

    table = Table(title="Generated Invoice PDFs")
    table.add_column("File", style="cyan")
    table.add_column("Invoice #")
    table.add_column("Vendor")
    table.add_column("Date")
    table.add_column("Due Date")
    table.add_column("Total", justify="right", style="green")
    for pdf_path, invoice in results:
        table.add_row(
            str(pdf_path),
            invoice.invoice_number,
            invoice.vendor,
            invoice.invoice_date.isoformat(),
            invoice.due_date.isoformat(),
            f"{invoice.total_amount:,.2f} {invoice.currency}",
        )
    out.print(table)
    return results


@app.command()
def main(
    bank_statement: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to the Excel bank statement (.xlsx)"),
    ],
    invoices_paths: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=True,
            readable=True,
            help="One or more PDF invoice files or directories containing PDF invoice documents",
        ),
    ],
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="Ollama server base URL"),
    ] = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output path for the Markdown reconciliation report"),
    ] = Path("reconciliation_report.md"),
    output_xlsx: Annotated[
        Path | None,
        typer.Option(
            "--output-xlsx",
            help="Optional output path for the annotated Excel (.xlsx) reconciliation workbook",
        ),
    ] = None,
    amount_tolerance: Annotated[
        float,
        typer.Option("--amount-tolerance", help="Maximum allowed amount difference for matching"),
    ] = 0.01,
    date_window_days: Annotated[
        int,
        typer.Option("--date-window-days", help="Preferred days between invoice date and bank posting date"),
    ] = 14,
    max_group_size: Annotated[
        int,
        typer.Option("--max-group-size", help="Maximum number of transactions in a many-to-one match"),
    ] = 5,
    default_currency: Annotated[
        str | None,
        typer.Option(
            "--default-currency",
            help="Fallback 3-letter currency code (e.g. EUR, USD) when the bank statement has no currency",
        ),
    ] = None,
    auto_start_ollama: Annotated[
        bool,
        typer.Option("--auto-start-ollama/--no-auto-start-ollama", help="Auto-start 'ollama serve' if local Ollama is not running"),
    ] = True,
) -> None:
    """Reconcile a bank statement Excel file with PDF invoice documents."""
    run_reconciliation(
        bank_statement=bank_statement,
        invoices_dir=invoices_paths,
        base_url=base_url,
        output=output,
        output_xlsx=output_xlsx,
        amount_tolerance=amount_tolerance,
        date_window_days=date_window_days,
        max_group_size=max_group_size,
        default_currency=default_currency,
        auto_start_ollama=auto_start_ollama,
    )


@extract_invoice_app.command()
def extract_invoice(
    invoice_file: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to the PDF invoice file"),
    ],
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="Ollama server base URL"),
    ] = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
    auto_start_ollama: Annotated[
        bool,
        typer.Option("--auto-start-ollama/--no-auto-start-ollama", help="Auto-start 'ollama serve' if local Ollama is not running"),
    ] = True,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Log the path taken through the invoice extraction algorithm"),
    ] = False,
) -> None:
    """Extract description, amount, and date from a PDF invoice and print a table."""
    run_extract_invoice(
        invoice_file=invoice_file,
        base_url=base_url,
        auto_start_ollama=auto_start_ollama,
        debug=debug,
    )


@extract_statement_app.command()
def extract_statement(
    bank_statement: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True, help="Path to the Excel bank statement (.xlsx)"),
    ],
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="Ollama server base URL"),
    ] = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
    default_currency: Annotated[
        str | None,
        typer.Option(
            "--default-currency",
            help="Fallback 3-letter currency code (e.g. EUR, USD) when the bank statement has no currency",
        ),
    ] = None,
    auto_start_ollama: Annotated[
        bool,
        typer.Option("--auto-start-ollama/--no-auto-start-ollama", help="Auto-start 'ollama serve' if local Ollama is not running"),
    ] = True,
) -> None:
    """Extract transactions from an Excel bank statement and print a table."""
    run_extract_statement(
        bank_statement=bank_statement,
        base_url=base_url,
        default_currency=default_currency,
        auto_start_ollama=auto_start_ollama,
    )


@generate_invoice_app.command()
def generate_invoice(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output PDF file path or directory (defaults to current directory)"),
    ] = None,
    count: Annotated[
        int,
        typer.Option("--count", "-n", min=1, help="Number of random invoice PDFs to generate"),
    ] = 1,
    currency: Annotated[
        str | None,
        typer.Option("--currency", "-c", help="3-letter currency code (e.g. USD, EUR, GBP); random if omitted"),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Optional integer seed for reproducible invoice generation"),
    ] = None,
    items: Annotated[
        int | None,
        typer.Option("--items", min=1, help="Number of line items per invoice (random 1-5 if omitted)"),
    ] = None,
    scanned: Annotated[
        bool,
        typer.Option(
            "--scanned/--no-scanned",
            help="Render pages as rasterized scanned-style images (no selectable text layer)",
        ),
    ] = False,
) -> None:
    """Generate one or more random invoice PDF documents."""
    if count > 1 and output is not None and output.suffix.lower() == ".pdf":
        raise typer.BadParameter("When --count > 1, --output must be a directory, not a .pdf file.")
    run_generate_invoices(
        output=output,
        count=count,
        currency=currency,
        seed=seed,
        items=items,
        scan_opts=ScanOptions() if scanned else None,
    )


if __name__ == "__main__":
    app()
