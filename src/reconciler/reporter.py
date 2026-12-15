"""Console and Markdown report generation for reconciliation results."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reconciler.models import BankTransaction, InvoiceDocument, ReconciliationReport, TransactionMatch


def _format_amount(amount: float | None, currency: str | None) -> str:
    """Format a monetary amount with an optional currency code."""
    if amount is None:
        return "—"
    return f"{amount:,.2f} {currency}" if currency else f"{amount:,.2f}"


def format_invoice_description(invoice: InvoiceDocument) -> str:
    """Build a human-readable description from extracted invoice fields."""
    parts: list[str] = []
    if invoice.vendor:
        parts.append(invoice.vendor.strip())
    if invoice.invoice_number:
        parts.append(invoice.invoice_number.strip())
    if invoice.notes:
        parts.append(invoice.notes.strip())
    return " - ".join(parts) if parts else invoice.filename


def build_invoice_table(invoice: InvoiceDocument) -> Table:
    """Build a Rich table with Description, Amount, and Date for an extracted invoice."""
    table = Table(title=f"Extracted Invoice Data: {invoice.filename}")
    table.add_column("Description")
    table.add_column("Amount", justify="right", no_wrap=True)
    table.add_column("Date", no_wrap=True)

    amount_str = (
        f"{invoice.total_amount:,.2f} {invoice.currency}"
        if invoice.total_amount is not None
        else "—"
    )
    table.add_row(
        format_invoice_description(invoice),
        amount_str,
        str(invoice.invoice_date or "—"),
    )
    return table


def print_invoice_table(
    invoice: InvoiceDocument,
    warnings: list[str] | None = None,
    console: Console | None = None,
) -> Table:
    """Print an extracted invoice table (and any warnings) to the terminal."""
    out = console or Console()
    table = build_invoice_table(invoice)
    out.print(table)
    for warning in warnings or []:
        out.print(f"[bold yellow]Warning:[/bold yellow] {warning}")
    return table


def build_transactions_table(
    transactions: list[BankTransaction],
    source_name: str | None = None,
) -> Table:
    """Build a Rich table for extracted bank statement transactions."""
    title = (
        f"Extracted Bank Transactions: {source_name}"
        if source_name
        else "Extracted Bank Transactions"
    )
    has_fx = any(txn.exchange_rate is not None for txn in transactions)
    table = Table(title=title)
    table.add_column("Txn ID", style="cyan", no_wrap=True)
    table.add_column("Date", no_wrap=True)
    table.add_column("Description")
    table.add_column("Amount", justify="right", no_wrap=True)
    if has_fx:
        table.add_column("FX Rate", justify="right", no_wrap=True)
    table.add_column("Direction", no_wrap=True)
    table.add_column("Reference", no_wrap=True)

    for txn in transactions:
        row = [
            txn.transaction_id,
            str(txn.transaction_date or "—"),
            txn.description,
            _format_amount(txn.amount, txn.currency),
        ]
        if has_fx:
            row.append(f"{txn.exchange_rate:g}" if txn.exchange_rate is not None else "—")
        row.extend([txn.direction, txn.reference or "—"])
        table.add_row(*row)
    return table


def print_transactions_table(
    transactions: list[BankTransaction],
    source_name: str | None = None,
    warnings: list[str] | None = None,
    console: Console | None = None,
) -> Table:
    """Print an extracted bank transactions table (and any warnings) to the terminal."""
    out = console or Console()
    table = build_transactions_table(transactions, source_name=source_name)
    out.print(table)
    if not transactions:
        out.print("[yellow]No bank transactions were extracted.[/yellow]")
    for warning in warnings or []:
        out.print(f"[bold yellow]Warning:[/bold yellow] {warning}")
    return table


def _escape_md(value: object) -> str:
    if value is None:
        return "—"
    text = str(value).replace("|", "\\|").replace("\n", " ").strip()
    return text or "—"


def render_markdown_report(report: ReconciliationReport) -> str:
    """Render a ReconciliationReport as a structured Markdown document."""
    match_by_txn_id: dict[str, TransactionMatch] = {
        txn.transaction_id: m for m in report.matches for txn in m.transactions
    }
    matched_txn_count = sum(len(m.transactions) for m in report.matches)
    matched_invoice_count = len(report.matches)

    lines: list[str] = [
        "# Bank Statement & Invoice Reconciliation Report",
        "",
        "## Summary",
        f"- **Bank Statement**: `{report.bank_statement_path}`",
        f"- **Invoices Directory**: `{report.invoices_dir}`",
        f"- **Ollama Model**: `{report.model_name}`",
        f"- **Total Bank Transactions**: {len(report.transactions)}",
        f"- **Matched Transactions**: {matched_txn_count}",
        f"- **Unmatched Transactions**: {len(report.unmatched_transactions)}",
        f"- **Total Invoice Documents**: {len(report.invoices)}",
        f"- **Matched Invoice Documents**: {matched_invoice_count}",
        f"- **Unmatched Invoice Documents**: {len(report.unmatched_invoices)}",
        "",
        "## Statement Transactions & Matched Documents",
        "",
        "| Txn ID | Date | Description | Amount | Status | Matched Invoice Document(s) | Invoice # | Confidence | Rationale |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]

    for txn in report.transactions:
        match = match_by_txn_id.get(txn.transaction_id)
        if match:
            doc_names = match.invoice.filename
            inv_nums = match.invoice.invoice_number or "—"
            status = f"Matched ({match.match_type})"
            conf = match.confidence
            rationale = match.rationale
        else:
            doc_names = "—"
            inv_nums = "—"
            status = "Unmatched"
            conf = "—"
            rationale = "No matching invoice found"

        lines.append(
            f"| {_escape_md(txn.transaction_id)} "
            f"| {_escape_md(txn.transaction_date)} "
            f"| {_escape_md(txn.description)} "
            f"| {_format_amount(txn.amount, txn.currency)} "
            f"| {_escape_md(status)} "
            f"| {_escape_md(doc_names)} "
            f"| {_escape_md(inv_nums)} "
            f"| {_escape_md(conf)} "
            f"| {_escape_md(rationale)} |"
        )

    lines.extend(["", "## Unmatched Bank Transactions", ""])
    if not report.unmatched_transactions:
        lines.append("_All bank transactions were matched._")
    else:
        lines.extend(
            [
                "| Txn ID | Date | Description | Amount | Direction | Reference |",
                "| --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for txn in report.unmatched_transactions:
            lines.append(
                f"| {_escape_md(txn.transaction_id)} "
                f"| {_escape_md(txn.transaction_date)} "
                f"| {_escape_md(txn.description)} "
                f"| {_format_amount(txn.amount, txn.currency)} "
                f"| {_escape_md(txn.direction)} "
                f"| {_escape_md(txn.reference)} |"
            )

    lines.extend(["", "## Unmatched Invoice Documents", ""])
    if not report.unmatched_invoices:
        lines.append("_All invoice documents were matched._")
    else:
        lines.extend(
            [
                "| Invoice ID | Filename | Invoice # | Vendor | Invoice Date | Total Amount | Extraction |",
                "| --- | --- | --- | --- | --- | ---: | --- |",
            ]
        )
        for inv in report.unmatched_invoices:
            amt_str = f"{inv.total_amount:,.2f} {inv.currency}" if inv.total_amount is not None else "—"
            lines.append(
                f"| {_escape_md(inv.invoice_id)} "
                f"| {_escape_md(inv.filename)} "
                f"| {_escape_md(inv.invoice_number)} "
                f"| {_escape_md(inv.vendor)} "
                f"| {_escape_md(inv.invoice_date)} "
                f"| {amt_str} "
                f"| {_escape_md(inv.extraction_method)} |"
            )

    if report.warnings:
        lines.extend(["", "## Warnings & Notes", ""])
        for warning in report.warnings:
            lines.append(f"- {warning}")

    lines.append("")
    return "\n".join(lines)


def write_markdown_report(report: ReconciliationReport, output_path: str | Path) -> Path:
    """Write the Markdown reconciliation report to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown_report(report), encoding="utf-8")
    return path


def print_console_report(
    report: ReconciliationReport,
    output_path: Path | None = None,
    console: Console | None = None,
) -> None:
    """Display a rich summary of the reconciliation results in the terminal."""
    out = console or Console()
    matched_txn_count = sum(len(m.transactions) for m in report.matches)
    matched_invoice_count = len(report.matches)

    out.print(
        Panel.fit(
            f"[bold]Transactions:[/bold] {len(report.transactions)} total | "
            f"[green]{matched_txn_count} matched[/green] | "
            f"[yellow]{len(report.unmatched_transactions)} unmatched[/yellow]\n"
            f"[bold]Invoices:[/bold] {len(report.invoices)} total | "
            f"[green]{matched_invoice_count} matched[/green] | "
            f"[yellow]{len(report.unmatched_invoices)} unmatched[/yellow]\n"
            f"[bold]Model:[/bold] {report.model_name}",
            title="Reconciliation Summary",
        )
    )

    txn_table = Table(title="Statement Transactions & Matched Documents")
    txn_table.add_column("Txn ID", style="cyan", no_wrap=True)
    txn_table.add_column("Date", no_wrap=True)
    txn_table.add_column("Description")
    txn_table.add_column("Amount", justify="right", no_wrap=True)
    txn_table.add_column("Matched Document(s)", style="green")

    match_by_txn_id = {txn.transaction_id: m for m in report.matches for txn in m.transactions}
    for txn in report.transactions:
        match = match_by_txn_id.get(txn.transaction_id)
        if match:
            docs = f"{match.invoice.filename} ({match.invoice.invoice_number or match.invoice.invoice_id})"
        else:
            docs = "[yellow]UNMATCHED[/yellow]"
        txn_table.add_row(
            txn.transaction_id,
            str(txn.transaction_date or "—"),
            txn.description,
            _format_amount(txn.amount, txn.currency),
            docs,
        )
    out.print(txn_table)

    if report.unmatched_transactions:
        unmatched_txn_table = Table(title="Unmatched Bank Transactions", style="yellow")
        unmatched_txn_table.add_column("Txn ID")
        unmatched_txn_table.add_column("Date")
        unmatched_txn_table.add_column("Description")
        unmatched_txn_table.add_column("Amount", justify="right")
        for txn in report.unmatched_transactions:
            unmatched_txn_table.add_row(
                txn.transaction_id,
                str(txn.transaction_date or "—"),
                txn.description,
                _format_amount(txn.amount, txn.currency),
            )
        out.print(unmatched_txn_table)

    if report.unmatched_invoices:
        unmatched_inv_table = Table(title="Unmatched Invoice Documents", style="yellow")
        unmatched_inv_table.add_column("Invoice ID")
        unmatched_inv_table.add_column("Filename")
        unmatched_inv_table.add_column("Vendor")
        unmatched_inv_table.add_column("Amount", justify="right")
        for inv in report.unmatched_invoices:
            amt = f"{inv.total_amount:,.2f} {inv.currency}" if inv.total_amount is not None else "—"
            unmatched_inv_table.add_row(
                inv.invoice_id,
                inv.filename,
                inv.vendor or "—",
                amt,
            )
        out.print(unmatched_inv_table)

    if output_path is not None:
        out.print(f"\n[bold green]Markdown report written to:[/bold green] {output_path}")
