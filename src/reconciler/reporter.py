"""Console, Markdown, and Excel report generation for reconciliation results."""

from __future__ import annotations

from copy import copy
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reconciler.models import BankTransaction, InvoiceDocument, ReconciliationReport, TransactionMatch

_UNMATCHED_ROW_FILL = PatternFill(fill_type="solid", start_color="FFC7CE", end_color="FFC7CE")
_MATCHED_COLUMN_HEADER = "Matched Invoice"
_UNMATCHED_INVOICES_SHEET = "Unmatched Invoices"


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

    amount_str = _format_amount(invoice.total_amount, invoice.currency)
    table.add_row(
        format_invoice_description(invoice),
        amount_str,
        str(invoice.invoice_date or "—"),
    )
    return table


def _format_unmatched_invoice_status(invoice: InvoiceDocument) -> str:
    """Return a concise status string for an unmatched invoice."""
    if not invoice.unreadable:
        return "Unmatched"
    reasons = ", ".join(invoice.unreadable_reasons)
    return f"Unreadable ({reasons})" if reasons else "Unreadable"


def print_invoice_table(
    invoice: InvoiceDocument,
    warnings: list[str] | None = None,
    console: Console | None = None,
) -> Table:
    """Print an extracted invoice table (and any warnings) to the terminal."""
    out = console or Console()
    table = build_invoice_table(invoice)
    out.print(table)
    if invoice.unreadable:
        out.print(f"[bold red]Status:[/bold red] {_format_unmatched_invoice_status(invoice)}")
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


def _invoice_display_names(invoices: list[InvoiceDocument]) -> dict[str, str]:
    """Map invoice_id to display filename, adding parent path segments only on filename collisions."""
    by_name: dict[str, list[InvoiceDocument]] = {}
    for inv in invoices:
        by_name.setdefault(inv.filename, []).append(inv)

    display_names: dict[str, str] = {}
    for filename, group in by_name.items():
        if len(group) == 1:
            display_names[group[0].invoice_id] = filename
            continue

        parts_by_id = {
            inv.invoice_id: Path(inv.file_path).parts if inv.file_path else (filename,)
            for inv in group
        }
        max_depth = max(len(parts) for parts in parts_by_id.values())
        resolved: dict[str, str] = {}
        for depth in range(2, max_depth + 1):
            candidates = {
                inv_id: Path(*parts[-depth:]).as_posix() if parts else filename
                for inv_id, parts in parts_by_id.items()
            }
            if len(set(candidates.values())) == len(group):
                resolved = candidates
                break

        for inv in group:
            display_names[inv.invoice_id] = resolved.get(inv.invoice_id, inv.file_path or filename)

    return display_names


def render_markdown_report(report: ReconciliationReport) -> str:
    """Render a ReconciliationReport as a structured Markdown document."""
    match_by_txn_id: dict[str, TransactionMatch] = {
        txn.transaction_id: m for m in report.matches for txn in m.transactions
    }
    display_names = _invoice_display_names(report.invoices)
    matched_txn_count = sum(len(m.transactions) for m in report.matches)
    matched_invoice_count = len(report.matches)
    unreadable_invoice_count = sum(1 for inv in report.invoices if inv.unreadable)

    dirs = report.invoices_dirs or ([report.invoices_dir] if report.invoices_dir else [])
    if len(dirs) <= 1:
        dirs_line = f"- **Invoices Directory**: `{dirs[0] if dirs else ''}`"
    else:
        formatted_dirs = ", ".join(f"`{d}`" for d in dirs)
        dirs_line = f"- **Invoices Directories**: {formatted_dirs}"

    lines: list[str] = [
        "# Bank Statement & Invoice Reconciliation Report",
        "",
        "## Summary",
        f"- **Bank Statement**: `{report.bank_statement_path}`",
        dirs_line,
        f"- **Ollama Model**: `{report.model_name}`",
        f"- **Total Bank Transactions**: {len(report.transactions)}",
        f"- **Matched Transactions**: {matched_txn_count}",
        f"- **Unmatched Transactions**: {len(report.unmatched_transactions)}",
        f"- **Total Invoice Documents**: {len(report.invoices)}",
        f"- **Matched Invoice Documents**: {matched_invoice_count}",
        f"- **Unmatched Invoice Documents**: {len(report.unmatched_invoices)}",
        f"- **Unreadable Invoice Documents**: {unreadable_invoice_count}",
        "",
        "## Statement Transactions & Matched Documents",
        "",
        "| Txn ID | Date | Description | Amount | Status | Method | Matched Invoice Document(s) | Invoice # | Confidence | Rationale |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]

    for txn in report.transactions:
        match = match_by_txn_id.get(txn.transaction_id)
        if match:
            doc_names = display_names.get(match.invoice.invoice_id, match.invoice.filename)
            inv_nums = match.invoice.invoice_number or "—"
            status = f"Matched ({match.match_type})"
            method = match.match_source
            conf = match.confidence
            rationale = match.rationale
        else:
            doc_names = "—"
            inv_nums = "—"
            status = "Unmatched"
            method = "—"
            conf = "—"
            rationale = "No matching invoice found"

        lines.append(
            f"| {_escape_md(txn.transaction_id)} "
            f"| {_escape_md(txn.transaction_date)} "
            f"| {_escape_md(txn.description)} "
            f"| {_format_amount(txn.amount, txn.currency)} "
            f"| {_escape_md(status)} "
            f"| {_escape_md(method)} "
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
                "| Invoice ID | Filename | Invoice # | Vendor | Invoice Date | Total Amount | Extraction | Status |",
                "| --- | --- | --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for inv in report.unmatched_invoices:
            amt_str = _format_amount(inv.total_amount, inv.currency)
            inv_name = display_names.get(inv.invoice_id, inv.filename)
            status_str = _format_unmatched_invoice_status(inv)
            lines.append(
                f"| {_escape_md(inv.invoice_id)} "
                f"| {_escape_md(inv_name)} "
                f"| {_escape_md(inv.invoice_number)} "
                f"| {_escape_md(inv.vendor)} "
                f"| {_escape_md(inv.invoice_date)} "
                f"| {amt_str} "
                f"| {_escape_md(inv.extraction_method)} "
                f"| {_escape_md(status_str)} |"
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


def _unique_sheet_name(existing_names: list[str], base_name: str) -> str:
    """Return `base_name` or a numbered variant that does not collide with `existing_names`."""
    if base_name not in existing_names:
        return base_name
    suffix = 2
    while True:
        candidate = f"{base_name} ({suffix})"
        if candidate not in existing_names:
            return candidate
        suffix += 1


def write_xlsx_report(report: ReconciliationReport, output_path: str | Path) -> Path:
    """Write an annotated copy of the statement workbook with matched files, light-red unmatched rows, and an Unmatched Invoices sheet."""
    statement_path = Path(report.bank_statement_path)
    if not statement_path.exists():
        raise FileNotFoundError(f"Bank statement file not found: {statement_path}")

    wb = openpyxl.load_workbook(statement_path)
    display_names = _invoice_display_names(report.invoices)
    match_by_txn_id: dict[str, TransactionMatch] = {
        txn.transaction_id: m for m in report.matches for txn in m.transactions
    }
    unmatched_txn_ids: set[str] = {txn.transaction_id for txn in report.unmatched_transactions}

    txns_by_sheet: dict[str, list[BankTransaction]] = {}
    for txn in report.transactions:
        if txn.source_sheet and txn.source_row is not None and txn.source_sheet in wb.sheetnames:
            txns_by_sheet.setdefault(txn.source_sheet, []).append(txn)

    for sheet_name, sheet_txns in txns_by_sheet.items():
        ws = wb[sheet_name]
        header_row = next(
            (txn.source_header_row for txn in sheet_txns if txn.source_header_row is not None),
            1,
        )
        relevant_rows = [header_row] + [
            txn.source_row for txn in sheet_txns if txn.source_row is not None
        ]
        non_empty_cols = [
            col
            for row_num in relevant_rows
            for col in range(1, ws.max_column + 1)
            if ws.cell(row=row_num, column=col).value is not None
        ]
        first_col = min(non_empty_cols) if non_empty_cols else 1
        last_col = max(non_empty_cols) if non_empty_cols else ws.max_column
        match_col = last_col + 1

        header_cell = ws.cell(row=header_row, column=match_col, value=_MATCHED_COLUMN_HEADER)
        prev_header = ws.cell(row=header_row, column=last_col)
        if prev_header.has_style:
            header_cell.font = copy(prev_header.font)
            header_cell.fill = copy(prev_header.fill)
            header_cell.border = copy(prev_header.border)
            header_cell.alignment = copy(prev_header.alignment)

        max_match_len = len(_MATCHED_COLUMN_HEADER)
        for txn in sheet_txns:
            assert txn.source_row is not None
            row_num = txn.source_row
            match = match_by_txn_id.get(txn.transaction_id)
            if match is not None:
                matched_name = display_names.get(match.invoice.invoice_id, match.invoice.filename)
                ws.cell(row=row_num, column=match_col, value=matched_name)
                max_match_len = max(max_match_len, len(matched_name))
            elif txn.transaction_id in unmatched_txn_ids:
                for col in range(first_col, match_col + 1):
                    ws.cell(row=row_num, column=col).fill = copy(_UNMATCHED_ROW_FILL)

        ws.column_dimensions[get_column_letter(match_col)].width = min(max_match_len + 4, 60)

    unmatched_sheet_name = _unique_sheet_name(wb.sheetnames, _UNMATCHED_INVOICES_SHEET)
    unmatched_ws = wb.create_sheet(title=unmatched_sheet_name)
    unmatched_headers = [
        "Filename",
        "Invoice #",
        "Vendor",
        "Invoice Date",
        "Total Amount",
        "Currency",
        "Status",
    ]
    unmatched_ws.append(unmatched_headers)
    bold_font = Font(bold=True)
    for col in range(1, len(unmatched_headers) + 1):
        unmatched_ws.cell(row=1, column=col).font = bold_font

    for inv in report.unmatched_invoices:
        unmatched_ws.append(
            [
                display_names.get(inv.invoice_id, inv.filename),
                inv.invoice_number or "",
                inv.vendor or "",
                inv.invoice_date.isoformat() if inv.invoice_date else "",
                inv.total_amount,
                inv.currency or "",
                _format_unmatched_invoice_status(inv),
            ]
        )

    for col_idx, header in enumerate(unmatched_headers, start=1):
        max_len = len(header)
        for row_idx in range(2, unmatched_ws.max_row + 1):
            val = unmatched_ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        unmatched_ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 60)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


def print_console_report(
    report: ReconciliationReport,
    output_path: Path | None = None,
    xlsx_output_path: Path | None = None,
    console: Console | None = None,
) -> None:
    """Display a rich summary of the reconciliation results in the terminal."""
    out = console or Console()
    matched_txn_count = sum(len(m.transactions) for m in report.matches)
    matched_invoice_count = len(report.matches)
    unreadable_invoice_count = sum(1 for inv in report.invoices if inv.unreadable)

    out.print(
        Panel.fit(
            f"[bold]Transactions:[/bold] {len(report.transactions)} total | "
            f"[green]{matched_txn_count} matched[/green] | "
            f"[yellow]{len(report.unmatched_transactions)} unmatched[/yellow]\n"
            f"[bold]Invoices:[/bold] {len(report.invoices)} total | "
            f"[green]{matched_invoice_count} matched[/green] | "
            f"[yellow]{len(report.unmatched_invoices)} unmatched[/yellow] | "
            f"[red]{unreadable_invoice_count} unreadable[/red]\n"
            f"[bold]Model:[/bold] {report.model_name}",
            title="Reconciliation Summary",
        )
    )

    txn_table = Table(title="Statement Transactions & Matched Documents")
    txn_table.add_column("Txn ID", style="cyan", no_wrap=True)
    txn_table.add_column("Date", no_wrap=True)
    txn_table.add_column("Description")
    txn_table.add_column("Amount", justify="right", no_wrap=True)
    txn_table.add_column("Method", no_wrap=True)
    txn_table.add_column("Matched Document(s)", style="green")

    display_names = _invoice_display_names(report.invoices)
    match_by_txn_id = {txn.transaction_id: m for m in report.matches for txn in m.transactions}
    for txn in report.transactions:
        match = match_by_txn_id.get(txn.transaction_id)
        if match:
            doc_name = display_names.get(match.invoice.invoice_id, match.invoice.filename)
            docs = f"{doc_name} ({match.invoice.invoice_number or match.invoice.invoice_id})"
            method = match.match_source
        else:
            docs = "[yellow]UNMATCHED[/yellow]"
            method = "—"
        txn_table.add_row(
            txn.transaction_id,
            str(txn.transaction_date or "—"),
            txn.description,
            _format_amount(txn.amount, txn.currency),
            method,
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
        unmatched_inv_table.add_column("Status")
        for inv in report.unmatched_invoices:
            amt = _format_amount(inv.total_amount, inv.currency)
            status = _format_unmatched_invoice_status(inv)
            status_cell = f"[red]{status}[/red]" if inv.unreadable else status
            unmatched_inv_table.add_row(
                inv.invoice_id,
                display_names.get(inv.invoice_id, inv.filename),
                inv.vendor or "—",
                amt,
                status_cell,
            )
        out.print(unmatched_inv_table)

    if output_path is not None:
        out.print(f"\n[bold green]Markdown report written to:[/bold green] {output_path}")
    if xlsx_output_path is not None:
        out.print(f"[bold green]Excel report written to:[/bold green] {xlsx_output_path}")
