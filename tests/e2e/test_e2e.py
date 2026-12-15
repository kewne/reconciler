"""End-to-end tests for the bank statement & invoice reconciler."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from reconciler.cli import app

CASES_DIR = Path(__file__).parent / "cases"

_SUMMARY_KEY_MAP: dict[str, str] = {
    "total_transactions": "Total Bank Transactions",
    "matched_transactions": "Matched Transactions",
    "unmatched_transactions": "Unmatched Transactions",
    "total_invoices": "Total Invoice Documents",
    "matched_invoices": "Matched Invoice Documents",
    "unmatched_invoices": "Unmatched Invoice Documents",
}


def _discover_cases() -> list[Path]:
    if not CASES_DIR.is_dir():
        return []
    return sorted(p for p in CASES_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))


def _find_statement_file(case_dir: Path) -> Path | None:
    statements = sorted(
        p for p in case_dir.iterdir() if p.is_file() and p.suffix.lower() in {".xlsx", ".xls"}
    )
    if len(statements) > 1:
        names = ", ".join(p.name for p in statements)
        raise AssertionError(f"Expected a single bank statement file in {case_dir}, found: {names}")
    return statements[0] if statements else None


def _parse_markdown_table(section_text: str) -> list[dict[str, str]]:
    lines = [line.strip() for line in section_text.splitlines() if line.strip().startswith("|")]
    if len(lines) < 3:
        return []

    def split_row(row: str) -> list[str]:
        cells = re.split(r"(?<!\\)\|", row.strip().strip("|"))
        return [cell.replace(r"\|", "|").strip() for cell in cells]

    headers = split_row(lines[0])
    rows: list[dict[str, str]] = []
    for line in lines[2:]:
        values = split_row(line)
        if len(values) == len(headers):
            rows.append(dict(zip(headers, values)))
    return rows


def _parse_report(markdown: str) -> dict[str, Any]:
    summary: dict[str, int] = {}
    for match in re.finditer(r"^- \*\*(.+?)\*\*:\s*(\d+)\s*$", markdown, re.MULTILINE):
        summary[match.group(1)] = int(match.group(2))

    sections: dict[str, str] = {}
    headings = list(re.finditer(r"^##\s+(.+?)\s*$", markdown, re.MULTILINE))
    for idx, heading in enumerate(headings):
        start = heading.end()
        end = headings[idx + 1].start() if idx + 1 < len(headings) else len(markdown)
        sections[heading.group(1)] = markdown[start:end]

    txn_rows = _parse_markdown_table(sections.get("Statement Transactions & Matched Documents", ""))
    unmatched_inv_rows = _parse_markdown_table(sections.get("Unmatched Invoice Documents", ""))
    return {
        "summary": summary,
        "transactions": txn_rows,
        "unmatched_invoices": unmatched_inv_rows,
    }


@pytest.mark.e2e
@pytest.mark.parametrize("case_dir", _discover_cases(), ids=lambda p: p.name)
def test_e2e_reconciliation(case_dir: Path, tmp_path: Path) -> None:
    statement_path = _find_statement_file(case_dir)
    if statement_path is None:
        pytest.skip(f"No bank statement file (*.xlsx / *.xls) found in {case_dir}")

    invoices_dir = case_dir / "invoices"
    assert invoices_dir.is_dir(), f"Missing invoices directory: {invoices_dir}"

    expected_path = case_dir / "expected.json"
    assert expected_path.is_file(), f"Missing expected result file: {expected_path}"
    expected: dict[str, Any] = json.loads(expected_path.read_text(encoding="utf-8"))

    report_path = tmp_path / "reconciliation_report.md"
    cli_args = [
        str(statement_path),
        str(invoices_dir),
        "--output",
        str(report_path),
        *expected.get("cli_args", []),
    ]

    runner = CliRunner()
    result = runner.invoke(app, cli_args)
    assert result.exit_code == 0, result.output
    assert report_path.is_file(), "Reconciler did not produce a Markdown report"

    parsed = _parse_report(report_path.read_text(encoding="utf-8"))

    for key, label in _SUMMARY_KEY_MAP.items():
        if key in expected:
            assert parsed["summary"].get(label) == expected[key], (
                f"{label}: expected {expected[key]}, got {parsed['summary'].get(label)}"
            )

    matched_rows = [
        row for row in parsed["transactions"] if row.get("Status", "").startswith("Matched")
    ]
    for exp_match in expected.get("matches", []):
        inv_name = exp_match["invoice"]
        exp_type = exp_match.get("match_type")
        exp_desc = exp_match.get("description")

        matching = [
            row
            for row in matched_rows
            if row.get("Matched Invoice Document(s)") == inv_name
            and (exp_type is None or row.get("Status") == f"Matched ({exp_type})")
            and (exp_desc is None or exp_desc.lower() in row.get("Description", "").lower())
        ]
        assert matching, (
            f"Expected match {exp_match!r} not found in matched rows: {matched_rows!r}"
        )

    if "unmatched_invoice_files" in expected:
        actual_unmatched = sorted(row["Filename"] for row in parsed["unmatched_invoices"])
        assert actual_unmatched == sorted(expected["unmatched_invoice_files"])
