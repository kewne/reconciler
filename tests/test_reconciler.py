"""Unit and integration tests for the bank statement & invoice reconciliation agent."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from typer.testing import CliRunner

from reconciler.cli import app, extract_invoice_app, extract_statement_app
from reconciler.excel_extractor import extract_bank_transactions
from reconciler.matcher import generate_candidates_for_invoice, reconcile
from reconciler.models import BankTransaction, InvoiceDocument
from reconciler.pdf_extractor import (
    extract_invoices_from_directories,
    extract_invoices_from_directory,
    extract_invoices_from_paths,
)
from reconciler.reporter import (
    build_transactions_table,
    print_console_report,
    render_markdown_report,
    write_markdown_report,
    write_xlsx_report,
)


class FakeToolCallingLLM(BaseChatModel):
    """Minimal fake BaseChatModel supporting bind_tools and structured/JSON fallback."""

    responses: list[AIMessage]
    _idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolCallingLLM":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Use JSON fallback in tests")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._idx < len(self.responses):
            msg = self.responses[self._idx]
            self._idx += 1
        else:
            msg = AIMessage(content="Reconciliation complete.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _make_text_pdf(path: Path, lines: list[str]) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12)
        y += 20
    doc.save(path)
    doc.close()


def _make_image_only_pdf(path: Path, text: str) -> None:
    src = pymupdf.open()
    src_page = src.new_page()
    y = 72
    for line in text.splitlines():
        src_page.insert_text((72, y), line, fontname="helv", fontsize=16)
        y += 26
    png_bytes = src_page.get_pixmap(dpi=200).tobytes("png")
    page_rect = src_page.rect
    src.close()

    doc = pymupdf.open()
    page = doc.new_page(width=page_rect.width, height=page_rect.height)
    page.insert_image(page.rect, stream=png_bytes)
    doc.save(path)
    doc.close()


def test_extract_bank_transactions_with_preamble_and_debit_credit(tmp_path: Path) -> None:
    excel_path = tmp_path / "statement.xlsx"
    rows = [
        ["Acme Bank Account Statement", None, None, None],
        ["Account: 123456", None, None, None],
        ["Posting Date", "Description", "Debit", "Credit"],
        ["2026-01-10", "ACH Payment Acme Cloud INV-1001", "$1,250.00", None],
        ["2026-01-12", "Wire Transfer Beta Supplies", "$700.00", None],
        ["2026-01-15", "Customer Deposit", None, "$5,000.00"],
        ["", "Total", "$1,950.00", "$5,000.00"],
    ]
    pd.DataFrame(rows).to_excel(excel_path, index=False, header=False)

    txns, warnings = extract_bank_transactions(excel_path, llm=None)

    assert warnings == []
    assert len(txns) == 3
    assert txns[0].transaction_id == "TXN-001"
    assert txns[0].transaction_date == date(2026, 1, 10)
    assert txns[0].amount == 1250.00
    assert txns[0].direction == "debit"
    assert txns[2].direction == "credit"
    assert txns[2].amount == 5000.00


def test_extract_invoices_text_and_scanned_fallback(tmp_path: Path) -> None:
    inv_dir = tmp_path / "invoices"
    inv_dir.mkdir()

    _make_text_pdf(
        inv_dir / "acme_1001.pdf",
        [
            "Acme Cloud Inc.",
            "Invoice Number: INV-1001",
            "Invoice Date: 2026-01-05",
            "Total Amount: $1,250.00",
        ],
    )
    _make_image_only_pdf(
        inv_dir / "scanned_2002.pdf",
        "Gamma Logistics\nInvoice # INV-2002\nInvoice Date: 2026-01-08\nTotal Due: $300.00",
    )

    # Fake LLM handles vision transcription (when Tesseract is absent) + structured JSON fallback
    responses = [
        # Text PDF structured JSON fallback
        AIMessage(
            content=(
                '{"invoice_number": "INV-1001", "vendor": "Acme Cloud Inc.", '
                '"invoice_date": "2026-01-05", "due_date": null, "total_amount": 1250.0, '
                '"currency": "USD", "notes": "Cloud hosting"}'
            )
        ),
    ]
    if shutil.which("tesseract") is None:
        responses.append(
            # Scanned PDF vision transcription
            AIMessage(
                content="Gamma Logistics\nInvoice Number: INV-2002\nInvoice Date: 2026-01-08\nTotal Amount: $300.00"
            )
        )
    responses.append(
        # Scanned PDF structured JSON fallback
        AIMessage(
            content=(
                '{"invoice_number": "INV-2002", "vendor": "Gamma Logistics", '
                '"invoice_date": "2026-01-08", "due_date": null, "total_amount": 300.0, '
                '"currency": "USD", "notes": "Freight"}'
            )
        )
    )
    fake_llm = FakeToolCallingLLM(responses=responses)

    invoices, _ = extract_invoices_from_directory(inv_dir, llm=fake_llm)

    assert len(invoices) == 2
    by_name = {i.filename: i for i in invoices}
    assert by_name["acme_1001.pdf"].extraction_method == "text"
    assert by_name["acme_1001.pdf"].total_amount == 1250.0
    assert by_name["scanned_2002.pdf"].extraction_method in {"ocr", "vision"}
    assert by_name["scanned_2002.pdf"].invoice_number == "INV-2002"
    assert by_name["scanned_2002.pdf"].total_amount == 300.0

    # When Tesseract is available, also verify raw OCR + heuristic parsing reads INV-2002 accurately
    if shutil.which("tesseract") is not None:
        heuristic_invoices, _ = extract_invoices_from_directory(inv_dir, llm=None)
        heuristic_by_name = {i.filename: i for i in heuristic_invoices}
        assert heuristic_by_name["scanned_2002.pdf"].extraction_method == "ocr"
        assert heuristic_by_name["scanned_2002.pdf"].invoice_number == "INV-2002"
        assert heuristic_by_name["scanned_2002.pdf"].total_amount == 300.0


def test_reconcile_one_to_one_many_to_one_and_unmatched() -> None:
    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 1, 10),
            description="ACH Acme Cloud INV-1001",
            amount=1250.00,
            raw_amount=-1250.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-002",
            transaction_date=date(2026, 1, 12),
            description="COBRANCA VIA VERDE",
            amount=3.90,
            raw_amount=-3.90,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-003",
            transaction_date=date(2026, 1, 15),
            description="COBRANCA VIA VERDE",
            amount=1.49,
            raw_amount=-1.49,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-004",
            transaction_date=date(2026, 1, 20),
            description="Unrecognized Coffee Shop",
            amount=18.50,
            raw_amount=-18.50,
            direction="debit",
            currency="EUR",
        ),
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-001",
            filename="acme_1001.pdf",
            file_path="/tmp/acme_1001.pdf",
            invoice_number="INV-1001",
            vendor="Acme Cloud",
            invoice_date=date(2026, 1, 5),
            total_amount=1250.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-002",
            filename="extrato_via_verde.pdf",
            file_path="/tmp/extrato_via_verde.pdf",
            invoice_number="VV-2026",
            vendor="VIA VERDE",
            invoice_date=date(2026, 1, 15),
            total_amount=5.39,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-003",
            filename="orphan_delta.pdf",
            file_path="/tmp/orphan_delta.pdf",
            invoice_number="D-999",
            vendor="Delta Consulting",
            invoice_date=date(2026, 1, 9),
            total_amount=999.00,
            currency="EUR",
        ),
    ]

    # Verify candidate generation finds 1-to-1 for INV-001 and many-to-one for INV-002
    cands_inv1 = generate_candidates_for_invoice(invoices[0], txns)
    assert any(c.match_type == "one_to_one" and c.transaction_ids == ["TXN-001"] for c in cands_inv1)

    cands_inv2 = generate_candidates_for_invoice(invoices[1], txns)
    assert any(
        c.match_type == "many_to_one" and set(c.transaction_ids) == {"TXN-002", "TXN-003"}
        for c in cands_inv2
    )

    # Exercise single-shot LLM adjudication with FakeToolCallingLLM
    fake_agent_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"decisions": ['
                    '{"invoice_id": "INV-001", "transaction_ids": ["TXN-001"], "confidence": "high", '
                    '"rationale": "Exact amount and invoice number INV-1001 match."}, '
                    '{"invoice_id": "INV-002", "transaction_ids": ["TXN-002", "TXN-003"], "confidence": "high", '
                    '"rationale": "Via Verde charges 3.90 + 1.49 sum to 5.39 EUR."}'
                    "]}"
                )
            ),
        ]
    )

    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=fake_agent_llm,
    )

    assert fake_agent_llm._idx == 1
    assert len(report.matches) == 2
    assert report.matches[0].match_type == "one_to_one"
    assert report.matches[1].match_type == "many_to_one"
    assert [t.transaction_id for t in report.matches[1].transactions] == ["TXN-002", "TXN-003"]
    assert [t.transaction_id for t in report.unmatched_transactions] == ["TXN-004"]
    assert [i.invoice_id for i in report.unmatched_invoices] == ["INV-003"]

    md = render_markdown_report(report)
    assert "- **Matched Transactions**: 3" in md
    assert "- **Matched Invoice Documents**: 2" in md
    assert "acme_1001.pdf" in md
    assert md.count("extrato_via_verde.pdf") == 2
    assert "Matched (many_to_one)" in md
    assert "Unrecognized Coffee Shop" in md
    assert "orphan_delta.pdf" in md


def test_many_to_one_direction_guard_same_day_fees_and_no_txn_reuse() -> None:
    fee_txns = [
        BankTransaction(
            transaction_id="TXN-1",
            transaction_date=date(2026, 10, 3),
            description="IMP SELO S/ COMISSAO",
            amount=0.01,
            raw_amount=-0.01,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-2",
            transaction_date=date(2026, 10, 3),
            description="COMISSAO SERVICO MOEDA ESTRANGEIRA",
            amount=0.23,
            raw_amount=-0.23,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-3",
            transaction_date=date(2026, 10, 3),
            description="IMP SELO S/ COMISSAO PROC",
            amount=0.02,
            raw_amount=-0.02,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-4",
            transaction_date=date(2026, 10, 3),
            description="COMISSAO PROC TRANSACAO",
            amount=0.42,
            raw_amount=-0.42,
            direction="debit",
            currency="EUR",
        ),
        # Mixed credit transaction should never be grouped with a debit
        BankTransaction(
            transaction_id="TXN-CREDIT",
            transaction_date=date(2026, 10, 3),
            description="REFUND",
            amount=0.42,
            raw_amount=0.42,
            direction="credit",
            currency="EUR",
        ),
    ]
    fee_inv = InvoiceDocument(
        invoice_id="INV-FEE",
        filename="fatura_novobanco_2026-10-03.pdf",
        file_path="/tmp/fatura_novobanco_2026-10-03.pdf",
        vendor="O Novo Banco, S.A.",
        invoice_date=date(2026, 10, 3),
        total_amount=0.68,
        currency="EUR",
    )

    cands = generate_candidates_for_invoice(fee_inv, fee_txns)
    assert any(
        c.match_type == "many_to_one" and set(c.transaction_ids) == {"TXN-1", "TXN-2", "TXN-3", "TXN-4"}
        for c in cands
    )
    assert all("TXN-CREDIT" not in c.transaction_ids for c in cands)

    # Attempting to reuse a transaction across two invoices in Stage 2 LLM must be rejected
    second_inv = InvoiceDocument(
        invoice_id="INV-DUP",
        filename="dup.pdf",
        file_path="/tmp/dup.pdf",
        vendor="Other",
        invoice_date=date(2026, 10, 3),
        total_amount=0.44,
        currency="EUR",
    )
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"decisions": ['
                    '{"invoice_id": "INV-FEE", "transaction_ids": ["TXN-1", "TXN-2", "TXN-3", "TXN-4"], '
                    '"confidence": "high", "rationale": "Bank fees sum to 0.68."}, '
                    '{"invoice_id": "INV-DUP", "transaction_ids": ["TXN-3", "TXN-4"], '
                    '"confidence": "high", "rationale": "Duplicate attempt."}'
                    "]}"
                )
            )
        ]
    )
    report = reconcile(
        transactions=fee_txns[:4],
        invoices=[fee_inv, second_inv],
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=fake_llm,
    )
    assert len(report.matches) == 1
    assert report.matches[0].invoice.invoice_id == "INV-FEE"
    assert report.matches[0].match_source == "llm"
    assert [i.invoice_id for i in report.unmatched_invoices] == ["INV-DUP"]


def test_cli_end_to_end_writes_markdown_report(tmp_path: Path, monkeypatch: Any) -> None:
    excel_path = tmp_path / "bank.xlsx"
    pd.DataFrame(
        [
            {"Date": "2026-01-10", "Description": "Acme Cloud INV-1001", "Amount": -1250.00},
            {"Date": "2026-01-18", "Description": "Bank Service Fee", "Amount": -25.00},
        ]
    ).to_excel(excel_path, index=False)

    inv_dir = tmp_path / "pdfs"
    inv_dir.mkdir()
    _make_text_pdf(
        inv_dir / "acme_1001.pdf",
        ["Acme Cloud", "Invoice Number: INV-1001", "Invoice Date: 2026-01-05", "Total Amount: $1,250.00"],
    )
    _make_text_pdf(
        inv_dir / "unused_999.pdf",
        ["Unused Vendor", "Invoice Number: INV-999", "Invoice Date: 2026-01-02", "Total Amount: $500.00"],
    )

    # Patch create_ollama_llm to return None so CLI runs purely offline with deterministic/heuristic fallback
    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: None)

    out_report = tmp_path / "out.md"
    runner = CliRunner()
    result = runner.invoke(app, [str(excel_path), str(inv_dir), "--output", str(out_report)])

    assert result.exit_code == 0, result.output
    assert out_report.exists()
    content = out_report.read_text(encoding="utf-8")
    assert "acme_1001.pdf" in content
    assert "Bank Service Fee" in content
    assert "unused_999.pdf" in content


def test_portuguese_excel_and_invoice_heuristics(tmp_path: Path) -> None:
    excel_path = tmp_path / "extrato.xlsx"
    rows = [
        ["ConsultaSaldosMovimentos", None, None, None],
        ["Data Mov.", "Descrição", "Montante", "Moeda"],
        ["14-10-2026", "COMPRA VIA VERDE", "-19,00", "EUR"],
        ["21-10-2026", "PARQUE AMBI2026/30123", "-1.250,50", "EUR"],
        ["", "Saldo Final", "500,00", "EUR"],
    ]
    pd.DataFrame(rows).to_excel(excel_path, index=False, header=False)

    txns, warnings = extract_bank_transactions(excel_path, llm=None)
    assert warnings == []
    assert len(txns) == 2
    assert txns[0].amount == 19.00
    assert txns[0].currency == "EUR"
    assert txns[0].direction == "debit"
    assert txns[1].amount == 1250.50

    inv_dir = tmp_path / "faturas"
    inv_dir.mkdir()
    _make_text_pdf(
        inv_dir / "fatura_parque.pdf",
        [
            "AMBI PARQUE LDA",
            "Fatura-Recibo Nº: FR AMBI2026/30123",
            "Data de Emissão: 2026-10-21",
            "Total a Pagar: 1.250,50 EUR",
        ],
    )
    invoices, _ = extract_invoices_from_directory(inv_dir, llm=None)
    assert len(invoices) == 1
    assert invoices[0].vendor == "AMBI PARQUE LDA"
    assert invoices[0].total_amount == 1250.50
    assert invoices[0].currency == "EUR"


def test_ensure_ollama_running_auto_starts_local(monkeypatch: Any) -> None:
    from reconciler.llm import ensure_ollama_running, is_local_url

    assert is_local_url("http://localhost:11434")
    assert is_local_url("http://127.0.0.1:11434")
    assert not is_local_url("http://ollama.internal:11434")

    calls = {"count": 0}

    def fake_check(base_url: str, model: str) -> tuple[bool, str | None]:
        calls["count"] += 1
        if calls["count"] == 1:
            return False, "not running"
        return True, None

    class FakeProc:
        returncode = None

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            pass

    monkeypatch.setattr("reconciler.llm.check_ollama_connection", fake_check)
    monkeypatch.setattr("reconciler.llm.shutil.which", lambda name: "/usr/local/bin/ollama")
    monkeypatch.setattr("reconciler.llm.subprocess.Popen", lambda *a, **kw: FakeProc())

    ok, proc, msg = ensure_ollama_running("http://localhost:11434", "bonsai-2", auto_start=True)
    assert ok is True
    assert proc is not None
    assert msg is None


def test_extract_invoice_cli_heuristic_table(tmp_path: Path, monkeypatch: Any) -> None:
    pdf_path = tmp_path / "fatura_parque.pdf"
    _make_text_pdf(
        pdf_path,
        [
            "AMBI PARQUE LDA",
            "Fatura-Recibo Nº: FR AMBI2026/30123",
            "Data de Emissão: 2026-10-21",
            "Total a Pagar: 1.250,50 EUR",
        ],
    )

    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: None)

    runner = CliRunner()
    result = runner.invoke(extract_invoice_app, [str(pdf_path)])

    assert result.exit_code == 0, result.output
    assert "Description" in result.output
    assert "Amount" in result.output
    assert "Date" in result.output
    assert "AMBI PARQUE LDA" in result.output
    assert "1,250.50 EUR" in result.output
    assert "2026-10-21" in result.output


def test_extract_invoice_cli_with_llm(tmp_path: Path, monkeypatch: Any) -> None:
    pdf_path = tmp_path / "acme_1001.pdf"
    _make_text_pdf(
        pdf_path,
        [
            "Acme Cloud Inc.",
            "Invoice Number: INV-1001",
            "Invoice Date: 2026-01-05",
            "Total Amount: $1,250.00",
        ],
    )

    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"invoice_number": "INV-1001", "vendor": "Acme Cloud Inc.", '
                    '"invoice_date": "2026-01-05", "due_date": null, "total_amount": 1250.0, '
                    '"currency": "USD", "notes": "Cloud hosting"}'
                )
            )
        ]
    )
    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: fake_llm)
    monkeypatch.setattr("reconciler.cli.ensure_ollama_running", lambda **kwargs: (True, None, None))

    runner = CliRunner()
    result = runner.invoke(extract_invoice_app, [str(pdf_path)])

    assert result.exit_code == 0, result.output
    assert "Acme Cloud Inc." in result.output
    assert "INV-1001" in result.output
    assert "Cloud hosting" in result.output
    assert "1,250.00 USD" in result.output
    assert "2026-01-05" in result.output


def test_extract_invoice_table_handles_missing_fields() -> None:
    from reconciler.reporter import build_invoice_table, format_invoice_description

    inv = InvoiceDocument(
        invoice_id="INV-001",
        filename="empty.pdf",
        file_path="/tmp/empty.pdf",
    )
    assert format_invoice_description(inv) == "empty.pdf"
    table = build_invoice_table(inv)
    assert [col.header for col in table.columns] == ["Description", "Amount", "Date"]


def test_extract_statement_cli_heuristic_table(tmp_path: Path, monkeypatch: Any) -> None:
    excel_path = tmp_path / "statement.xlsx"
    rows = [
        ["Bank Statement", None, None, None, None],
        ["Posting Date", "Description", "Debit", "Credit", "Reference"],
        ["2026-01-10", "ACH Payment Acme Cloud", "$1,250.00", None, "REF-1001"],
        ["2026-01-15", "Customer Deposit", None, "$5,000.00", None],
        ["", "Total", "$1,250.00", "$5,000.00", None],
    ]
    pd.DataFrame(rows).to_excel(excel_path, index=False, header=False)

    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: None)

    runner = CliRunner()
    result = runner.invoke(extract_statement_app, [str(excel_path)], env={"COLUMNS": "120"})

    assert result.exit_code == 0, result.output
    assert "Txn ID" in result.output
    assert "Description" in result.output
    assert "Amount" in result.output
    assert "Direction" in result.output
    assert "Reference" in result.output
    assert "TXN-001" in result.output
    assert "ACH Payment Acme Cloud" in result.output
    assert "1,250.00" in result.output
    assert "USD" not in result.output
    assert "None" not in result.output
    assert "REF-1001" in result.output
    assert "TXN-002" in result.output
    assert "5,000.00" in result.output


def test_extract_statement_default_currency_option(tmp_path: Path, monkeypatch: Any) -> None:
    excel_path = tmp_path / "statement.xlsx"
    rows = [
        ["Posting Date", "Description", "Debit", "Credit"],
        ["2026-01-10", "ACH Payment Acme Cloud", "1,250.00", None],
        ["2026-01-15", "Customer Deposit", None, "5,000.00"],
    ]
    pd.DataFrame(rows).to_excel(excel_path, index=False, header=False)

    # Without fallback, currency remains None
    txns_no_ccy, _ = extract_bank_transactions(excel_path, llm=None)
    assert all(t.currency is None for t in txns_no_ccy)

    # With fallback, currency is normalized to uppercase
    txns_eur, _ = extract_bank_transactions(excel_path, llm=None, default_currency="eur")
    assert all(t.currency == "EUR" for t in txns_eur)

    # Explicit currency column overrides fallback
    excel_with_ccy = tmp_path / "statement_with_ccy.xlsx"
    pd.DataFrame(
        [
            {"Date": "2026-01-10", "Description": "GBP Wire", "Amount": -100.00, "Currency": "gbp"},
            {"Date": "2026-01-11", "Description": "Fallback Row", "Amount": -50.00, "Currency": None},
        ]
    ).to_excel(excel_with_ccy, index=False)
    txns_mixed, _ = extract_bank_transactions(excel_with_ccy, llm=None, default_currency="eur")
    assert txns_mixed[0].currency == "GBP"
    assert txns_mixed[1].currency == "EUR"

    # CLI option on extract-statement
    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: None)
    runner = CliRunner()
    result = runner.invoke(
        extract_statement_app,
        [str(excel_path), "--default-currency", "eur"],
        env={"COLUMNS": "120"},
    )
    assert result.exit_code == 0, result.output
    assert "1,250.00 EUR" in result.output
    assert "5,000.00 EUR" in result.output

    # CLI option on reconcile
    inv_dir = tmp_path / "pdfs"
    inv_dir.mkdir()
    _make_text_pdf(inv_dir / "inv.pdf", ["Acme Cloud", "Total: 1,250.00 EUR"])
    out_report = tmp_path / "report.md"
    rec_result = runner.invoke(
        app,
        [str(excel_path), str(inv_dir), "--default-currency", "EUR", "--output", str(out_report)],
    )
    assert rec_result.exit_code == 0, rec_result.output
    content = out_report.read_text(encoding="utf-8")
    assert "1,250.00 EUR" in content
    assert "5,000.00 EUR" in content


def test_extract_statement_cli_with_llm(tmp_path: Path, monkeypatch: Any) -> None:
    excel_path = tmp_path / "custom_headers.xlsx"
    pd.DataFrame(
        [
            {"ColA": "2026-10-14", "ColB": "COMPRA VIA VERDE", "ColC": "-19,00", "ColD": "VV-42"},
        ]
    ).to_excel(excel_path, index=False)

    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"date_col": "ColA", "description_col": "ColB", "amount_col": "ColC", '
                    '"debit_col": null, "credit_col": null, "reference_col": "ColD", '
                    '"currency_col": null, "default_currency": "EUR"}'
                )
            )
        ]
    )
    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: fake_llm)
    monkeypatch.setattr("reconciler.cli.ensure_ollama_running", lambda **kwargs: (True, None, None))

    runner = CliRunner()
    result = runner.invoke(extract_statement_app, [str(excel_path)], env={"COLUMNS": "120"})

    assert result.exit_code == 0, result.output
    assert fake_llm._idx == 1
    assert "COMPRA VIA VERDE" in result.output
    assert "19.00 EUR" in result.output
    assert "2026-10-14" in result.output
    assert "VV-42" in result.output


def test_build_transactions_table_handles_missing_fields() -> None:
    from reconciler.reporter import build_transactions_table

    txn = BankTransaction(
        transaction_id="TXN-001",
        description="Unknown item",
        amount=42.5,
        raw_amount=-42.5,
        direction="debit",
    )
    table = build_transactions_table([txn], source_name="empty.xlsx")
    assert [col.header for col in table.columns] == [
        "Txn ID",
        "Date",
        "Description",
        "Amount",
        "Direction",
        "Reference",
    ]
    assert table.row_count == 1


def test_extract_bank_transactions_data_valor_with_debit_credit(tmp_path: Path) -> None:
    excel_path = tmp_path / "extrato_pt.xlsx"
    rows = [
        ["Conta:", "000123", None, None, None],
        ["Data Operação", "Data Valor", "Descrição", "Débito", "Crédito"],
        ["2026-10-27", "2026-10-27", "COBRANCA VIA VERDE", 3.90, "-"],
        ["2026-10-08", "2026-10-08", "TRF CRED SEPA+", "-", 7750.00],
    ]
    pd.DataFrame(rows).to_excel(excel_path, index=False, header=False)

    # Heuristic path must not bind 'Data Valor' as amount_col
    txns, warnings = extract_bank_transactions(excel_path, llm=None)
    assert warnings == []
    assert len(txns) == 2
    assert txns[0].transaction_date == date(2026, 10, 27)
    assert txns[0].amount == 3.90
    assert txns[0].direction == "debit"
    assert txns[1].amount == 7750.00
    assert txns[1].direction == "credit"

    # LLM path returning amount_col=null must not overwrite with heuristic amount_col
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"date_col": "Data Operação", "description_col": "Descrição", "amount_col": null, '
                    '"debit_col": "Débito", "credit_col": "Crédito", "reference_col": null, '
                    '"currency_col": null, "default_currency": "EUR"}'
                )
            )
        ]
    )
    llm_txns, llm_warnings = extract_bank_transactions(excel_path, llm=fake_llm)
    assert llm_warnings == []
    assert len(llm_txns) == 2
    assert llm_txns[0].currency == "EUR"
    assert llm_txns[0].amount == 3.90
    assert llm_txns[1].amount == 7750.00


def test_create_ollama_llm_disables_reasoning_and_bounds_context() -> None:
    from reconciler.llm import create_ollama_llm

    llm = create_ollama_llm(model="bonsai-2", base_url="http://localhost:11434")
    assert llm.reasoning is False
    assert llm.num_ctx == 4096


def test_invoke_structured_recovers_from_raw_without_second_call() -> None:
    from pydantic import BaseModel

    from reconciler.llm import invoke_structured

    class SampleSchema(BaseModel):
        value: int

    class RawFallbackLLM(BaseChatModel):
        structured_calls: int = 0
        raw_calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "raw-fallback"

        def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
            parent = self

            class _Runner:
                def invoke(self, messages: Any) -> dict[str, Any]:
                    parent.structured_calls += 1
                    return {
                        "raw": AIMessage(content='Here is the JSON:\n```json\n{"value": 42}\n```'),
                        "parsed": None,
                        "parsing_error": ValueError("strict parse failed"),
                    }

            return _Runner()

        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.raw_calls += 1
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='{"value": 0}'))])

    llm = RawFallbackLLM()
    result = invoke_structured(llm, SampleSchema, "sys", "user")
    assert result.value == 42
    assert llm.structured_calls == 1
    assert llm.raw_calls == 0


def test_prepare_invoice_text_preserves_head_and_tail() -> None:
    from reconciler.pdf_extractor import _prepare_invoice_text

    middle = "\n".join(f"Line item {i}   description    10.00" for i in range(200))
    long_text = f"ACME CORP\nInvoice #123\n\n\n{middle}\n\nTotal Due: 1,999.00 EUR"
    compacted = _prepare_invoice_text(long_text, max_chars=500)

    assert len(compacted) <= 500
    assert "ACME CORP" in compacted
    assert "Total Due: 1,999.00 EUR" in compacted
    assert "\n...\n" in compacted


def test_extract_invoices_logs_each_file(tmp_path: Path, caplog: Any) -> None:
    import logging

    inv_dir = tmp_path / "invoices"
    inv_dir.mkdir()
    _make_text_pdf(inv_dir / "alpha.pdf", ["Alpha Corp", "Total: $10.00"])
    _make_text_pdf(inv_dir / "beta.pdf", ["Beta Corp", "Total: $20.00"])

    seen: list[tuple[str, int, int]] = []
    with caplog.at_level(logging.INFO, logger="reconciler.pdf_extractor"):
        extract_invoices_from_directory(
            inv_dir,
            llm=None,
            on_file=lambda path, idx, total: seen.append((path.name, idx, total)),
        )

    assert seen == [("alpha.pdf", 1, 2), ("beta.pdf", 2, 2)]
    messages = [record.getMessage() for record in caplog.records]
    assert any("alpha.pdf" in msg for msg in messages)
    assert any("beta.pdf" in msg for msg in messages)


def test_cli_logs_each_extracted_pdf_file(tmp_path: Path, monkeypatch: Any) -> None:
    excel_path = tmp_path / "bank.xlsx"
    pd.DataFrame([{"Date": "2026-01-10", "Description": "Acme", "Amount": -100.00}]).to_excel(
        excel_path, index=False
    )

    inv_dir = tmp_path / "pdfs"
    inv_dir.mkdir()
    pdf_a = inv_dir / "first_invoice.pdf"
    pdf_b = inv_dir / "second_invoice.pdf"
    _make_text_pdf(pdf_a, ["Acme", "Total: $100.00"])
    _make_text_pdf(pdf_b, ["Other", "Total: $50.00"])

    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: None)
    runner = CliRunner()

    rec_result = runner.invoke(app, [str(excel_path), str(inv_dir), "--output", str(tmp_path / "out.md")])
    assert rec_result.exit_code == 0, rec_result.output
    assert "(1/2) Extracting first_invoice.pdf..." in rec_result.output
    assert "(2/2) Extracting second_invoice.pdf..." in rec_result.output

    single_result = runner.invoke(extract_invoice_app, [str(pdf_a)])
    assert single_result.exit_code == 0, single_result.output
    assert "Extracting PDF invoice first_invoice.pdf..." in single_result.output


def test_extract_fx_from_description_pt_and_en() -> None:
    from reconciler.excel_extractor import extract_fx_from_description

    rate, orig_amt, orig_ccy = extract_fx_from_description(
        "GITHUB, INC 19,00 USD CARTAO ****298* CAMBIO  0,8831578",
        statement_currency="EUR",
    )
    assert rate == pytest.approx(0.8831578)
    assert orig_amt == 19.00
    assert orig_ccy == "USD"

    rate_en, orig_amt_en, orig_ccy_en = extract_fx_from_description(
        "ACME CLOUD USD 100.00 FX RATE: 0.9250",
        statement_currency="EUR",
    )
    assert rate_en == pytest.approx(0.925)
    assert orig_amt_en == 100.00
    assert orig_ccy_en == "USD"

    assert extract_fx_from_description(
        "GOOGLE CLOUD Z2LDJ3   1,42 EUR CARTAO ****298*",
        statement_currency="EUR",
    ) == (None, None, None)

    assert extract_fx_from_description(
        "WIRE TRANSFER EXCHANGE RATE 1.1323",
        statement_currency="EUR",
    ) == (pytest.approx(1.1323), None, None)


def test_cross_currency_matching_with_exchange_rate() -> None:
    github_txn = BankTransaction(
        transaction_id="TXN-019",
        transaction_date=date(2026, 10, 3),
        description="GITHUB, INC 19,00 USD CARTAO ****298* CAMBIO  0,8831578",
        amount=16.78,
        raw_amount=-16.78,
        direction="debit",
        currency="EUR",
        exchange_rate=0.8831578,
        original_amount=19.00,
        original_currency="USD",
    )
    github_inv = InvoiceDocument(
        invoice_id="INV-003",
        filename="fatura_github_2026-10.pdf",
        file_path="/tmp/fatura_github_2026-10.pdf",
        invoice_number="INV164122025",
        vendor="GitHub, Inc.",
        invoice_date=date(2026, 10, 31),
        total_amount=19.00,
        currency="USD",
    )

    cands = generate_candidates_for_invoice(github_inv, [github_txn])
    assert len(cands) == 1
    assert cands[0].transaction_ids == ["TXN-019"]
    assert cands[0].total_transaction_amount == 19.00
    assert cands[0].amount_diff == 0.0
    assert "0.883158" in cands[0].reason or "0.8831578" in cands[0].reason

    # Inverse rate convention (USD per EUR: 16.78 * 1.1323 = 19.00 USD)
    inverse_txn = github_txn.model_copy(update={"exchange_rate": 1.1323})
    inv_cands = generate_candidates_for_invoice(github_inv, [inverse_txn])
    assert len(inv_cands) == 1
    assert inv_cands[0].total_transaction_amount == 19.00
    assert inv_cands[0].amount_diff == 0.0

    # Many-to-one foreign currency transactions summing to 19.00 USD
    split_txns = [
        BankTransaction(
            transaction_id="TXN-A",
            transaction_date=date(2026, 10, 3),
            description="GITHUB, INC 10,00 USD CAMBIO 0,8831578",
            amount=8.83,
            raw_amount=-8.83,
            direction="debit",
            currency="EUR",
            exchange_rate=0.8831578,
            original_amount=10.00,
            original_currency="USD",
        ),
        BankTransaction(
            transaction_id="TXN-B",
            transaction_date=date(2026, 10, 4),
            description="GITHUB, INC 9,00 USD CAMBIO 0,8831578",
            amount=7.95,
            raw_amount=-7.95,
            direction="debit",
            currency="EUR",
            exchange_rate=0.8831578,
            original_amount=9.00,
            original_currency="USD",
        ),
    ]
    many_cands = generate_candidates_for_invoice(github_inv, split_txns)
    assert any(
        c.match_type == "many_to_one" and set(c.transaction_ids) == {"TXN-A", "TXN-B"}
        for c in many_cands
    )

    # Without an exchange rate, mismatched known currencies must not match raw amounts
    no_fx_txn = BankTransaction(
        transaction_id="TXN-020",
        transaction_date=date(2026, 10, 3),
        description="GITHUB, INC",
        amount=19.00,
        raw_amount=-19.00,
        direction="debit",
        currency="EUR",
    )
    assert generate_candidates_for_invoice(github_inv, [no_fx_txn]) == []


def test_extract_statement_populates_fx_and_renders_fx_column(tmp_path: Path) -> None:
    excel_path = tmp_path / "fx_statement.xlsx"
    pd.DataFrame(
        [
            {
                "Data": "2026-10-03",
                "Descrição": "GITHUB, INC 19,00 USD CARTAO ****298* CAMBIO  0,8831578",
                "Montante": -16.78,
            }
        ]
    ).to_excel(excel_path, index=False)

    txns, warnings = extract_bank_transactions(excel_path, llm=None, default_currency="EUR")
    assert warnings == []
    assert len(txns) == 1
    assert txns[0].exchange_rate == pytest.approx(0.8831578)
    assert txns[0].original_amount == 19.00
    assert txns[0].original_currency == "USD"

    table = build_transactions_table(txns, source_name="fx_statement.xlsx")
    assert any(col.header == "FX Rate" for col in table.columns)


def test_extract_bank_transactions_rejects_xls(tmp_path: Path) -> None:
    xls_path = tmp_path / "legacy.xls"
    xls_path.write_bytes(b"fake xls content")

    with pytest.raises(ValueError, match=r"only \.xlsx files are supported"):
        extract_bank_transactions(xls_path, llm=None)


def test_cli_rejects_removed_model_and_verbose_options(tmp_path: Path) -> None:
    excel_path = tmp_path / "bank.xlsx"
    pd.DataFrame([{"Date": "2026-01-10", "Description": "Acme", "Amount": -100.00}]).to_excel(
        excel_path, index=False
    )
    inv_dir = tmp_path / "pdfs"
    inv_dir.mkdir()
    pdf_path = inv_dir / "inv.pdf"
    _make_text_pdf(pdf_path, ["Acme", "Total: $100.00"])

    runner = CliRunner()
    assert runner.invoke(app, [str(excel_path), str(inv_dir), "--verbose"]).exit_code != 0
    assert runner.invoke(app, [str(excel_path), str(inv_dir), "--model", "llama3"]).exit_code != 0
    assert runner.invoke(extract_invoice_app, [str(pdf_path), "--model", "llama3"]).exit_code != 0
    assert runner.invoke(extract_statement_app, [str(excel_path), "--model", "llama3"]).exit_code != 0


def test_exact_amount_matches_without_vendor_token_overlap() -> None:
    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 10, 14),
            description="PAG SERVICOS ENT 21312",
            amount=84.50,
            raw_amount=-84.50,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-002",
            transaction_date=date(2026, 10, 3),
            description="IMP SELO S/ COMISSAO",
            amount=0.01,
            raw_amount=-0.01,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-003",
            transaction_date=date(2026, 10, 3),
            description="COMISSAO SERVICO MOEDA ESTRANGEIRA",
            amount=0.23,
            raw_amount=-0.23,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-004",
            transaction_date=date(2026, 10, 3),
            description="IMP SELO S/ COMISSAO PROC",
            amount=0.02,
            raw_amount=-0.02,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-005",
            transaction_date=date(2026, 10, 3),
            description="COMISSAO PROC TRANSACAO",
            amount=0.42,
            raw_amount=-0.42,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-006",
            transaction_date=date(2026, 10, 20),
            description="COMPRA CARTAO 9999",
            amount=50.00,
            raw_amount=-50.00,
            direction="debit",
            currency="EUR",
        ),
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-001",
            filename="fatura_energia_2026-10.pdf",
            file_path="/tmp/fatura_energia_2026-10.pdf",
            vendor="Energia Comercializadora SA",
            invoice_date=date(2026, 10, 10),
            total_amount=84.50,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-002",
            filename="fatura_banco_2026-10-03.pdf",
            file_path="/tmp/fatura_banco_2026-10-03.pdf",
            vendor="O Novo Banco, S.A.",
            invoice_date=date(2026, 10, 3),
            total_amount=0.68,
            currency="EUR",
        ),
        # Two competing invoices with identical amount and no text overlap should stay unmatched
        InvoiceDocument(
            invoice_id="INV-003",
            filename="fatura_a.pdf",
            file_path="/tmp/fatura_a.pdf",
            vendor="Vendor Alpha",
            invoice_date=date(2026, 10, 19),
            total_amount=50.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-004",
            filename="fatura_b.pdf",
            file_path="/tmp/fatura_b.pdf",
            vendor="Vendor Beta",
            invoice_date=date(2026, 10, 19),
            total_amount=50.00,
            currency="EUR",
        ),
    ]

    # Simulate an overly conservative LLM that returns no decisions
    conservative_llm = FakeToolCallingLLM(responses=[AIMessage(content='{"decisions": []}')])
    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=conservative_llm,
    )

    matched_by_inv = {m.invoice.invoice_id: [t.transaction_id for t in m.transactions] for m in report.matches}
    assert matched_by_inv["INV-001"] == ["TXN-001"]
    assert "INV-002" not in matched_by_inv
    assert "INV-003" not in matched_by_inv
    assert "INV-004" not in matched_by_inv
    assert any("INV-003" in w and "ambiguous" in w for w in report.warnings)


def test_invoice_currency_none_and_eur_guard_against_usd_default(tmp_path: Path) -> None:
    from reconciler.pdf_extractor import _heuristic_invoice_parse

    assert _heuristic_invoice_parse("Fornecedor\nTotal: 99,00 €").currency == "EUR"
    assert _heuristic_invoice_parse("Fornecedor\nTotal: 99,00").currency is None

    inv_dir = tmp_path / "invoices"
    inv_dir.mkdir()
    _make_text_pdf(
        inv_dir / "no_currency.pdf",
        ["Loja Local Lda", "Data: 14-10-2026", "Total a Pagar: 42,00"],
    )
    _make_text_pdf(
        inv_dir / "euro_invoice.pdf",
        ["Fornecedor Europeu", "Data: 15-10-2026", "Total a Pagar: 99,00 EUR"],
    )

    # Heuristic path leaves currency=None when no currency symbol is present
    heuristic_invs, _ = extract_invoices_from_directory(inv_dir, llm=None)
    by_name = {i.filename: i for i in heuristic_invs}
    assert by_name["no_currency.pdf"].currency is None
    assert by_name["euro_invoice.pdf"].currency == "EUR"

    # Even if an LLM falsely returns "USD" for a €-only invoice, EUR text evidence wins
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"invoice_number": null, "vendor": "Fornecedor Europeu", '
                    '"invoice_date": "2026-10-15", "due_date": null, "total_amount": 99.0, '
                    '"currency": "USD", "notes": null}'
                )
            ),
            AIMessage(
                content=(
                    '{"invoice_number": null, "vendor": "Loja Local Lda", '
                    '"invoice_date": "2026-10-14", "due_date": null, "total_amount": 42.0, '
                    '"currency": null, "notes": null}'
                )
            ),
        ]
    )
    llm_invs, _ = extract_invoices_from_directory(inv_dir, llm=fake_llm)
    llm_by_name = {i.filename: i for i in llm_invs}
    assert llm_by_name["euro_invoice.pdf"].currency == "EUR"
    assert llm_by_name["no_currency.pdf"].currency is None

    # Invoice with currency=None is marked unreadable and excluded from matching; EUR invoice matches cleanly
    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 10, 14),
            description="COMPRA LOJA LOCAL",
            amount=42.00,
            raw_amount=-42.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-002",
            transaction_date=date(2026, 10, 15),
            description="COMPRA FORNECEDOR",
            amount=99.00,
            raw_amount=-99.00,
            direction="debit",
            currency="EUR",
        ),
    ]
    report = reconcile(
        transactions=txns,
        invoices=llm_invs,
        bank_statement_path="statement.xlsx",
        invoices_dir=str(inv_dir),
        model_name="bonsai-2",
        llm=None,
    )
    assert len(report.matches) == 1
    assert report.matches[0].invoice.filename == "euro_invoice.pdf"
    assert len(report.unmatched_invoices) == 1
    assert report.unmatched_invoices[0].filename == "no_currency.pdf"
    assert report.unmatched_invoices[0].unreadable is True
    assert report.unmatched_invoices[0].unreadable_reasons == ["missing currency"]

    # Explicit USD vs EUR mismatch without FX emits a clear diagnostic warning
    usd_inv = InvoiceDocument(
        invoice_id="INV-USD",
        filename="usd_only.pdf",
        file_path="/tmp/usd_only.pdf",
        vendor="US Vendor",
        invoice_date=date(2026, 10, 14),
        total_amount=42.00,
        currency="USD",
    )
    mismatch_report = reconcile(
        transactions=txns[:1],
        invoices=[usd_inv],
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=None,
    )
    assert mismatch_report.matches == []
    assert any("currency mismatch" in w for w in mismatch_report.warnings)


def test_european_date_parsing_and_billing_cycle_date_scoring() -> None:
    from reconciler.llm import parse_flexible_date
    from reconciler.matcher import _date_score

    assert parse_flexible_date("03/10/2026") == date(2026, 10, 3)
    assert parse_flexible_date("09-10-2026") == date(2026, 10, 9)
    assert parse_flexible_date("14.10.2026") == date(2026, 10, 14)

    txn = BankTransaction(
        transaction_id="TXN-001",
        transaction_date=date(2026, 10, 3),
        description="DEBITO DIRETO",
        amount=19.00,
        raw_amount=-19.00,
        direction="debit",
        currency="EUR",
    )
    eom_inv = InvoiceDocument(
        invoice_id="INV-001",
        filename="monthly_statement.pdf",
        file_path="/tmp/monthly_statement.pdf",
        vendor="Cloud Provider",
        invoice_date=date(2026, 10, 31),
        total_amount=19.00,
        currency="EUR",
    )
    assert _date_score([txn], eom_inv, date_window_days=14) >= 0.65

    report = reconcile(
        transactions=[txn],
        invoices=[eom_inv],
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=None,
    )
    assert len(report.matches) == 1
    assert report.matches[0].transactions[0].transaction_id == "TXN-001"


def test_accent_normalized_tokenization_and_exact_amount_priority() -> None:
    from reconciler.matcher import _text_similarity

    inv = InvoiceDocument(
        invoice_id="INV-001",
        filename="fatura_saude_2026-10.pdf",
        file_path="/tmp/fatura_saude_2026-10.pdf",
        vendor="Tranquilidade Saúde, S.A.",
        invoice_date=date(2026, 10, 10),
        total_amount=100.00,
        currency="EUR",
    )
    exact_no_text = BankTransaction(
        transaction_id="TXN-EXACT",
        transaction_date=date(2026, 10, 12),
        description="PAG SERVICOS ENT 11111",
        amount=100.00,
        raw_amount=-100.00,
        direction="debit",
        currency="EUR",
    )
    approx_with_text = BankTransaction(
        transaction_id="TXN-APPROX",
        transaction_date=date(2026, 10, 12),
        description="TRANQUILIDADE SAUDE 2026",
        amount=101.50,
        raw_amount=-101.50,
        direction="debit",
        currency="EUR",
    )

    assert _text_similarity([approx_with_text], inv) > 0.5
    cands = generate_candidates_for_invoice(inv, [approx_with_text, exact_no_text])
    assert cands[0].transaction_ids == ["TXN-EXACT"]
    assert cands[0].amount_diff == 0.0


def test_batched_llm_adjudication_for_many_invoices() -> None:
    # Each invoice is a 2-transaction many-to-one match so all 6 reach Stage 2 LLM batching
    txns: list[BankTransaction] = []
    for i in range(1, 7):
        part_a = round(100.0 * i + 0.30, 2)
        part_b = round(100.0 * i + 0.70, 2)
        txns.append(
            BankTransaction(
                transaction_id=f"TXN-{i:03d}A",
                transaction_date=date(2026, 10, i),
                description=f"VENDOR {i}",
                amount=part_a,
                raw_amount=-part_a,
                direction="debit",
                currency="EUR",
            )
        )
        txns.append(
            BankTransaction(
                transaction_id=f"TXN-{i:03d}B",
                transaction_date=date(2026, 10, i),
                description=f"VENDOR {i}",
                amount=part_b,
                raw_amount=-part_b,
                direction="debit",
                currency="EUR",
            )
        )
    invoices = [
        InvoiceDocument(
            invoice_id=f"INV-{i:03d}",
            filename=f"inv_{i}.pdf",
            file_path=f"/tmp/inv_{i}.pdf",
            vendor=f"Vendor {i}",
            invoice_date=date(2026, 10, i),
            total_amount=round(200.0 * i + 1.00, 2),
            currency="EUR",
        )
        for i in range(1, 7)
    ]

    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"decisions": ['
                    '{"invoice_id": "INV-001", "transaction_ids": ["TXN-001A", "TXN-001B"], "confidence": "high", "rationale": "m1"},'
                    '{"invoice_id": "INV-002", "transaction_ids": ["TXN-002A", "TXN-002B"], "confidence": "high", "rationale": "m2"},'
                    '{"invoice_id": "INV-003", "transaction_ids": ["TXN-003A", "TXN-003B"], "confidence": "high", "rationale": "m3"},'
                    '{"invoice_id": "INV-004", "transaction_ids": ["TXN-004A", "TXN-004B"], "confidence": "high", "rationale": "m4"}'
                    "]}"
                )
            ),
            AIMessage(
                content=(
                    '{"decisions": ['
                    '{"invoice_id": "INV-005", "transaction_ids": ["TXN-005A", "TXN-005B"], "confidence": "high", "rationale": "m5"},'
                    '{"invoice_id": "INV-006", "transaction_ids": ["TXN-006A", "TXN-006B"], "confidence": "high", "rationale": "m6"}'
                    "]}"
                )
            ),
        ]
    )
    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=fake_llm,
    )
    assert fake_llm._idx == 2
    assert len(report.matches) == 6
    assert all(m.match_source == "llm" for m in report.matches)
    assert report.unmatched_invoices == []


def test_extract_invoices_from_multiple_directories_dedup_and_empty(tmp_path: Path) -> None:
    dir_a = tmp_path / "dir_a"
    sub_a = dir_a / "nested"
    dir_b = tmp_path / "dir_b"
    empty_dir = tmp_path / "empty_dir"
    sub_a.mkdir(parents=True)
    dir_b.mkdir()
    empty_dir.mkdir()

    _make_text_pdf(
        dir_a / "acme.pdf",
        ["Acme Cloud Inc.", "Invoice Number: INV-101", "Invoice Date: 2026-01-05", "Total Amount: $100.00"],
    )
    _make_text_pdf(
        sub_a / "nested_inv.pdf",
        ["Nested Vendor", "Invoice Number: INV-102", "Invoice Date: 2026-01-06", "Total Amount: $200.00"],
    )
    _make_text_pdf(
        dir_b / "beta.pdf",
        ["Beta Supplies", "Invoice Number: INV-103", "Invoice Date: 2026-01-07", "Total Amount: $300.00"],
    )

    # Deduplicates repeated and nested directories; empty directory emits no warning when others have PDFs
    invoices, warnings = extract_invoices_from_directories([dir_a, sub_a, dir_a, dir_b, empty_dir], llm=None)
    assert warnings == []
    assert [inv.invoice_id for inv in invoices] == ["INV-001", "INV-002", "INV-003"]
    assert {inv.filename for inv in invoices} == {"acme.pdf", "nested_inv.pdf", "beta.pdf"}

    # All-empty directories emit a single warning
    empty_dir_2 = tmp_path / "empty_dir_2"
    empty_dir_2.mkdir()
    empty_invs, empty_warnings = extract_invoices_from_directories([empty_dir, empty_dir_2], llm=None)
    assert empty_invs == []
    assert len(empty_warnings) == 1
    assert "No PDF files found in directories" in empty_warnings[0]

    with pytest.raises(FileNotFoundError):
        extract_invoices_from_directories([dir_a, tmp_path / "does_not_exist"], llm=None)

    with pytest.raises(ValueError):
        extract_invoices_from_directories([], llm=None)


def test_report_multiple_directories_and_filename_collision_disambiguation() -> None:
    from rich.console import Console

    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 2, 10),
            description="ACME PAYMENT",
            amount=100.00,
            raw_amount=-100.00,
            direction="debit",
            currency="USD",
        ),
        BankTransaction(
            transaction_id="TXN-002",
            transaction_date=date(2026, 2, 12),
            description="UNIQUE VENDOR",
            amount=250.00,
            raw_amount=-250.00,
            direction="debit",
            currency="USD",
        ),
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-001",
            filename="invoice.pdf",
            file_path="/data/q1/invoice.pdf",
            invoice_number="A-1",
            vendor="Acme",
            invoice_date=date(2026, 2, 9),
            total_amount=100.00,
            currency="USD",
        ),
        InvoiceDocument(
            invoice_id="INV-002",
            filename="invoice.pdf",
            file_path="/data/q2/invoice.pdf",
            invoice_number="B-1",
            vendor="Other",
            invoice_date=date(2026, 2, 15),
            total_amount=999.00,
            currency="USD",
        ),
        InvoiceDocument(
            invoice_id="INV-003",
            filename="unique.pdf",
            file_path="/data/q2/unique.pdf",
            invoice_number="U-1",
            vendor="Unique Vendor",
            invoice_date=date(2026, 2, 11),
            total_amount=250.00,
            currency="USD",
        ),
    ]

    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir=["/data/q1", "/data/q2"],
        model_name="bonsai-2",
        llm=None,
    )

    md = render_markdown_report(report)
    assert "- **Invoices Directories**: `/data/q1`, `/data/q2`" in md
    assert "| q1/invoice.pdf |" in md
    assert "| q2/invoice.pdf |" in md
    assert "| unique.pdf |" in md

    console = Console(record=True, width=160)
    print_console_report(report, console=console)
    console_text = console.export_text()
    assert "q1/invoice.pdf" in console_text
    assert "q2/invoice.pdf" in console_text
    assert "unique.pdf" in console_text


def test_cli_reconcile_multiple_invoice_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excel_path = tmp_path / "statement.xlsx"
    pd.DataFrame(
        [
            {"Date": "2026-03-10", "Description": "Acme Cloud", "Amount": -125.00},
            {"Date": "2026-03-12", "Description": "Beta Supplies", "Amount": -275.00},
        ]
    ).to_excel(excel_path, index=False)

    dir_q1 = tmp_path / "q1"
    dir_q2 = tmp_path / "q2"
    dir_q1.mkdir()
    dir_q2.mkdir()
    _make_text_pdf(
        dir_q1 / "invoice.pdf",
        ["Acme Cloud", "Invoice Number: INV-Q1", "Invoice Date: 2026-03-09", "Total Amount: $125.00"],
    )
    _make_text_pdf(
        dir_q2 / "invoice.pdf",
        ["Beta Supplies", "Invoice Number: INV-Q2", "Invoice Date: 2026-03-11", "Total Amount: $275.00"],
    )

    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda **kwargs: None)
    report_path = tmp_path / "report.md"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [str(excel_path), str(dir_q1), str(dir_q2), "--output", str(report_path), "--no-auto-start-ollama"],
    )
    assert result.exit_code == 0, result.output
    md = report_path.read_text(encoding="utf-8")
    assert f"- **Invoices Directories**: `{dir_q1}`, `{dir_q2}`" in md
    assert "q1/invoice.pdf" in md
    assert "q2/invoice.pdf" in md
    assert "- **Matched Transactions**: 2" in md
    assert "- **Unmatched Invoice Documents**: 0" in md


def test_extract_invoices_from_paths_files_directories_and_dedup(tmp_path: Path) -> None:
    inv_dir = tmp_path / "dir_a"
    inv_dir.mkdir()
    dir_pdf = inv_dir / "from_dir.pdf"
    unsupported_in_dir = inv_dir / "notes.txt"
    unsupported_in_dir.write_text("not a pdf", encoding="utf-8")

    standalone_pdf = tmp_path / "standalone.pdf"
    no_ext_pdf = tmp_path / "receipt_without_extension"

    _make_text_pdf(
        dir_pdf,
        ["Dir Vendor", "Invoice Number: INV-201", "Invoice Date: 2026-04-01", "Total Amount: $110.00"],
    )
    _make_text_pdf(
        standalone_pdf,
        ["Standalone Vendor", "Invoice Number: INV-202", "Invoice Date: 2026-04-02", "Total Amount: $220.00"],
    )
    _make_text_pdf(
        no_ext_pdf,
        ["NoExt Vendor", "Invoice Number: INV-203", "Invoice Date: 2026-04-03", "Total Amount: $330.00"],
    )

    # Mix regular files (including duplicate and one already inside inv_dir) with a directory
    invoices, warnings = extract_invoices_from_paths(
        [standalone_pdf, dir_pdf, standalone_pdf, no_ext_pdf, inv_dir],
        llm=None,
    )
    assert warnings == []
    assert [inv.invoice_id for inv in invoices] == ["INV-001", "INV-002", "INV-003", "INV-004"]
    by_name = {inv.filename: inv for inv in invoices}
    assert set(by_name) == {
        "from_dir.pdf",
        "notes.txt",
        "standalone.pdf",
        "receipt_without_extension",
    }
    assert by_name["notes.txt"].unreadable is True
    assert by_name["notes.txt"].extraction_method == "unsupported"
    assert by_name["notes.txt"].unreadable_reasons == ["unsupported file type (.txt)"]
    assert by_name["receipt_without_extension"].unreadable is False

    with pytest.raises(FileNotFoundError):
        extract_invoices_from_paths([standalone_pdf, tmp_path / "missing.pdf"], llm=None)

    with pytest.raises(ValueError):
        extract_invoices_from_paths([], llm=None)


def test_extract_invoices_reports_unsupported_and_ignores_hidden_files(tmp_path: Path) -> None:
    from rich.console import Console

    # Place the scanned directory inside a hidden parent to verify only paths relative to root are filtered
    inv_dir = tmp_path / ".worktree_like" / "invoices"
    inv_dir.mkdir(parents=True)
    valid_pdf = inv_dir / "valid.pdf"
    _make_text_pdf(
        valid_pdf,
        ["Acme Corp", "Invoice Number: INV-301", "Invoice Date: 2026-04-05", "Total Amount: 150.00 EUR"],
    )
    (inv_dir / "notes.txt").write_text("plain text", encoding="utf-8")
    (inv_dir / "README").write_text("no extension", encoding="utf-8")
    (inv_dir / ".DS_Store").write_bytes(b"\x00\x01")
    hidden_subdir = inv_dir / ".hidden"
    hidden_subdir.mkdir()
    (hidden_subdir / "secret.txt").write_text("ignored", encoding="utf-8")
    _make_text_pdf(
        hidden_subdir / "hidden.pdf",
        ["Hidden Vendor", "Invoice Number: INV-999", "Invoice Date: 2026-04-05", "Total Amount: 99.00 EUR"],
    )

    seen_on_file: list[tuple[str, int, int]] = []
    invoices, warnings = extract_invoices_from_directory(
        inv_dir,
        llm=None,
        on_file=lambda p, idx, total: seen_on_file.append((p.name, idx, total)),
    )

    assert warnings == []
    assert seen_on_file == [("valid.pdf", 1, 1)]
    by_name = {inv.filename: inv for inv in invoices}
    assert set(by_name) == {"valid.pdf", "notes.txt", "README"}
    assert by_name["valid.pdf"].unreadable is False
    assert by_name["notes.txt"].unreadable is True
    assert by_name["notes.txt"].extraction_method == "unsupported"
    assert by_name["notes.txt"].unreadable_reasons == ["unsupported file type (.txt)"]
    assert by_name["README"].unreadable is True
    assert by_name["README"].extraction_method == "unsupported"
    assert by_name["README"].unreadable_reasons == ["unsupported file type (no extension)"]

    report = reconcile(
        transactions=[],
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir=str(inv_dir),
        model_name="bonsai-2",
        llm=None,
    )
    md = render_markdown_report(report)
    assert "- **Unreadable Invoice Documents**: 2" in md
    assert "| unsupported | Unreadable (unsupported file type (.txt)) |" in md
    assert "| unsupported | Unreadable (unsupported file type (no extension)) |" in md
    assert any("notes.txt" in w and "unsupported file type (.txt)" in w for w in report.warnings)

    console = Console(record=True, width=160)
    print_console_report(report, console=console)
    console_text = console.export_text()
    assert "2 unreadable" in console_text
    assert "unsupported file type (.txt)" in console_text


def test_extract_invoices_directory_with_only_unsupported_files(tmp_path: Path) -> None:
    inv_dir = tmp_path / "only_images"
    inv_dir.mkdir()
    (inv_dir / "receipt.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    invoices, warnings = extract_invoices_from_directory(inv_dir, llm=None)

    assert len(invoices) == 1
    assert invoices[0].filename == "receipt.png"
    assert invoices[0].extraction_method == "unsupported"
    assert invoices[0].unreadable is True
    assert invoices[0].unreadable_reasons == ["unsupported file type (.png)"]
    assert any("No PDF files found in directory:" in w for w in warnings)


def test_extract_invoices_handles_corrupt_pdf_as_unreadable(tmp_path: Path) -> None:
    inv_dir = tmp_path / "corrupt_dir"
    inv_dir.mkdir()
    (inv_dir / "broken.pdf").write_bytes(b"not actually a valid pdf")

    invoices, warnings = extract_invoices_from_directory(inv_dir, llm=None)

    assert len(invoices) == 1
    assert invoices[0].filename == "broken.pdf"
    assert invoices[0].extraction_method == "failed"
    assert invoices[0].unreadable is True
    assert invoices[0].unreadable_reasons == ["cannot open as PDF"]
    assert any("broken.pdf" in w and "Failed to open file as PDF" in w for w in warnings)


def test_cli_reconcile_regular_files_and_mixed_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excel_path = tmp_path / "statement.xlsx"
    pd.DataFrame(
        [
            {"Date": "2026-03-10", "Description": "Acme Cloud", "Amount": -125.00},
            {"Date": "2026-03-12", "Description": "Beta Supplies", "Amount": -275.00},
        ]
    ).to_excel(excel_path, index=False)

    file_one = tmp_path / "acme.pdf"
    dir_two = tmp_path / "q2"
    dir_two.mkdir()
    file_two = dir_two / "beta.pdf"
    _make_text_pdf(
        file_one,
        ["Acme Cloud", "Invoice Number: INV-F1", "Invoice Date: 2026-03-09", "Total Amount: $125.00"],
    )
    _make_text_pdf(
        file_two,
        ["Beta Supplies", "Invoice Number: INV-F2", "Invoice Date: 2026-03-11", "Total Amount: $275.00"],
    )

    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda **kwargs: None)
    runner = CliRunner()

    # Regular files only
    files_report = tmp_path / "files_report.md"
    result_files = runner.invoke(
        app,
        [str(excel_path), str(file_one), str(file_two), "--output", str(files_report), "--no-auto-start-ollama"],
    )
    assert result_files.exit_code == 0, result_files.output
    md_files = files_report.read_text(encoding="utf-8")
    assert "acme.pdf" in md_files
    assert "beta.pdf" in md_files
    assert "- **Matched Transactions**: 2" in md_files
    assert "- **Unmatched Invoice Documents**: 0" in md_files

    # Mixed regular file and directory
    mixed_report = tmp_path / "mixed_report.md"
    result_mixed = runner.invoke(
        app,
        [str(excel_path), str(file_one), str(dir_two), "--output", str(mixed_report), "--no-auto-start-ollama"],
    )
    assert result_mixed.exit_code == 0, result_mixed.output
    md_mixed = mixed_report.read_text(encoding="utf-8")
    assert "acme.pdf" in md_mixed
    assert "beta.pdf" in md_mixed
    assert "- **Matched Transactions**: 2" in md_mixed
    assert "- **Unmatched Invoice Documents**: 0" in md_mixed


def test_pdf_extraction_prompt_guides_contribution_total(tmp_path: Path) -> None:
    from reconciler.pdf_extractor import InvoiceExtractionSchema, extract_invoice_from_pdf

    captured_messages: list[list[BaseMessage]] = []

    class CapturingFakeLLM(FakeToolCallingLLM):
        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            captured_messages.append(messages)
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    pdf_path = tmp_path / "social_security_declaration.pdf"
    _make_text_pdf(
        pdf_path,
        [
            "Social Security Declaration",
            "Employer: Example Corp",
            "Date: 2026-10-01",
            "Total de Remuneracoes: 3.000,00 EUR",
            "Total de Contribuicoes: 1.042,50 EUR",
        ],
    )

    fake_llm = CapturingFakeLLM(
        responses=[
            AIMessage(
                content=(
                    '{"invoice_number": null, "vendor": "Social Security", '
                    '"invoice_date": "2026-10-01", "due_date": null, '
                    '"total_amount": 1042.50, "currency": "EUR", "notes": "Social security contributions"}'
                )
            )
        ]
    )

    doc, warnings = extract_invoice_from_pdf(pdf_path, "INV-001", llm=fake_llm)
    assert warnings == []
    assert doc.total_amount == 1042.50
    assert doc.currency == "EUR"

    assert len(captured_messages) == 1
    system_text = str(captured_messages[0][0].content).lower()
    assert "contribution" in system_text
    assert "remuneration" in system_text
    schema_desc = (InvoiceExtractionSchema.model_fields["total_amount"].description or "").lower()
    assert "contribution" in schema_desc
    assert "remuneration" in schema_desc


def test_extract_invoice_cli_debug_flag_text_and_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "fatura_debug.pdf"
    _make_text_pdf(
        pdf_path,
        [
            "AMBI PARQUE LDA",
            "Fatura-Recibo Nº: FR AMBI2026/30123",
            "Data de Emissão: 2026-10-21",
            "Total a Pagar: 1.250,50 EUR",
        ],
    )
    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: None)

    runner = CliRunner()
    normal_result = runner.invoke(extract_invoice_app, [str(pdf_path)])
    assert normal_result.exit_code == 0, normal_result.output
    assert "[debug]" not in normal_result.output

    debug_result = runner.invoke(extract_invoice_app, [str(pdf_path), "--debug"])
    assert debug_result.exit_code == 0, debug_result.output
    assert "[debug]" in debug_result.output
    assert "selected method='text'" in debug_result.output
    assert "Heuristic regex parse:" in debug_result.output
    assert "No LLM configured; using heuristic regex results." in debug_result.output
    assert "Extraction complete: method=text" in debug_result.output


def test_extract_invoice_cli_debug_flag_scanned_vision_and_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    pdf_path = tmp_path / "scanned_debug.pdf"
    _make_image_only_pdf(
        pdf_path,
        "Gamma Logistics\nInvoice # INV-2002\nInvoice Date: 2026-01-08\nTotal Due: $300.00",
    )

    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="Gamma Logistics\nInvoice Number: INV-2002\nInvoice Date: 2026-01-08\nTotal Amount: $300.00"
            ),
            AIMessage(
                content=(
                    '{"invoice_number": "INV-2002", "vendor": "Gamma Logistics", '
                    '"invoice_date": "2026-01-08", "due_date": null, "total_amount": 300.0, '
                    '"currency": "USD", "notes": "Freight"}'
                )
            ),
        ]
    )
    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: fake_llm)
    monkeypatch.setattr("reconciler.cli.ensure_ollama_running", lambda **kwargs: (True, None, None))
    monkeypatch.setattr("reconciler.pdf_extractor.shutil.which", lambda _: None)

    pdf_logger = logging.getLogger("reconciler.pdf_extractor")
    llm_logger = logging.getLogger("reconciler.llm")
    before_pdf_handlers = len(pdf_logger.handlers)
    before_llm_handlers = len(llm_logger.handlers)

    runner = CliRunner()
    result = runner.invoke(extract_invoice_app, [str(pdf_path), "--debug"])

    assert result.exit_code == 0, result.output
    assert "treating as scanned PDF" in result.output
    assert "Rendered 1 page(s) to PNG" in result.output
    assert "Tesseract binary not found" in result.output
    assert "Attempting vision LLM fallback" in result.output
    assert "selected method='vision'" in result.output
    assert "Invoking LLM structured extraction" in result.output
    assert "falling back to prompted JSON" in result.output
    assert "Merged LLM and heuristic results:" in result.output
    assert "Extraction complete: method=vision" in result.output
    assert len(pdf_logger.handlers) == before_pdf_handlers
    assert len(llm_logger.handlers) == before_llm_handlers


def test_invoice_document_readability_validation() -> None:
    valid = InvoiceDocument(
        invoice_id="INV-001",
        filename="ok.pdf",
        file_path="/tmp/ok.pdf",
        vendor="Acme Corp",
        invoice_date=date(2026, 4, 1),
        total_amount=50.0,
        currency="EUR",
    )
    assert valid.unreadable is False
    assert valid.unreadable_reasons == []

    no_desc = InvoiceDocument(
        invoice_id="INV-002",
        filename="nodesc.pdf",
        file_path="/tmp/nodesc.pdf",
        invoice_date=date(2026, 4, 1),
        total_amount=50.0,
        currency="EUR",
    )
    assert no_desc.unreadable is True
    assert no_desc.unreadable_reasons == ["missing description"]

    no_currency_or_date = InvoiceDocument(
        invoice_id="INV-003",
        filename="partial.pdf",
        file_path="/tmp/partial.pdf",
        vendor="Acme Corp",
        total_amount=0.0,
    )
    assert no_currency_or_date.unreadable is True
    assert no_currency_or_date.unreadable_reasons == [
        "missing/invalid amount",
        "missing currency",
        "missing date",
    ]

    failed = InvoiceDocument(
        invoice_id="INV-004",
        filename="empty.pdf",
        file_path="/tmp/empty.pdf",
        extraction_method="failed",
        notes="Failed to extract text from PDF.",
    )
    assert failed.unreadable is True
    assert "missing description" in failed.unreadable_reasons


def test_reconcile_marks_unreadable_invoices_and_reports_them() -> None:
    from rich.console import Console

    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 4, 10),
            description="Payment Acme Corp",
            amount=100.00,
            raw_amount=-100.00,
            direction="debit",
            currency="EUR",
        )
    ]
    unreadable_inv = InvoiceDocument(
        invoice_id="INV-001",
        filename="missing_date.pdf",
        file_path="/tmp/missing_date.pdf",
        vendor="Acme Corp",
        invoice_date=None,
        total_amount=100.00,
        currency="EUR",
    )
    readable_unmatched = InvoiceDocument(
        invoice_id="INV-002",
        filename="unmatched_ok.pdf",
        file_path="/tmp/unmatched_ok.pdf",
        vendor="Other Vendor",
        invoice_date=date(2026, 4, 10),
        total_amount=999.00,
        currency="EUR",
    )

    report = reconcile(
        transactions=txns,
        invoices=[unreadable_inv, readable_unmatched],
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=None,
    )

    assert report.matches == []
    assert [i.invoice_id for i in report.unmatched_invoices] == ["INV-001", "INV-002"]
    assert any("INV-001" in w and "unreadable" in w and "missing date" in w for w in report.warnings)

    md = render_markdown_report(report)
    assert "- **Unmatched Invoice Documents**: 2" in md
    assert "- **Unreadable Invoice Documents**: 1" in md
    assert "| Unreadable (missing date) |" in md
    assert "| Unmatched |" in md

    console = Console(record=True, width=160)
    print_console_report(report, console=console)
    console_text = console.export_text()
    assert "1 unreadable" in console_text
    assert "Unreadable (missing date)" in console_text
    assert "Unmatched" in console_text


def test_extract_invoice_cli_shows_unreadable_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "no_date.pdf"
    _make_text_pdf(
        pdf_path,
        [
            "Acme Services LDA",
            "Total a Pagar: 250,00 EUR",
        ],
    )
    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda model, base_url: None)

    runner = CliRunner()
    result = runner.invoke(extract_invoice_app, [str(pdf_path)])

    assert result.exit_code == 0, result.output
    assert "Unreadable (missing date)" in result.output


def test_reconcile_prefers_exact_one_to_one_over_many_to_one() -> None:
    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2023, 1, 7),
            description="COMPRA CARTAO NORDIC LOGISTICS GROUP SA",
            amount=64.00,
            raw_amount=-64.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-002",
            transaction_date=date(2023, 1, 7),
            description="COMPRA CARTAO NORDIC LOGISTICS GROUP SA",
            amount=6.00,
            raw_amount=-6.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-003",
            transaction_date=date(2023, 1, 25),
            description="COMPRA CARTAO NORDIC LOGISTICS GROUP SA",
            amount=70.00,
            raw_amount=-70.00,
            direction="debit",
            currency="EUR",
        ),
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-001",
            filename="invoice_1.pdf",
            file_path="/tmp/invoice_1.pdf",
            vendor="Nordic Logistics Group SA",
            invoice_number="INV-2023-10001",
            invoice_date=date(2022, 12, 20),
            due_date=date(2023, 1, 19),
            total_amount=64.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-002",
            filename="invoice_2.pdf",
            file_path="/tmp/invoice_2.pdf",
            vendor="Nordic Logistics Group SA",
            invoice_number="INV-2023-10002",
            invoice_date=date(2023, 1, 7),
            due_date=date(2023, 2, 6),
            total_amount=70.00,
            currency="EUR",
        ),
    ]

    cands_inv2 = generate_candidates_for_invoice(invoices[1], txns)
    assert cands_inv2[0].match_type == "one_to_one"
    assert cands_inv2[0].transaction_ids == ["TXN-003"]

    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=None,
    )

    assert len(report.matches) == 2
    assert [t.transaction_id for t in report.unmatched_transactions] == ["TXN-002"]
    assert report.unmatched_invoices == []
    by_inv = {m.invoice.invoice_id: m for m in report.matches}
    assert by_inv["INV-001"].match_type == "one_to_one"
    assert [t.transaction_id for t in by_inv["INV-001"].transactions] == ["TXN-001"]
    assert by_inv["INV-002"].match_type == "one_to_one"
    assert [t.transaction_id for t in by_inv["INV-002"].transactions] == ["TXN-003"]


def test_reconcile_records_and_renders_match_source_llm_vs_heuristic() -> None:
    from rich.console import Console

    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 5, 10),
            description="ACH Acme Cloud",
            amount=100.00,
            raw_amount=-100.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-002",
            transaction_date=date(2026, 5, 12),
            description="ACH Beta Supplies",
            amount=120.00,
            raw_amount=-120.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-003",
            transaction_date=date(2026, 5, 13),
            description="ACH Beta Supplies",
            amount=80.00,
            raw_amount=-80.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-004",
            transaction_date=date(2026, 5, 15),
            description="Unmatched Coffee",
            amount=5.00,
            raw_amount=-5.00,
            direction="debit",
            currency="EUR",
        ),
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-001",
            filename="acme.pdf",
            file_path="/tmp/acme.pdf",
            vendor="Acme Cloud",
            invoice_number="INV-101",
            invoice_date=date(2026, 5, 9),
            total_amount=100.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-002",
            filename="beta.pdf",
            file_path="/tmp/beta.pdf",
            vendor="Beta Supplies",
            invoice_number="INV-102",
            invoice_date=date(2026, 5, 11),
            total_amount=200.00,
            currency="EUR",
        ),
    ]

    # Stage 1 heuristic matches INV-001 (1-to-1); Stage 2 LLM matches INV-002 (many-to-one)
    fake_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"decisions": ['
                    '{"invoice_id": "INV-002", "transaction_ids": ["TXN-002", "TXN-003"], '
                    '"confidence": "high", "rationale": "Split payments sum to 200.00"}'
                    "]}"
                )
            )
        ]
    )

    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=fake_llm,
    )

    by_inv = {m.invoice.invoice_id: m for m in report.matches}
    assert by_inv["INV-001"].match_source == "heuristic"
    assert by_inv["INV-002"].match_source == "llm"

    md = render_markdown_report(report)
    assert "| Status | Method | Matched Invoice Document(s) |" in md
    assert "| Matched (one_to_one) | heuristic | acme.pdf |" in md
    assert "| Matched (many_to_one) | llm | beta.pdf |" in md
    assert "| Unmatched | — | — |" in md

    console = Console(record=True, width=160)
    print_console_report(report, console=console)
    console_text = console.export_text()
    assert "Method" in console_text
    assert "llm" in console_text
    assert "heuristic" in console_text


def test_heuristic_stage_breaks_ties_using_date_and_description_and_cascades() -> None:
    txns = [
        # Two 50.00 EUR transactions on the same day: one matches Acme, one is generic
        BankTransaction(
            transaction_id="TXN-ACME",
            transaction_date=date(2026, 6, 10),
            description="COMPRA ACME CLOUD",
            amount=50.00,
            raw_amount=-50.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-GENERIC",
            transaction_date=date(2026, 6, 10),
            description="PAG SERVICOS ENT 12345",
            amount=50.00,
            raw_amount=-50.00,
            direction="debit",
            currency="EUR",
        ),
        # Two 75.00 EUR transactions with generic descriptions on different dates
        BankTransaction(
            transaction_id="TXN-NEAR-DATE",
            transaction_date=date(2026, 6, 12),
            description="DEBITO DIRETO",
            amount=75.00,
            raw_amount=-75.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-FAR-DATE",
            transaction_date=date(2026, 7, 10),
            description="DEBITO DIRETO",
            amount=75.00,
            raw_amount=-75.00,
            direction="debit",
            currency="EUR",
        ),
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-ACME",
            filename="acme.pdf",
            file_path="/tmp/acme.pdf",
            vendor="Acme Cloud",
            invoice_date=date(2026, 6, 9),
            total_amount=50.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-OTHER",
            filename="other.pdf",
            file_path="/tmp/other.pdf",
            vendor="Other Utility",
            invoice_date=date(2026, 6, 9),
            total_amount=50.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-DATE",
            filename="date_tie.pdf",
            file_path="/tmp/date_tie.pdf",
            vendor="Generic Vendor",
            invoice_date=date(2026, 6, 10),
            total_amount=75.00,
            currency="EUR",
        ),
    ]

    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=None,
    )

    by_inv = {m.invoice.invoice_id: [t.transaction_id for t in m.transactions] for m in report.matches}
    # Pass 1 matches INV-ACME -> TXN-ACME via description, unblocking INV-OTHER -> TXN-GENERIC in Pass 2
    assert by_inv["INV-ACME"] == ["TXN-ACME"]
    assert by_inv["INV-OTHER"] == ["TXN-GENERIC"]
    # Date proximity breaks the tie between TXN-NEAR-DATE and TXN-FAR-DATE
    assert by_inv["INV-DATE"] == ["TXN-NEAR-DATE"]
    assert all(m.match_source == "heuristic" for m in report.matches)


def test_heuristic_defers_close_ties_and_passes_only_unmatched_to_llm() -> None:
    captured_prompts: list[str] = []

    class CapturingFakeLLM(FakeToolCallingLLM):
        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
            captured_prompts.append("\n".join(str(m.content) for m in messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    txns = [
        BankTransaction(
            transaction_id="TXN-CLEAR",
            transaction_date=date(2026, 7, 5),
            description="ACH CLEAR VENDOR",
            amount=100.00,
            raw_amount=-100.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-TIE",
            transaction_date=date(2026, 7, 6),
            description="COMPRA CARTAO 1111",
            amount=40.00,
            raw_amount=-40.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-M1",
            transaction_date=date(2026, 7, 7),
            description="SPLIT FEE A",
            amount=12.00,
            raw_amount=-12.00,
            direction="debit",
            currency="EUR",
        ),
        BankTransaction(
            transaction_id="TXN-M2",
            transaction_date=date(2026, 7, 7),
            description="SPLIT FEE B",
            amount=8.00,
            raw_amount=-8.00,
            direction="debit",
            currency="EUR",
        ),
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-CLEAR",
            filename="clear.pdf",
            file_path="/tmp/clear.pdf",
            vendor="Clear Vendor",
            invoice_date=date(2026, 7, 4),
            total_amount=100.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-TIE-A",
            filename="tie_a.pdf",
            file_path="/tmp/tie_a.pdf",
            vendor="Alpha Co",
            invoice_date=date(2026, 7, 5),
            total_amount=40.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-TIE-B",
            filename="tie_b.pdf",
            file_path="/tmp/tie_b.pdf",
            vendor="Beta Co",
            invoice_date=date(2026, 7, 5),
            total_amount=40.00,
            currency="EUR",
        ),
        InvoiceDocument(
            invoice_id="INV-MANY",
            filename="many.pdf",
            file_path="/tmp/many.pdf",
            vendor="Split Fee Vendor",
            invoice_date=date(2026, 7, 7),
            total_amount=20.00,
            currency="EUR",
        ),
    ]

    fake_llm = CapturingFakeLLM(
        responses=[
            AIMessage(
                content=(
                    '{"decisions": ['
                    '{"invoice_id": "INV-MANY", "transaction_ids": ["TXN-M1", "TXN-M2"], '
                    '"confidence": "high", "rationale": "Sum to 20.00"}'
                    "]}"
                )
            )
        ]
    )

    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=fake_llm,
    )

    assert len(captured_prompts) == 1
    llm_payload = captured_prompts[0]
    assert "INV-CLEAR" not in llm_payload
    assert "TXN-CLEAR" not in llm_payload
    assert "INV-TIE-A" in llm_payload
    assert "INV-TIE-B" in llm_payload
    assert "INV-MANY" in llm_payload

    by_inv = {m.invoice.invoice_id: m for m in report.matches}
    assert by_inv["INV-CLEAR"].match_source == "heuristic"
    assert by_inv["INV-MANY"].match_source == "llm"
    assert set(t.transaction_id for t in by_inv["INV-MANY"].transactions) == {"TXN-M1", "TXN-M2"}
    assert "INV-TIE-A" not in by_inv
    assert "INV-TIE-B" not in by_inv


def test_reconcile_skips_llm_when_heuristic_matches_all_invoices() -> None:
    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 8, 10),
            description="ACH ACME",
            amount=150.00,
            raw_amount=-150.00,
            direction="debit",
            currency="EUR",
        )
    ]
    invoices = [
        InvoiceDocument(
            invoice_id="INV-001",
            filename="acme.pdf",
            file_path="/tmp/acme.pdf",
            vendor="Acme",
            invoice_date=date(2026, 8, 9),
            total_amount=150.00,
            currency="EUR",
        )
    ]
    fake_llm = FakeToolCallingLLM(responses=[AIMessage(content='{"decisions": []}')])
    report = reconcile(
        transactions=txns,
        invoices=invoices,
        bank_statement_path="statement.xlsx",
        invoices_dir="invoices/",
        model_name="bonsai-2",
        llm=fake_llm,
    )
    assert fake_llm._idx == 0
    assert len(report.matches) == 1
    assert report.matches[0].match_source == "heuristic"


def test_write_xlsx_report_copies_statement_colors_unmatched_and_lists_unmatched_invoices(
    tmp_path: Path,
) -> None:
    import openpyxl
    from openpyxl.styles import Font

    from reconciler.models import ReconciliationReport, TransactionMatch

    statement_path = tmp_path / "statement.xlsx"
    wb_in = openpyxl.Workbook()
    ws_in = wb_in.active
    ws_in.title = "Movimentos"
    ws_in.append(["Acme Bank Statement"])
    ws_in.append(["Account: 123456"])
    ws_in.append(["Posting Date", "Description", "Debit", "Credit"])
    for col in range(1, 5):
        ws_in.cell(row=3, column=col).font = Font(bold=True)
    ws_in.append(["2026-01-10", "ACH Acme Cloud", 100.00, None])  # row 4
    ws_in.append([None, None, None, None])  # row 5 (blank)
    ws_in.append(["2026-01-11", "Split Payment Part 1", 60.00, None])  # row 6
    ws_in.append(["2026-01-12", "Split Payment Part 2", 40.00, None])  # row 7
    ws_in.append(["2026-01-15", "Unmatched Coffee", 12.50, None])  # row 8
    ws_in.append(["", "Total", 212.50, 0.00])  # row 9 (skipped summary row)
    wb_in.save(statement_path)

    txns, warnings = extract_bank_transactions(statement_path, llm=None, default_currency="EUR")
    assert warnings == []
    assert [(t.source_sheet, t.source_header_row, t.source_row) for t in txns] == [
        ("Movimentos", 3, 4),
        ("Movimentos", 3, 6),
        ("Movimentos", 3, 7),
        ("Movimentos", 3, 8),
    ]

    inv_matched_1 = InvoiceDocument(
        invoice_id="INV-001",
        filename="invoice.pdf",
        file_path="/data/q1/invoice.pdf",
        invoice_number="INV-101",
        vendor="Acme Cloud",
        invoice_date=date(2026, 1, 9),
        total_amount=100.00,
        currency="EUR",
    )
    inv_matched_2 = InvoiceDocument(
        invoice_id="INV-002",
        filename="beta.pdf",
        file_path="/data/q1/beta.pdf",
        invoice_number="INV-102",
        vendor="Beta Split",
        invoice_date=date(2026, 1, 10),
        total_amount=100.00,
        currency="EUR",
    )
    inv_unmatched = InvoiceDocument(
        invoice_id="INV-003",
        filename="invoice.pdf",
        file_path="/data/q2/invoice.pdf",
        invoice_number="INV-103",
        vendor="Unused Vendor",
        invoice_date=date(2026, 1, 20),
        total_amount=350.00,
        currency="EUR",
    )
    inv_unreadable = InvoiceDocument(
        invoice_id="INV-004",
        filename="broken.pdf",
        file_path="/data/q2/broken.pdf",
        vendor="Broken Vendor",
        invoice_date=None,
        total_amount=50.00,
        currency="EUR",
    )

    report = ReconciliationReport(
        bank_statement_path=str(statement_path),
        invoices_dirs=["/data/q1", "/data/q2"],
        model_name="bonsai-2",
        transactions=txns,
        invoices=[inv_matched_1, inv_matched_2, inv_unmatched, inv_unreadable],
        matches=[
            TransactionMatch(
                transactions=[txns[0]],
                invoice=inv_matched_1,
                match_type="one_to_one",
            ),
            TransactionMatch(
                transactions=[txns[1], txns[2]],
                invoice=inv_matched_2,
                match_type="many_to_one",
            ),
        ],
        unmatched_transactions=[txns[3]],
        unmatched_invoices=[inv_unmatched, inv_unreadable],
    )

    out_xlsx = tmp_path / "nested" / "reconciled.xlsx"
    written = write_xlsx_report(report, out_xlsx)
    assert written == out_xlsx
    assert out_xlsx.is_file()

    # Overwriting an existing file should succeed cleanly
    out_xlsx.write_text("stale content", encoding="utf-8")
    write_xlsx_report(report, out_xlsx)

    wb_out = openpyxl.load_workbook(out_xlsx)
    assert wb_out.sheetnames == ["Movimentos", "Unmatched Invoices"]

    ws_out = wb_out["Movimentos"]
    # Original preamble, data, and Total row preserved
    assert ws_out.cell(row=1, column=1).value == "Acme Bank Statement"
    assert ws_out.cell(row=3, column=5).value == "Matched Invoice"
    assert ws_out.cell(row=3, column=5).font.bold is True
    assert ws_out.cell(row=4, column=5).value == "q1/invoice.pdf"
    assert ws_out.cell(row=6, column=5).value == "beta.pdf"
    assert ws_out.cell(row=7, column=5).value == "beta.pdf"
    assert ws_out.cell(row=8, column=5).value is None
    assert ws_out.cell(row=9, column=2).value == "Total"

    # Unmatched transaction row (row 8) is highlighted light red across columns 1..5
    for col in range(1, 6):
        fill = ws_out.cell(row=8, column=col).fill
        assert fill.fill_type == "solid"
        assert fill.start_color.rgb.endswith("FFC7CE")

    # Preamble, header, matched rows, and Total row are not filled with light red
    for row_num in (1, 3, 4, 6, 7, 9):
        for col in range(1, 6):
            fill = ws_out.cell(row=row_num, column=col).fill
            assert not (fill.fill_type == "solid" and fill.start_color.rgb.endswith("FFC7CE"))

    unmatched_ws = wb_out["Unmatched Invoices"]
    rows = list(unmatched_ws.iter_rows(values_only=True))
    assert rows[0] == (
        "Filename",
        "Invoice #",
        "Vendor",
        "Invoice Date",
        "Total Amount",
        "Currency",
        "Status",
    )
    assert rows[1] == (
        "q2/invoice.pdf",
        "INV-103",
        "Unused Vendor",
        "2026-01-20",
        350.0,
        "EUR",
        "Unmatched",
    )
    assert rows[2] == (
        "broken.pdf",
        None,
        "Broken Vendor",
        None,
        50.0,
        "EUR",
        "Unreadable (missing date)",
    )


def test_cli_reconcile_output_xlsx_create_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openpyxl

    excel_path = tmp_path / "statement.xlsx"
    pd.DataFrame(
        [
            {"Date": "2026-03-10", "Description": "Acme Cloud", "Amount": -125.00},
            {"Date": "2026-03-12", "Description": "Unmatched Lunch", "Amount": -18.00},
        ]
    ).to_excel(excel_path, index=False)

    inv_dir = tmp_path / "invoices"
    inv_dir.mkdir()
    _make_text_pdf(
        inv_dir / "acme.pdf",
        ["Acme Cloud", "Invoice Number: INV-1", "Invoice Date: 2026-03-09", "Total Amount: $125.00"],
    )
    _make_text_pdf(
        inv_dir / "unused.pdf",
        ["Unused Co", "Invoice Number: INV-2", "Invoice Date: 2026-03-11", "Total Amount: $999.00"],
    )

    monkeypatch.setattr("reconciler.cli.create_ollama_llm", lambda **kwargs: None)
    report_path = tmp_path / "report.md"
    xlsx_path = tmp_path / "out" / "annotated.xlsx"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            str(excel_path),
            str(inv_dir),
            "--output",
            str(report_path),
            "--output-xlsx",
            str(xlsx_path),
            "--no-auto-start-ollama",
        ],
    )
    assert result.exit_code == 0, result.output
    assert xlsx_path.is_file()
    assert "Excel report written to:" in result.output

    # Re-run to verify existing xlsx is overwritten
    result_overwrite = runner.invoke(
        app,
        [
            str(excel_path),
            str(inv_dir),
            "--output",
            str(report_path),
            "--output-xlsx",
            str(xlsx_path),
            "--no-auto-start-ollama",
        ],
    )
    assert result_overwrite.exit_code == 0, result_overwrite.output

    wb = openpyxl.load_workbook(xlsx_path)
    assert "Unmatched Invoices" in wb.sheetnames
    stmt_ws = wb[wb.sheetnames[0]]
    assert stmt_ws.cell(row=1, column=4).value == "Matched Invoice"
    assert stmt_ws.cell(row=2, column=4).value == "acme.pdf"
    assert stmt_ws.cell(row=3, column=4).value is None
    assert stmt_ws.cell(row=3, column=1).fill.start_color.rgb.endswith("FFC7CE")

    unmatched_rows = list(wb["Unmatched Invoices"].iter_rows(values_only=True))
    assert len(unmatched_rows) == 2
    assert unmatched_rows[1][0] == "unused.pdf"


