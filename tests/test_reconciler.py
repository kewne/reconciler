"""Unit and integration tests for the bank statement & invoice reconciliation agent."""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from reconciler.cli import app, extract_invoice_app
from reconciler.excel_extractor import extract_bank_transactions
from reconciler.matcher import generate_candidates_for_transaction, reconcile
from reconciler.models import BankTransaction, InvoiceDocument
from reconciler.pdf_extractor import extract_invoices_from_directory
from reconciler.reporter import render_markdown_report, write_markdown_report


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
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12)
        y += 20
    doc.save(path)
    doc.close()


def _make_image_only_pdf(path: Path, text: str) -> None:
    img = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(50, 50, 550, 220), stream=buf.getvalue())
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

    # Fake LLM handles vision transcription + structured JSON fallback
    fake_llm = FakeToolCallingLLM(
        responses=[
            # Text PDF structured JSON fallback
            AIMessage(
                content=(
                    '{"invoice_number": "INV-1001", "vendor": "Acme Cloud Inc.", '
                    '"invoice_date": "2026-01-05", "due_date": null, "total_amount": 1250.0, '
                    '"currency": "USD", "notes": "Cloud hosting"}'
                )
            ),
            # Scanned PDF vision transcription
            AIMessage(
                content="Gamma Logistics\nInvoice Number: INV-2002\nInvoice Date: 2026-01-08\nTotal Amount: $300.00"
            ),
            # Scanned PDF structured JSON fallback
            AIMessage(
                content=(
                    '{"invoice_number": "INV-2002", "vendor": "Gamma Logistics", '
                    '"invoice_date": "2026-01-08", "due_date": null, "total_amount": 300.0, '
                    '"currency": "USD", "notes": "Freight"}'
                )
            ),
        ]
    )

    invoices, _ = extract_invoices_from_directory(inv_dir, llm=fake_llm)

    assert len(invoices) == 2
    by_name = {i.filename: i for i in invoices}
    assert by_name["acme_1001.pdf"].extraction_method == "text"
    assert by_name["acme_1001.pdf"].total_amount == 1250.0
    assert by_name["scanned_2002.pdf"].extraction_method in {"ocr", "vision"}
    assert by_name["scanned_2002.pdf"].invoice_number == "INV-2002"
    assert by_name["scanned_2002.pdf"].total_amount == 300.0


def test_reconcile_one_to_one_one_to_many_and_unmatched() -> None:
    txns = [
        BankTransaction(
            transaction_id="TXN-001",
            transaction_date=date(2026, 1, 10),
            description="ACH Acme Cloud INV-1001",
            amount=1250.00,
            raw_amount=-1250.00,
            direction="debit",
        ),
        BankTransaction(
            transaction_id="TXN-002",
            transaction_date=date(2026, 1, 12),
            description="Payment Beta Supplies",
            amount=700.00,
            raw_amount=-700.00,
            direction="debit",
        ),
        BankTransaction(
            transaction_id="TXN-003",
            transaction_date=date(2026, 1, 20),
            description="Unrecognized Coffee Shop",
            amount=18.50,
            raw_amount=-18.50,
            direction="debit",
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
        ),
        InvoiceDocument(
            invoice_id="INV-002",
            filename="beta_a.pdf",
            file_path="/tmp/beta_a.pdf",
            invoice_number="B-101",
            vendor="Beta Supplies",
            invoice_date=date(2026, 1, 6),
            total_amount=400.00,
        ),
        InvoiceDocument(
            invoice_id="INV-003",
            filename="beta_b.pdf",
            file_path="/tmp/beta_b.pdf",
            invoice_number="B-102",
            vendor="Beta Supplies",
            invoice_date=date(2026, 1, 7),
            total_amount=300.00,
        ),
        InvoiceDocument(
            invoice_id="INV-004",
            filename="orphan_delta.pdf",
            file_path="/tmp/orphan_delta.pdf",
            invoice_number="D-999",
            vendor="Delta Consulting",
            invoice_date=date(2026, 1, 9),
            total_amount=999.00,
        ),
    ]

    # Verify candidate generation finds the 1-to-many combination for TXN-002
    cands_txn2 = generate_candidates_for_transaction(txns[1], invoices)
    assert any(c.match_type == "one_to_many" and set(c.invoice_ids) == {"INV-002", "INV-003"} for c in cands_txn2)

    # Exercise single-shot LLM adjudication with FakeToolCallingLLM
    fake_agent_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content=(
                    '{"decisions": ['
                    '{"transaction_id": "TXN-001", "invoice_ids": ["INV-001"], "confidence": "high", '
                    '"rationale": "Exact amount and invoice number INV-1001 match."}, '
                    '{"transaction_id": "TXN-002", "invoice_ids": ["INV-002", "INV-003"], "confidence": "high", '
                    '"rationale": "Beta Supplies invoices B-101 ($400) + B-102 ($300) sum to $700."}'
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
    assert report.matches[1].match_type == "one_to_many"
    assert [t.transaction_id for t in report.unmatched_transactions] == ["TXN-003"]
    assert [i.invoice_id for i in report.unmatched_invoices] == ["INV-004"]

    md = render_markdown_report(report)
    assert "acme_1001.pdf" in md
    assert "beta_a.pdf, beta_b.pdf" in md
    assert "Unrecognized Coffee Shop" in md
    assert "orphan_delta.pdf" in md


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



