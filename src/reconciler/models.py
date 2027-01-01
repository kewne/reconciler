"""Domain models for bank statement and invoice reconciliation."""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class BankTransaction(BaseModel):
    """Normalized bank statement transaction."""

    transaction_id: str = Field(description="Unique identifier for the transaction row (e.g., TXN-001)")
    transaction_date: date | None = Field(default=None, description="Posting or transaction date")
    description: str = Field(description="Transaction description or memo")
    amount: float = Field(description="Transaction amount (normalized to positive magnitude for payments, or signed if applicable)")
    raw_amount: float = Field(description="Original signed amount from the statement")
    direction: Literal["debit", "credit", "unknown"] = Field(
        default="unknown",
        description="Whether this row is an outgoing payment (debit) or incoming receipt (credit)",
    )
    currency: str | None = Field(default=None, description="3-letter currency code if known")
    exchange_rate: float | None = Field(
        default=None,
        description="Exchange rate parsed from the transaction description, if present",
    )
    original_amount: float | None = Field(
        default=None,
        description="Original foreign-currency amount parsed from the description, if present",
    )
    original_currency: str | None = Field(
        default=None,
        description="Original 3-letter foreign currency code parsed from the description, if present",
    )
    reference: str | None = Field(default=None, description="Reference or check number if present")
    source_sheet: str | None = Field(default=None, description="Excel worksheet name where this transaction originated")
    source_header_row: int | None = Field(default=None, description="1-based Excel row index of the header row")
    source_row: int | None = Field(default=None, description="1-based Excel row index of this transaction")
    raw_row: dict[str, Any] = Field(default_factory=dict, description="Original Excel row values")


class InvoiceDocument(BaseModel):
    """Extracted metadata from a PDF invoice document."""

    invoice_id: str = Field(description="Unique identifier assigned to this document (e.g., INV-001)")
    filename: str = Field(description="PDF filename")
    file_path: str = Field(description="Absolute or resolved path to the PDF file")
    invoice_number: str | None = Field(default=None, description="Invoice number printed on the document")
    vendor: str | None = Field(default=None, description="Vendor or issuer name")
    invoice_date: date | None = Field(default=None, description="Invoice issue date")
    due_date: date | None = Field(default=None, description="Payment due date")
    total_amount: float | None = Field(default=None, description="Total amount due on the invoice")
    currency: str | None = Field(default=None, description="3-letter currency code if known")
    extraction_method: Literal["text", "ocr", "vision", "failed", "unsupported"] = Field(
        default="text",
        description="How text was extracted from the PDF",
    )
    notes: str | None = Field(default=None, description="Additional extracted context or warnings")
    unreadable: bool = Field(
        default=False,
        description="True when extraction did not yield a description, valid amount with currency, and date",
    )
    unreadable_reasons: list[str] = Field(
        default_factory=list,
        description="Missing or invalid fields that caused this invoice to be marked unreadable",
    )

    @model_validator(mode="after")
    def _evaluate_readability(self) -> InvoiceDocument:
        if self.extraction_method == "unsupported":
            self.unreadable = True
            if not self.unreadable_reasons:
                self.unreadable_reasons = ["unsupported file type"]
            return self
        if self.extraction_method == "failed" and self.unreadable_reasons:
            self.unreadable = True
            return self

        reasons: list[str] = []
        has_description = self.extraction_method != "failed" and any(
            bool(val and val.strip()) for val in (self.vendor, self.invoice_number, self.notes)
        )
        if not has_description:
            reasons.append("missing description")
        if self.total_amount is None or not math.isfinite(self.total_amount) or self.total_amount <= 0:
            reasons.append("missing/invalid amount")
        if not (self.currency and self.currency.strip()):
            reasons.append("missing currency")
        if self.invoice_date is None:
            reasons.append("missing date")

        if reasons:
            self.unreadable = True
            self.unreadable_reasons = reasons
        else:
            self.unreadable = False
            self.unreadable_reasons = []
        return self


class MatchCandidate(BaseModel):
    """A deterministic candidate pairing between an invoice and one or more transactions."""

    invoice_id: str
    transaction_ids: list[str]
    match_type: Literal["one_to_one", "many_to_one"]
    total_transaction_amount: float
    amount_diff: float
    score: float = Field(description="Heuristic similarity score from 0.0 to 1.0")
    reason: str


class TransactionMatch(BaseModel):
    """A confirmed match between one or more bank transactions and an invoice document."""

    transactions: list[BankTransaction]
    invoice: InvoiceDocument
    match_type: Literal["one_to_one", "many_to_one"]
    match_source: Literal["llm", "heuristic"] = "heuristic"
    confidence: Literal["high", "medium", "low"] = "medium"
    rationale: str = ""


class ReconciliationReport(BaseModel):
    """Complete reconciliation output."""

    bank_statement_path: str
    invoices_dir: str = ""
    invoices_dirs: list[str] = Field(default_factory=list)
    model_name: str
    transactions: list[BankTransaction] = Field(default_factory=list)
    invoices: list[InvoiceDocument] = Field(default_factory=list)
    matches: list[TransactionMatch] = Field(default_factory=list)
    unmatched_transactions: list[BankTransaction] = Field(default_factory=list)
    unmatched_invoices: list[InvoiceDocument] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_invoices_dirs(self) -> ReconciliationReport:
        if not self.invoices_dirs and self.invoices_dir:
            self.invoices_dirs = [self.invoices_dir]
        elif self.invoices_dirs and not self.invoices_dir:
            self.invoices_dir = ", ".join(self.invoices_dirs)
        return self
