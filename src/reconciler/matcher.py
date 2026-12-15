"""Candidate generation and single-shot LangChain + Ollama reconciliation."""

from __future__ import annotations

import itertools
import json
import re
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from reconciler.llm import invoke_structured
from reconciler.models import (
    BankTransaction,
    InvoiceDocument,
    MatchCandidate,
    ReconciliationReport,
    TransactionMatch,
)


def _tokenize(text: str | None) -> set[str]:
    if not text:
        return set()
    return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower()) if t not in {"inc", "llc", "ltd", "corp", "inv", "payment"}}


def _text_similarity(txns: list[BankTransaction], inv: InvoiceDocument) -> float:
    txn_tokens: set[str] = set()
    for txn in txns:
        txn_tokens |= _tokenize(txn.description) | _tokenize(txn.reference)
    if not txn_tokens:
        return 0.0
    inv_tokens = _tokenize(inv.vendor) | _tokenize(inv.invoice_number) | _tokenize(inv.filename)
    if not inv_tokens:
        return 0.0

    # Direct invoice number or reference substring bonus
    if inv.invoice_number:
        inv_num_lower = inv.invoice_number.lower()
        for txn in txns:
            txn_blob = f"{txn.description} {txn.reference or ''}".lower()
            if inv_num_lower in txn_blob:
                return 1.0

    overlap = len(txn_tokens & inv_tokens)
    return min(1.0, overlap / max(1, min(len(txn_tokens), len(inv_tokens))))


def _date_score(txns: list[BankTransaction], inv: InvoiceDocument, date_window_days: int) -> float:
    if inv.invoice_date is None:
        return 0.5
    scores: list[float] = []
    for txn in txns:
        if txn.transaction_date is None:
            scores.append(0.5)
            continue
        delta = (txn.transaction_date - inv.invoice_date).days
        if 0 <= delta <= date_window_days:
            scores.append(1.0)
        elif -3 <= delta < 0:
            scores.append(0.75)
        elif abs(delta) <= date_window_days * 2:
            scores.append(0.4)
        else:
            scores.append(0.1)
    return sum(scores) / len(scores) if scores else 0.5


def _apply_exchange_rate(
    txn: BankTransaction,
    inv_amount: float,
    txn_ccy: str | None,
    inv_ccy: str | None,
) -> tuple[float, str]:
    """Convert a transaction amount into invoice currency using txn.exchange_rate."""
    assert txn.exchange_rate is not None and txn.exchange_rate > 0
    rate = txn.exchange_rate
    mul_val = txn.amount * rate
    div_val = txn.amount / rate

    target = (
        txn.original_amount
        if txn.original_amount is not None and txn.original_amount > 0
        else inv_amount
    )
    use_div = abs(div_val - target) < abs(mul_val - target)

    converted = round(div_val if use_div else mul_val, 2)
    op = "/" if use_div else "*"
    src_label = f" {txn_ccy}" if txn_ccy else ""
    dst_label = f" {inv_ccy}" if inv_ccy else ""
    fx_note = f"fx {txn.amount:.2f}{src_label} {op} {rate:g} = {converted:.2f}{dst_label}"
    return converted, fx_note


def _convert_txn_amount_for_invoice(
    txn: BankTransaction,
    inv: InvoiceDocument,
) -> tuple[float, str | None] | None:
    """Return (amount_in_invoice_currency, fx_note) or None if currencies are incompatible."""
    if inv.total_amount is None or inv.total_amount <= 0 or txn.amount <= 0:
        return None

    txn_ccy = txn.currency.strip().upper() if txn.currency and txn.currency.strip() else None
    inv_ccy = inv.currency.strip().upper() if inv.currency and inv.currency.strip() else None
    orig_ccy = (
        txn.original_currency.strip().upper()
        if txn.original_currency and txn.original_currency.strip()
        else None
    )

    if txn_ccy is not None and inv_ccy is not None:
        if txn_ccy == inv_ccy:
            return round(txn.amount, 2), None
        if orig_ccy is not None and orig_ccy != inv_ccy:
            return None
        if txn.exchange_rate is not None and txn.exchange_rate > 0:
            return _apply_exchange_rate(txn, inv.total_amount, txn_ccy, inv_ccy)
        return None

    # Statement currency unknown
    if txn.exchange_rate is not None and txn.exchange_rate > 0:
        if orig_ccy is not None and inv_ccy is not None:
            if orig_ccy == inv_ccy:
                return _apply_exchange_rate(txn, inv.total_amount, txn_ccy, inv_ccy)
            return round(txn.amount, 2), None
        converted, fx_note = _apply_exchange_rate(txn, inv.total_amount, txn_ccy, inv_ccy)
        if abs(converted - inv.total_amount) < abs(txn.amount - inv.total_amount):
            return converted, fx_note

    return round(txn.amount, 2), None


def generate_candidates_for_invoice(
    inv: InvoiceDocument,
    available_transactions: list[BankTransaction],
    amount_tolerance: float = 0.01,
    date_window_days: int = 14,
    max_group_size: int = 5,
) -> list[MatchCandidate]:
    """Find 1-to-1 and many-to-one transaction match candidates for an invoice."""
    if inv.total_amount is None or inv.total_amount <= 0:
        return []

    inv_amount = round(inv.total_amount, 2)
    candidates: list[MatchCandidate] = []
    priced_txns: list[tuple[BankTransaction, float, str | None]] = []
    for txn in available_transactions:
        converted = _convert_txn_amount_for_invoice(txn, inv)
        if converted is not None:
            priced_txns.append((txn, converted[0], converted[1]))

    # 1-to-1 candidates
    for txn, effective_amount, fx_note in priced_txns:
        diff = abs(inv_amount - effective_amount)
        if diff <= max(amount_tolerance, inv_amount * 0.02):
            amt_score = 1.0 if diff <= amount_tolerance else max(0.0, 1.0 - diff / max(inv_amount, 1.0))
            txt_score = _text_similarity([txn], inv)
            dt_score = _date_score([txn], inv, date_window_days)
            score = round(0.55 * amt_score + 0.30 * txt_score + 0.15 * dt_score, 3)
            reason = f"1-to-1 amount diff={diff:.2f}, text_sim={txt_score:.2f}, date_score={dt_score:.2f}"
            if fx_note:
                reason = f"{reason} ({fx_note})"
            candidates.append(
                MatchCandidate(
                    invoice_id=inv.invoice_id,
                    transaction_ids=[txn.transaction_id],
                    match_type="one_to_one",
                    total_transaction_amount=round(effective_amount, 2),
                    amount_diff=round(diff, 2),
                    score=score,
                    reason=reason,
                )
            )

    # Many-to-one subset-sum candidates (multiple transactions summing to a single invoice)
    eligible = [
        (txn, effective_amount, fx_note)
        for txn, effective_amount, fx_note in priced_txns
        if effective_amount <= inv_amount + amount_tolerance
    ]
    # Limit pool size to keep combinations bounded, prioritizing text match then date proximity
    eligible.sort(
        key=lambda item: (
            _text_similarity([item[0]], inv),
            _date_score([item[0]], inv, date_window_days),
        ),
        reverse=True,
    )
    eligible = eligible[:25]

    for size in range(2, min(max_group_size, len(eligible)) + 1):
        found_for_size = 0
        for combo in itertools.combinations(eligible, size):
            combo_txns = [item[0] for item in combo]
            directions = {t.direction for t in combo_txns if t.direction != "unknown"}
            if len(directions) > 1:
                continue
            total = sum(item[1] for item in combo)
            diff = abs(inv_amount - total)
            if diff <= amount_tolerance:
                txt_score = _text_similarity(combo_txns, inv)
                dt_score = _date_score(combo_txns, inv, date_window_days)
                score = round(0.50 + 0.35 * txt_score + 0.15 * dt_score - 0.02 * (size - 2), 3)
                fx_notes = [item[2] for item in combo if item[2]]
                reason = (
                    f"many-to-one ({size} transactions) sum={total:.2f}, diff={diff:.2f}, "
                    f"text_sim={txt_score:.2f}"
                )
                if fx_notes:
                    reason = f"{reason} ({'; '.join(fx_notes)})"
                candidates.append(
                    MatchCandidate(
                        invoice_id=inv.invoice_id,
                        transaction_ids=[t.transaction_id for t in combo_txns],
                        match_type="many_to_one",
                        total_transaction_amount=round(total, 2),
                        amount_diff=round(diff, 2),
                        score=max(0.0, score),
                        reason=reason,
                    )
                )
                found_for_size += 1
                if found_for_size >= 5:
                    break

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:8]


class _MatchDecisionList(BaseModel):
    decisions: list[_MatchDecisionItem] = Field(default_factory=list)


class _MatchDecisionItem(BaseModel):
    invoice_id: str
    transaction_ids: list[str]
    confidence: Literal["high", "medium", "low"] = "medium"
    rationale: str


_MatchDecisionList.model_rebuild()


def reconcile(
    transactions: list[BankTransaction],
    invoices: list[InvoiceDocument],
    bank_statement_path: str,
    invoices_dir: str,
    model_name: str,
    llm: BaseChatModel | None = None,
    amount_tolerance: float = 0.01,
    date_window_days: int = 14,
    max_group_size: int = 5,
    warnings: list[str] | None = None,
    verbose: bool = False,
) -> ReconciliationReport:
    """Run the LangChain + Ollama reconciliation agent and produce a ReconciliationReport."""
    report_warnings = list(warnings or [])
    txn_by_id = {t.transaction_id: t for t in transactions}
    inv_by_id = {i.invoice_id: i for i in invoices}

    matched_txn_ids: set[str] = set()
    matched_inv_ids: set[str] = set()
    recorded_matches: list[TransactionMatch] = []

    def _record_match_internal(
        invoice_id: str,
        transaction_ids: list[str],
        confidence: str,
        rationale: str,
    ) -> str:
        if invoice_id not in inv_by_id:
            return f"Error: Unknown invoice_id '{invoice_id}'."
        if invoice_id in matched_inv_ids:
            return f"Error: Invoice '{invoice_id}' is already matched."
        if not transaction_ids:
            return "Error: transaction_ids cannot be empty."
        if len(set(transaction_ids)) != len(transaction_ids):
            return f"Error: Duplicate transaction_id in '{transaction_ids}'."
        for tid in transaction_ids:
            if tid not in txn_by_id:
                return f"Error: Unknown transaction_id '{tid}'."
            if tid in matched_txn_ids:
                return f"Error: Transaction '{tid}' is already matched to another invoice."

        conf: Literal["high", "medium", "low"] = (
            confidence if confidence in {"high", "medium", "low"} else "medium"  # type: ignore[assignment]
        )
        matched_txns = [txn_by_id[tid] for tid in transaction_ids]
        match_type: Literal["one_to_one", "many_to_one"] = (
            "one_to_one" if len(matched_txns) == 1 else "many_to_one"
        )
        recorded_matches.append(
            TransactionMatch(
                transactions=matched_txns,
                invoice=inv_by_id[invoice_id],
                match_type=match_type,
                confidence=conf,
                rationale=rationale,
            )
        )
        matched_inv_ids.add(invoice_id)
        matched_txn_ids.update(transaction_ids)
        return f"Recorded {match_type} match: {transaction_ids} -> {invoice_id} ({conf})."

    # Single-shot LLM adjudication over precomputed candidate matches
    if transactions and invoices:
        candidate_bundle: list[dict[str, object]] = []
        for inv in invoices:
            cands = generate_candidates_for_invoice(
                inv,
                transactions,
                amount_tolerance=amount_tolerance,
                date_window_days=date_window_days,
                max_group_size=max_group_size,
            )
            if cands:
                candidate_bundle.append(
                    {
                        "invoice": {
                            "invoice_id": inv.invoice_id,
                            "filename": inv.filename,
                            "invoice_number": inv.invoice_number,
                            "vendor": inv.vendor,
                            "invoice_date": str(inv.invoice_date) if inv.invoice_date else None,
                            "total_amount": inv.total_amount,
                            "currency": inv.currency,
                        },
                        "candidates": [
                            {
                                **c.model_dump(),
                                "transactions": [
                                    {
                                        "transaction_id": tid,
                                        "date": (
                                            str(txn_by_id[tid].transaction_date)
                                            if txn_by_id[tid].transaction_date
                                            else None
                                        ),
                                        "description": txn_by_id[tid].description,
                                        "amount": txn_by_id[tid].amount,
                                        "currency": txn_by_id[tid].currency,
                                        "exchange_rate": txn_by_id[tid].exchange_rate,
                                        "original_amount": txn_by_id[tid].original_amount,
                                        "original_currency": txn_by_id[tid].original_currency,
                                        "reference": txn_by_id[tid].reference,
                                    }
                                    for tid in c.transaction_ids
                                    if tid in txn_by_id
                                ],
                            }
                            for c in cands[:3]
                        ],
                    }
                )

        if candidate_bundle and llm is not None:
            try:
                decisions = invoke_structured(
                    llm,
                    _MatchDecisionList,
                    (
                        "You are a meticulous financial reconciliation assistant. Review each invoice "
                        "and its candidate bank transaction matches (1-to-1 or many-to-one, where "
                        "multiple transactions sum to a single invoice). Candidate totals are already "
                        "converted into the invoice currency when an exchange_rate was parsed from "
                        "the transaction description. Return only confirmed matches where amounts "
                        "align within tolerance and vendor/reference/date evidence supports the "
                        "match. Never reuse a transaction_id across invoices and never force weak "
                        "matches."
                    ),
                    json.dumps(candidate_bundle),
                )
                for item in decisions.decisions:
                    result = _record_match_internal(
                        item.invoice_id,
                        item.transaction_ids,
                        item.confidence,
                        item.rationale,
                    )
                    if verbose:
                        report_warnings.append(f"[llm] {result}")
            except Exception as exc:
                report_warnings.append(f"LLM reconciliation fell back to deterministic scorer ({exc}).")

        # Deterministic high-confidence fallback if LLM is None or failed
        for inv in [i for i in invoices if i.invoice_id not in matched_inv_ids]:
            available = [t for t in transactions if t.transaction_id not in matched_txn_ids]
            cands = generate_candidates_for_invoice(
                inv,
                available,
                amount_tolerance=amount_tolerance,
                date_window_days=date_window_days,
                max_group_size=max_group_size,
            )
            if cands and cands[0].amount_diff <= amount_tolerance and cands[0].score >= 0.75:
                top = cands[0]
                if all(tid not in matched_txn_ids for tid in top.transaction_ids):
                    _record_match_internal(
                        inv.invoice_id,
                        top.transaction_ids,
                        "high" if top.score >= 0.85 else "medium",
                        f"Matched by deterministic scorer ({top.reason}).",
                    )

    unmatched_txns = [t for t in transactions if t.transaction_id not in matched_txn_ids]
    unmatched_invs = [i for i in invoices if i.invoice_id not in matched_inv_ids]

    return ReconciliationReport(
        bank_statement_path=bank_statement_path,
        invoices_dir=invoices_dir,
        model_name=model_name,
        transactions=transactions,
        invoices=invoices,
        matches=recorded_matches,
        unmatched_transactions=unmatched_txns,
        unmatched_invoices=unmatched_invs,
        warnings=report_warnings,
    )
