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


def _text_similarity(txn: BankTransaction, invoices: list[InvoiceDocument]) -> float:
    txn_tokens = _tokenize(txn.description) | _tokenize(txn.reference)
    if not txn_tokens:
        return 0.0
    inv_tokens: set[str] = set()
    for inv in invoices:
        inv_tokens |= _tokenize(inv.vendor) | _tokenize(inv.invoice_number) | _tokenize(inv.filename)
    if not inv_tokens:
        return 0.0

    # Direct invoice number or reference substring bonus
    txn_blob = f"{txn.description} {txn.reference or ''}".lower()
    for inv in invoices:
        if inv.invoice_number and inv.invoice_number.lower() in txn_blob:
            return 1.0

    overlap = len(txn_tokens & inv_tokens)
    return min(1.0, overlap / max(1, min(len(txn_tokens), len(inv_tokens))))


def _date_score(txn: BankTransaction, invoices: list[InvoiceDocument], date_window_days: int) -> float:
    if txn.transaction_date is None:
        return 0.5
    scores: list[float] = []
    for inv in invoices:
        if inv.invoice_date is None:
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


def generate_candidates_for_transaction(
    txn: BankTransaction,
    available_invoices: list[InvoiceDocument],
    amount_tolerance: float = 0.01,
    date_window_days: int = 14,
    max_group_size: int = 5,
) -> list[MatchCandidate]:
    """Find 1-to-1 and 1-to-many invoice match candidates for a transaction."""
    candidates: list[MatchCandidate] = []
    priced_invoices = [inv for inv in available_invoices if inv.total_amount is not None and inv.total_amount > 0]

    # 1-to-1 candidates
    for inv in priced_invoices:
        assert inv.total_amount is not None
        diff = abs(txn.amount - inv.total_amount)
        if diff <= max(amount_tolerance, txn.amount * 0.02):
            amt_score = 1.0 if diff <= amount_tolerance else max(0.0, 1.0 - diff / max(txn.amount, 1.0))
            txt_score = _text_similarity(txn, [inv])
            dt_score = _date_score(txn, [inv], date_window_days)
            score = round(0.55 * amt_score + 0.30 * txt_score + 0.15 * dt_score, 3)
            candidates.append(
                MatchCandidate(
                    transaction_id=txn.transaction_id,
                    invoice_ids=[inv.invoice_id],
                    match_type="one_to_one",
                    total_invoice_amount=round(inv.total_amount, 2),
                    amount_diff=round(diff, 2),
                    score=score,
                    reason=(
                        f"1-to-1 amount diff=${diff:.2f}, text_sim={txt_score:.2f}, date_score={dt_score:.2f}"
                    ),
                )
            )

    # 1-to-many subset-sum candidates
    eligible = [
        inv for inv in priced_invoices
        if inv.total_amount is not None and inv.total_amount <= txn.amount + amount_tolerance
    ]
    # Limit pool size to keep combinations bounded
    eligible.sort(key=lambda i: _text_similarity(txn, [i]), reverse=True)
    eligible = eligible[:25]

    for size in range(2, min(max_group_size, len(eligible)) + 1):
        found_for_size = 0
        for combo in itertools.combinations(eligible, size):
            total = sum(inv.total_amount or 0.0 for inv in combo)
            diff = abs(txn.amount - total)
            if diff <= amount_tolerance:
                txt_score = _text_similarity(txn, list(combo))
                dt_score = _date_score(txn, list(combo), date_window_days)
                score = round(0.50 + 0.35 * txt_score + 0.15 * dt_score - 0.02 * (size - 2), 3)
                candidates.append(
                    MatchCandidate(
                        transaction_id=txn.transaction_id,
                        invoice_ids=[inv.invoice_id for inv in combo],
                        match_type="one_to_many",
                        total_invoice_amount=round(total, 2),
                        amount_diff=round(diff, 2),
                        score=max(0.0, score),
                        reason=(
                            f"1-to-many ({size} invoices) sum=${total:.2f}, diff=${diff:.2f}, "
                            f"text_sim={txt_score:.2f}"
                        ),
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
    transaction_id: str
    invoice_ids: list[str]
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
        transaction_id: str,
        invoice_ids: list[str],
        confidence: str,
        rationale: str,
    ) -> str:
        if transaction_id not in txn_by_id:
            return f"Error: Unknown transaction_id '{transaction_id}'."
        if transaction_id in matched_txn_ids:
            return f"Error: Transaction '{transaction_id}' is already matched."
        if not invoice_ids:
            return "Error: invoice_ids cannot be empty."
        for iid in invoice_ids:
            if iid not in inv_by_id:
                return f"Error: Unknown invoice_id '{iid}'."
            if iid in matched_inv_ids:
                return f"Error: Invoice '{iid}' is already matched to another transaction."

        conf: Literal["high", "medium", "low"] = (
            confidence if confidence in {"high", "medium", "low"} else "medium"  # type: ignore[assignment]
        )
        matched_invs = [inv_by_id[iid] for iid in invoice_ids]
        match_type: Literal["one_to_one", "one_to_many"] = (
            "one_to_one" if len(matched_invs) == 1 else "one_to_many"
        )
        recorded_matches.append(
            TransactionMatch(
                transaction=txn_by_id[transaction_id],
                invoices=matched_invs,
                match_type=match_type,
                confidence=conf,
                rationale=rationale,
            )
        )
        matched_txn_ids.add(transaction_id)
        matched_inv_ids.update(invoice_ids)
        return f"Recorded {match_type} match: {transaction_id} -> {invoice_ids} ({conf})."

    # Single-shot LLM adjudication over precomputed candidate matches
    if transactions and invoices:
        candidate_bundle: list[dict[str, object]] = []
        for txn in transactions:
            cands = generate_candidates_for_transaction(
                txn,
                invoices,
                amount_tolerance=amount_tolerance,
                date_window_days=date_window_days,
                max_group_size=max_group_size,
            )
            if cands:
                candidate_bundle.append(
                    {
                        "transaction": {
                            "transaction_id": txn.transaction_id,
                            "date": str(txn.transaction_date) if txn.transaction_date else None,
                            "description": txn.description,
                            "amount": txn.amount,
                            "reference": txn.reference,
                        },
                        "candidates": [
                            {
                                **c.model_dump(),
                                "invoices": [
                                    {
                                        "invoice_id": iid,
                                        "filename": inv_by_id[iid].filename,
                                        "invoice_number": inv_by_id[iid].invoice_number,
                                        "vendor": inv_by_id[iid].vendor,
                                        "invoice_date": (
                                            str(inv_by_id[iid].invoice_date)
                                            if inv_by_id[iid].invoice_date
                                            else None
                                        ),
                                        "total_amount": inv_by_id[iid].total_amount,
                                    }
                                    for iid in c.invoice_ids
                                    if iid in inv_by_id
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
                        "You are a meticulous financial reconciliation assistant. Review each bank "
                        "transaction and its candidate invoice matches (1-to-1 or 1-to-many). Return "
                        "only confirmed matches where amounts align within tolerance and "
                        "vendor/reference/date evidence supports the match. Never reuse an invoice_id "
                        "across transactions and never force weak matches."
                    ),
                    json.dumps(candidate_bundle),
                )
                for item in decisions.decisions:
                    result = _record_match_internal(
                        item.transaction_id,
                        item.invoice_ids,
                        item.confidence,
                        item.rationale,
                    )
                    if verbose:
                        report_warnings.append(f"[llm] {result}")
            except Exception as exc:
                report_warnings.append(f"LLM reconciliation fell back to deterministic scorer ({exc}).")

        # Deterministic high-confidence fallback if LLM is None or failed
        for txn in [t for t in transactions if t.transaction_id not in matched_txn_ids]:
            available = [i for i in invoices if i.invoice_id not in matched_inv_ids]
            cands = generate_candidates_for_transaction(
                txn,
                available,
                amount_tolerance=amount_tolerance,
                date_window_days=date_window_days,
                max_group_size=max_group_size,
            )
            if cands and cands[0].amount_diff <= amount_tolerance and cands[0].score >= 0.75:
                top = cands[0]
                if all(iid not in matched_inv_ids for iid in top.invoice_ids):
                    _record_match_internal(
                        txn.transaction_id,
                        top.invoice_ids,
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
