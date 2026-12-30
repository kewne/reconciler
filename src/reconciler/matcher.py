"""Candidate generation and batched LangChain + Ollama reconciliation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
import itertools
import json
import re
import unicodedata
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

_TOKEN_STOPWORDS = {
    "inc",
    "llc",
    "ltd",
    "corp",
    "inv",
    "payment",
    "lda",
    "sa",
    "unipessoal",
    "sociedade",
    "fatura",
    "factura",
    "recibo",
    "extrato",
    "invoice",
    "receipt",
    "pdf",
    "eur",
    "usd",
    "gbp",
    "pag",
    "pagamento",
    "compra",
    "cartao",
    "trf",
    "transf",
    "transferencia",
    "debito",
    "credito",
    "cobranca",
    "servicos",
    "servico",
    "sepa",
    "dd",
}


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _tokenize(text: str | None) -> set[str]:
    if not text:
        return set()
    ascii_lower = _strip_accents(text).lower()
    tokens: set[str] = set()
    for token in re.findall(r"[a-z0-9]{2,}", ascii_lower):
        if token in _TOKEN_STOPWORDS:
            continue
        # Ignore 2-digit day/month fragments and 4-digit years from filenames/descriptions
        if token.isdigit() and (len(token) == 2 or (len(token) == 4 and 2000 <= int(token) <= 2099)):
            continue
        tokens.add(token)
    return tokens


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
        inv_num_lower = _strip_accents(inv.invoice_number).lower()
        for txn in txns:
            txn_blob = _strip_accents(f"{txn.description} {txn.reference or ''}").lower()
            if inv_num_lower in txn_blob:
                return 1.0

    overlap = len(txn_tokens & inv_tokens)
    return min(1.0, overlap / max(1, min(len(txn_tokens), len(inv_tokens))))


def _single_date_score(txn_date: date, ref_date: date, date_window_days: int) -> float:
    delta = (txn_date - ref_date).days
    if 0 <= delta <= date_window_days:
        return 1.0
    if -3 <= delta < 0:
        return 0.85
    if -31 <= delta < -3:
        # Monthly/end-of-month billing statements often post charges earlier in the same month
        return 0.65
    if date_window_days < delta <= max(date_window_days * 2, 35):
        return 0.6
    if abs(delta) <= max(date_window_days * 3, 45):
        return 0.35
    return 0.1


def _date_score(txns: list[BankTransaction], inv: InvoiceDocument, date_window_days: int) -> float:
    ref_dates = [d for d in (inv.invoice_date, inv.due_date) if d is not None]
    if not ref_dates:
        return 0.5
    scores: list[float] = []
    for txn in txns:
        if txn.transaction_date is None:
            scores.append(0.5)
            continue
        scores.append(max(_single_date_score(txn.transaction_date, ref, date_window_days) for ref in ref_dates))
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
            if diff <= amount_tolerance:
                amt_score = 1.0
            else:
                amt_score = max(0.0, 0.70 - (diff / max(inv_amount, 1.0)) * 10.0)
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

    # Many-to-one subset-sum candidates (multiple transactions summing to a single invoice).
    # Exclude transactions that already match inv_amount on their own so a 0.01 fee can't
    # attach itself to an exact 1-to-1 transaction within amount_tolerance.
    eligible = [
        (txn, effective_amount, fx_note)
        for txn, effective_amount, fx_note in priced_txns
        if effective_amount < inv_amount - amount_tolerance
    ]
    # Limit pool size to keep combinations bounded, prioritizing text match then date proximity
    eligible.sort(
        key=lambda item: (
            _text_similarity([item[0]], inv),
            _date_score([item[0]], inv, date_window_days),
            item[1],
        ),
        reverse=True,
    )

    for size in range(2, min(max_group_size, len(eligible)) + 1):
        pool = eligible[:35] if size <= 3 else eligible[:25]
        found_for_size = 0
        for combo in itertools.combinations(pool, size):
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

    # Prioritize exact-amount candidates (and smallest diff) over approximate ones,
    # preferring 1-to-1 matches over many-to-one combinations, then highest score
    candidates.sort(
        key=lambda c: (
            c.amount_diff > amount_tolerance,
            round(c.amount_diff, 2),
            c.match_type != "one_to_one",
            -c.score,
        )
    )
    return candidates[:8]


class _MatchDecisionList(BaseModel):
    decisions: list[_MatchDecisionItem] = Field(default_factory=list)


class _MatchDecisionItem(BaseModel):
    invoice_id: str
    transaction_ids: list[str]
    confidence: Literal["high", "medium", "low"] = "medium"
    rationale: str


_MatchDecisionList.model_rebuild()


def _batch_candidate_bundle(
    entries: list[dict[str, object]],
    max_items: int = 4,
    max_chars: int = 5500,
) -> list[list[dict[str, object]]]:
    """Split candidate entries into bounded batches that fit comfortably inside num_ctx=4096."""
    batches: list[list[dict[str, object]]] = []
    current: list[dict[str, object]] = []
    current_chars = 2  # "[]"

    for entry in entries:
        entry_chars = len(json.dumps(entry)) + 2
        if current and (len(current) >= max_items or current_chars + entry_chars > max_chars):
            batches.append(current)
            current = [entry]
            current_chars = 2 + entry_chars
        else:
            current.append(entry)
            current_chars += entry_chars

    if current:
        batches.append(current)
    return batches


def reconcile(
    transactions: list[BankTransaction],
    invoices: list[InvoiceDocument],
    bank_statement_path: str,
    invoices_dir: str | Sequence[str],
    model_name: str,
    llm: BaseChatModel | None = None,
    amount_tolerance: float = 0.01,
    date_window_days: int = 14,
    max_group_size: int = 5,
    warnings: list[str] | None = None,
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
        match_source: Literal["llm", "heuristic"],
    ) -> str:
        if invoice_id not in inv_by_id:
            return f"Error: Unknown invoice_id '{invoice_id}'."
        if inv_by_id[invoice_id].unreadable:
            return f"Error: Invoice '{invoice_id}' is marked unreadable and cannot be matched."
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
                match_source=match_source,
                confidence=conf,
                rationale=rationale,
            )
        )
        matched_inv_ids.add(invoice_id)
        matched_txn_ids.update(transaction_ids)
        return f"Recorded {match_type} match: {transaction_ids} -> {invoice_id} ({conf})."

    readable_invoices = [i for i in invoices if not i.unreadable]

    # Batched LLM adjudication over precomputed candidate matches
    if transactions and readable_invoices:
        candidate_bundle: list[dict[str, object]] = []
        for inv in readable_invoices:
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
                            "due_date": str(inv.due_date) if inv.due_date else None,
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
            system_prompt = (
                "You are a meticulous financial reconciliation assistant. Review each invoice "
                "and its candidate bank transaction matches (1-to-1 or many-to-one, where "
                "multiple transactions sum to a single invoice). Candidate totals are already "
                "converted into the invoice currency when an exchange_rate was parsed from "
                "the transaction description. An exact amount match within tolerance on a "
                "plausible date is strong evidence of a match even when the bank description "
                "uses generic payment labels (e.g. PAG SERVICOS, DEBITO DIRETO, COMPRA CARTAO, "
                "TRF SEPA) or a trade/merchant name that differs from the legal vendor name on "
                "the invoice. Prefer exact 1-to-1 matches over many-to-one combinations whenever "
                "an individual transaction matches an invoice amount within tolerance. Return all "
                "confirmed matches where amounts align within tolerance, "
                "never reuse a transaction_id across invoices, and never force weak or "
                "conflicting matches."
            )
            for batch in _batch_candidate_bundle(candidate_bundle):
                # Filter out candidates whose transactions were already claimed by an earlier batch
                filtered_batch: list[dict[str, object]] = []
                for entry in batch:
                    avail_cands = [
                        cand
                        for cand in entry["candidates"]  # type: ignore[index]
                        if all(tid not in matched_txn_ids for tid in cand["transaction_ids"])
                    ]
                    if avail_cands:
                        filtered_batch.append({"invoice": entry["invoice"], "candidates": avail_cands})
                if not filtered_batch:
                    continue
                try:
                    decisions = invoke_structured(
                        llm,
                        _MatchDecisionList,
                        system_prompt,
                        json.dumps(filtered_batch),
                    )
                    for item in decisions.decisions:
                        _record_match_internal(
                            item.invoice_id,
                            item.transaction_ids,
                            item.confidence,
                            item.rationale,
                            match_source="llm",
                        )
                except Exception as exc:
                    report_warnings.append(f"LLM reconciliation fell back to deterministic scorer ({exc}).")

        # Deterministic fallback for invoices still unmatched after LLM adjudication (or when llm is None)
        remaining_invs = [i for i in readable_invoices if i.invoice_id not in matched_inv_ids]
        available_txns = [t for t in transactions if t.transaction_id not in matched_txn_ids]

        # Precompute exact candidates across remaining invoices to detect competing claims
        exact_by_inv: dict[str, list[MatchCandidate]] = {}
        txn_claim_counts: dict[str, int] = {}
        one_to_one_claim_counts: dict[str, int] = {}
        for inv in remaining_invs:
            cands = generate_candidates_for_invoice(
                inv,
                available_txns,
                amount_tolerance=amount_tolerance,
                date_window_days=date_window_days,
                max_group_size=max_group_size,
            )
            exact = [c for c in cands if c.amount_diff <= amount_tolerance]
            if exact:
                exact_by_inv[inv.invoice_id] = exact
                seen_tids = {tid for c in exact for tid in c.transaction_ids}
                for tid in seen_tids:
                    txn_claim_counts[tid] = txn_claim_counts.get(tid, 0) + 1
                seen_one_to_one_tids = {
                    tid
                    for c in exact
                    if c.match_type == "one_to_one"
                    for tid in c.transaction_ids
                }
                for tid in seen_one_to_one_tids:
                    one_to_one_claim_counts[tid] = one_to_one_claim_counts.get(tid, 0) + 1

        # Process invoices with exact 1-to-1 candidates before many-to-one, then highest-scoring first
        ordered_remaining = sorted(
            [i for i in remaining_invs if i.invoice_id in exact_by_inv],
            key=lambda i: (
                exact_by_inv[i.invoice_id][0].match_type != "one_to_one",
                -exact_by_inv[i.invoice_id][0].score,
            ),
        )

        for inv in ordered_remaining:
            if inv.invoice_id in matched_inv_ids:
                continue
            available = [t for t in transactions if t.transaction_id not in matched_txn_ids]
            cands = generate_candidates_for_invoice(
                inv,
                available,
                amount_tolerance=amount_tolerance,
                date_window_days=date_window_days,
                max_group_size=max_group_size,
            )
            exact_cands = [c for c in cands if c.amount_diff <= amount_tolerance]
            if not exact_cands:
                continue

            top = exact_cands[0]
            if not all(tid not in matched_txn_ids for tid in top.transaction_ids):
                continue

            if top.score >= 0.75:
                _record_match_internal(
                    inv.invoice_id,
                    top.transaction_ids,
                    "high" if top.score >= 0.85 else "medium",
                    f"Matched by deterministic scorer ({top.reason}).",
                    match_source="heuristic",
                )
                continue

            exact_one_to_one = [c for c in exact_cands if c.match_type == "one_to_one"]
            if top.match_type == "one_to_one":
                tid = top.transaction_ids[0]
                txn = txn_by_id[tid]
                dt_score = _date_score([txn], inv, date_window_days)
                if (
                    len(exact_one_to_one) == 1
                    and one_to_one_claim_counts.get(tid, 0) == 1
                    and dt_score >= 0.35
                ):
                    _record_match_internal(
                        inv.invoice_id,
                        top.transaction_ids,
                        "high" if top.score >= 0.80 else "medium",
                        f"Matched by deterministic exact-amount fallback ({top.reason}).",
                        match_source="heuristic",
                    )
                    continue
                if (
                    len(exact_one_to_one) > 1
                    and top.score >= 0.65
                    and (top.score - exact_one_to_one[1].score) >= 0.15
                ):
                    _record_match_internal(
                        inv.invoice_id,
                        top.transaction_ids,
                        "medium",
                        f"Matched by deterministic scorer over runner-up ({top.reason}).",
                        match_source="heuristic",
                    )
                    continue
            elif not exact_one_to_one:
                # Cohesive exact many-to-one fallback when no 1-to-1 exact match exists
                combo_txns = [txn_by_id[tid] for tid in top.transaction_ids]
                uncontested = all(txn_claim_counts.get(tid, 0) == 1 for tid in top.transaction_ids)
                dt_score = _date_score(combo_txns, inv, date_window_days)
                txt_score = _text_similarity(combo_txns, inv)
                same_day = (
                    len({t.transaction_date for t in combo_txns if t.transaction_date is not None}) == 1
                    and all(t.transaction_date is not None for t in combo_txns)
                )
                same_desc = len({t.description.strip().lower() for t in combo_txns if t.description.strip()}) == 1
                if uncontested and (
                    top.score >= 0.65
                    or (txt_score > 0 and dt_score >= 0.35)
                    or ((same_day or same_desc) and dt_score >= 0.65)
                ):
                    _record_match_internal(
                        inv.invoice_id,
                        top.transaction_ids,
                        "medium",
                        f"Matched by deterministic many-to-one fallback ({top.reason}).",
                        match_source="heuristic",
                    )

    unmatched_txns = [t for t in transactions if t.transaction_id not in matched_txn_ids]
    unmatched_invs = [i for i in invoices if i.invoice_id not in matched_inv_ids]

    # Add concise diagnostic warnings for unmatched invoices that have actionable causes
    for inv in unmatched_invs:
        if inv.unreadable:
            reasons = ", ".join(inv.unreadable_reasons) or "incomplete extraction"
            report_warnings.append(
                f"{inv.invoice_id} ({inv.filename}): unreadable — {reasons}."
            )
            continue
        if inv.total_amount is None or inv.total_amount <= 0:
            report_warnings.append(
                f"{inv.invoice_id} ({inv.filename}): unmatched — no valid total_amount was extracted."
            )
            continue
        inv_amount = round(inv.total_amount, 2)
        compat_exact = [
            c
            for c in generate_candidates_for_invoice(
                inv,
                unmatched_txns,
                amount_tolerance=amount_tolerance,
                date_window_days=date_window_days,
                max_group_size=max_group_size,
            )
            if c.amount_diff <= amount_tolerance
        ]
        if compat_exact:
            report_warnings.append(
                f"{inv.invoice_id} ({inv.filename}): unmatched — {len(compat_exact)} exact-amount candidate(s) "
                f"found but ambiguous or outside confidence threshold."
            )
            continue
        raw_amount_hits = [
            t
            for t in unmatched_txns
            if abs(t.amount - inv_amount) <= amount_tolerance
            and t.currency
            and inv.currency
            and t.currency.upper() != inv.currency.upper()
        ]
        if raw_amount_hits:
            stmt_ccys = sorted({t.currency.upper() for t in raw_amount_hits if t.currency})
            report_warnings.append(
                f"{inv.invoice_id} ({inv.filename}): unmatched — currency mismatch "
                f"(invoice={inv.currency}, matching-amount statement transaction(s) in {', '.join(stmt_ccys)} "
                f"without exchange rate)."
            )

    normalized_dirs = [invoices_dir] if isinstance(invoices_dir, str) else [str(d) for d in invoices_dir]

    return ReconciliationReport(
        bank_statement_path=bank_statement_path,
        invoices_dir=", ".join(normalized_dirs),
        invoices_dirs=normalized_dirs,
        model_name=model_name,
        transactions=transactions,
        invoices=invoices,
        matches=recorded_matches,
        unmatched_transactions=unmatched_txns,
        unmatched_invoices=unmatched_invs,
        warnings=report_warnings,
    )
