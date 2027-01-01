"""Extract and normalize transactions from an Excel bank statement."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from reconciler.llm import invoke_structured, parse_flexible_amount, parse_flexible_date
from reconciler.models import BankTransaction


class StatementColumnMapping(BaseModel):
    """LLM-inferred mapping of Excel columns to transaction fields."""

    date_col: str | None = Field(default=None, description="Column name for transaction/posting date")
    description_col: str | None = Field(default=None, description="Column name for transaction description/memo")
    amount_col: str | None = Field(default=None, description="Single signed amount column, if present")
    debit_col: str | None = Field(default=None, description="Debit / withdrawal / payment column, if separate")
    credit_col: str | None = Field(default=None, description="Credit / deposit column, if separate")
    reference_col: str | None = Field(default=None, description="Reference, check number, or transaction ID column")
    currency_col: str | None = Field(default=None, description="Currency column if present")
    default_currency: str | None = Field(
        default=None,
        description="Default 3-letter currency code for the statement, if identifiable",
    )


_COMMON_CURRENCIES = (
    "USD|EUR|GBP|CHF|CAD|AUD|JPY|SEK|NOK|DKK|PLN|BRL|MXN|CNY|HKD|SGD|NZD|"
    "INR|ZAR|TRY|CZK|HUF|RON|ILS|AED|SAR|KRW|TWD|THB|MYR|IDR|PHP|COP|CLP|ARS|PEN|ISK|BGN"
)

_EXCHANGE_RATE_RE = re.compile(
    r"\b(?:(?:tx\.?\s*|taxa\s*(?:de\s*)?)?c[aâ]mbio|"
    r"(?:exchange|exch\.?|fx|conversion)\s*rate|"
    r"fx|rate)\s*[:=@]?\s*(\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)

_AMOUNT_BEFORE_CCY_RE = re.compile(
    rf"(?<!\d)(\d{{1,3}}(?:[.,]\d{{3}})*[.,]\d{{2}}|\d+(?:[.,]\d{{1,2}})?)\s*({_COMMON_CURRENCIES})\b",
    re.IGNORECASE,
)

_CCY_BEFORE_AMOUNT_RE = re.compile(
    rf"\b({_COMMON_CURRENCIES})\s*(\d{{1,3}}(?:[.,]\d{{3}})*[.,]\d{{2}}|\d+(?:[.,]\d{{1,2}})?)(?!\d)",
    re.IGNORECASE,
)


def _parse_exchange_rate_value(raw: str) -> float | None:
    """Parse a positive exchange rate string, treating European decimal commas properly."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        if cleaned.count(",") > 1:
            return None
        cleaned = cleaned.replace(",", ".")
    try:
        rate = float(cleaned)
    except ValueError:
        return None
    return rate if rate > 0 else None


def extract_fx_from_description(
    description: str,
    statement_currency: str | None = None,
) -> tuple[float | None, float | None, str | None]:
    """Extract (exchange_rate, original_amount, original_currency) from a transaction description."""
    if not description:
        return None, None, None

    exchange_rate: float | None = None
    rate_match = _EXCHANGE_RATE_RE.search(description)
    if rate_match:
        exchange_rate = _parse_exchange_rate_value(rate_match.group(1))

    original_amount: float | None = None
    original_currency: str | None = None
    stmt_ccy = statement_currency.strip().upper() if statement_currency and statement_currency.strip() else None

    for pattern, amt_group, ccy_group in (
        (_AMOUNT_BEFORE_CCY_RE, 1, 2),
        (_CCY_BEFORE_AMOUNT_RE, 2, 1),
    ):
        for match in pattern.finditer(description):
            ccy = match.group(ccy_group).upper()
            if stmt_ccy is not None and ccy == stmt_ccy:
                continue
            if stmt_ccy is None and exchange_rate is None:
                continue
            parsed_amt = parse_flexible_amount(match.group(amt_group))
            if parsed_amt is not None and parsed_amt > 0:
                original_amount = round(abs(parsed_amt), 2)
                original_currency = ccy
                break
        if original_currency is not None:
            break

    return exchange_rate, original_amount, original_currency


def _find_header_row(df_raw: pd.DataFrame) -> int:
    """Heuristically locate the header row index in a raw Excel sheet."""
    keywords = {
        "date",
        "data",
        "posting",
        "description",
        "descrição",
        "descricao",
        "descritivo",
        "memo",
        "details",
        "payee",
        "amount",
        "montante",
        "valor",
        "importância",
        "importancia",
        "debit",
        "débito",
        "debito",
        "credit",
        "crédito",
        "credito",
        "withdrawal",
        "deposit",
        "balance",
        "saldo",
        "reference",
        "referência",
        "referencia",
        "movimento",
    }
    best_idx = 0
    best_score = -1
    for idx in range(min(len(df_raw), 25)):
        row_vals = [str(v).strip().lower() for v in df_raw.iloc[idx].tolist() if pd.notna(v)]
        if len(row_vals) < 2:
            continue
        score = sum(1 for v in row_vals if any(kw in v for kw in keywords))
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx if best_score > 0 else 0


def _heuristic_column_mapping(columns: list[str]) -> StatementColumnMapping:
    """Fallback column mapper based on common bank statement header names (EN/PT)."""
    lowered = {col: col.strip().lower() for col in columns}
    used: set[str] = set()

    def pick(*candidates: str, exclude_substrings: tuple[str, ...] = ()) -> str | None:
        def eligible(col: str, low: str) -> bool:
            return col not in used and not any(ex in low for ex in exclude_substrings)

        for cand in candidates:
            for col, low in lowered.items():
                if eligible(col, low) and cand == low:
                    used.add(col)
                    return col
        for cand in candidates:
            for col, low in lowered.items():
                if eligible(col, low) and cand in low:
                    used.add(col)
                    return col
        return None

    date_col = pick(
        "transaction date",
        "posting date",
        "post date",
        "data operação",
        "data operacao",
        "data mov.",
        "data mov",
        "data movimento",
        "data valor",
        "data",
        "date",
    )
    description_col = pick(
        "description",
        "descrição",
        "descricao",
        "descritivo",
        "memo",
        "details",
        "payee",
        "merchant",
        "narrative",
        "movimento",
    )
    debit_col = pick("debit", "débito", "debito", "withdrawal", "payment", "outflow", "saída", "saida")
    credit_col = pick("credit", "crédito", "credito", "deposit", "inflow", "entrada")
    amount_col = pick(
        "amount",
        "net amount",
        "montante",
        "valor",
        "importância",
        "importancia",
        "value",
        exclude_substrings=("data", "date"),
    )
    reference_col = pick(
        "reference",
        "referência",
        "referencia",
        "ref",
        "check",
        "documento",
        "doc",
        "transaction id",
        "txn id",
    )
    currency_col = pick("currency", "moeda", "divisa", "ccy")

    return StatementColumnMapping(
        date_col=date_col,
        description_col=description_col,
        amount_col=amount_col,
        debit_col=debit_col,
        credit_col=credit_col,
        reference_col=reference_col,
        currency_col=currency_col,
    )


def _infer_column_mapping(llm: BaseChatModel | None, df: pd.DataFrame) -> StatementColumnMapping:
    """Use the LLM to map Excel columns, falling back to heuristics if needed."""
    columns = [str(c) for c in df.columns]
    heuristic = _heuristic_column_mapping(columns)
    if llm is None:
        return heuristic

    sample_rows = df.head(5).fillna("").to_dict(orient="records")
    system_prompt = (
        "You are a financial data parser. Given Excel column names and sample rows from a bank statement, "
        "identify which exact column names correspond to date, description, amount (or separate debit/credit), "
        "reference, and currency. Use exact column names from the input, or null if absent."
    )
    user_prompt = (
        f"Columns: {json.dumps(columns)}\n"
        f"Sample rows: {json.dumps(sample_rows, default=str)}"
    )
    try:
        mapping = invoke_structured(llm, StatementColumnMapping, system_prompt, user_prompt)
        # Validate that returned column names actually exist in df
        col_set = set(columns)

        def valid(col: str | None) -> str | None:
            return col if col in col_set else None

        amount_col = valid(mapping.amount_col)
        debit_col = valid(mapping.debit_col)
        credit_col = valid(mapping.credit_col)
        if not amount_col and not debit_col and not credit_col:
            amount_col = heuristic.amount_col
            debit_col = heuristic.debit_col
            credit_col = heuristic.credit_col

        inferred_currency = (
            mapping.default_currency.strip().upper()
            if mapping.default_currency and mapping.default_currency.strip()
            else None
        )

        return StatementColumnMapping(
            date_col=valid(mapping.date_col) or heuristic.date_col,
            description_col=valid(mapping.description_col) or heuristic.description_col,
            amount_col=amount_col,
            debit_col=debit_col,
            credit_col=credit_col,
            reference_col=valid(mapping.reference_col) if mapping.reference_col is not None else None,
            currency_col=valid(mapping.currency_col) if mapping.currency_col is not None else None,
            default_currency=inferred_currency,
        )
    except Exception:
        return heuristic


def extract_bank_transactions(
    excel_path: str | Path,
    llm: BaseChatModel | None = None,
    default_currency: str | None = None,
) -> tuple[list[BankTransaction], list[str]]:
    """Load an Excel bank statement and return normalized BankTransaction records and warnings."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Bank statement file not found: {path}")
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Unsupported bank statement format '{path.suffix}': only .xlsx files are supported.")

    fallback_currency = (
        default_currency.strip().upper()
        if default_currency and default_currency.strip()
        else None
    )

    warnings: list[str] = []
    excel_file = pd.ExcelFile(path, engine="openpyxl")
    all_transactions: list[BankTransaction] = []
    txn_counter = 1

    for sheet_name in excel_file.sheet_names:
        df_raw = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
        if df_raw.empty:
            continue

        header_idx = _find_header_row(df_raw)
        df = pd.read_excel(excel_file, sheet_name=sheet_name, header=header_idx)
        df = df.dropna(how="all")
        df.columns = [str(c).strip() for c in df.columns]
        if df.empty:
            continue

        mapping = _infer_column_mapping(llm, df)
        if not mapping.amount_col and not (mapping.debit_col or mapping.credit_col):
            warnings.append(f"Sheet '{sheet_name}': could not identify an amount/debit/credit column; skipped.")
            continue

        header_row_1based = header_idx + 1
        for row_idx, row in df.iterrows():
            raw_dict: dict[str, Any] = {
                str(k): (None if pd.isna(v) else v) for k, v in row.to_dict().items()
            }
            desc_val = raw_dict.get(mapping.description_col) if mapping.description_col else None
            description = str(desc_val).strip() if desc_val is not None else ""
            if description.lower() in {
                "total",
                "totais",
                "ending balance",
                "opening balance",
                "balance forward",
                "saldo inicial",
                "saldo final",
                "saldo disponível",
                "saldo contabilístico",
                "a transportar",
                "transporte",
            }:
                continue

            txn_date = parse_flexible_date(raw_dict.get(mapping.date_col)) if mapping.date_col else None

            raw_amount: float | None = None
            direction: str = "unknown"

            if mapping.amount_col and raw_dict.get(mapping.amount_col) is not None:
                parsed = parse_flexible_amount(raw_dict.get(mapping.amount_col))
                if parsed is not None:
                    raw_amount = parsed
                    direction = "debit" if parsed < 0 else "credit" if parsed > 0 else "unknown"
            if raw_amount is None and (mapping.debit_col or mapping.credit_col):
                debit_val = parse_flexible_amount(raw_dict.get(mapping.debit_col)) if mapping.debit_col else None
                credit_val = parse_flexible_amount(raw_dict.get(mapping.credit_col)) if mapping.credit_col else None
                if debit_val is not None and debit_val != 0:
                    raw_amount = -abs(debit_val)
                    direction = "debit"
                elif credit_val is not None and credit_val != 0:
                    raw_amount = abs(credit_val)
                    direction = "credit"

            if raw_amount is None:
                continue
            if not description and txn_date is None:
                continue

            ref_val = raw_dict.get(mapping.reference_col) if mapping.reference_col else None
            ccy_val = raw_dict.get(mapping.currency_col) if mapping.currency_col else None
            row_currency = str(ccy_val).strip().upper() if ccy_val is not None and str(ccy_val).strip() else None
            currency = row_currency or mapping.default_currency or fallback_currency
            exchange_rate, original_amount, original_currency = extract_fx_from_description(
                description,
                statement_currency=currency,
            )

            all_transactions.append(
                BankTransaction(
                    transaction_id=f"TXN-{txn_counter:03d}",
                    transaction_date=txn_date,
                    description=description or "(no description)",
                    amount=round(abs(raw_amount), 2),
                    raw_amount=round(raw_amount, 2),
                    direction=direction,  # type: ignore[arg-type]
                    currency=currency,
                    exchange_rate=exchange_rate,
                    original_amount=original_amount,
                    original_currency=original_currency,
                    reference=str(ref_val).strip() if ref_val is not None else None,
                    source_sheet=sheet_name,
                    source_header_row=header_row_1based,
                    source_row=header_row_1based + 1 + int(row_idx),
                    raw_row=raw_dict,
                )
            )
            txn_counter += 1

    return all_transactions, warnings
