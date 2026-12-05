"""Extract and normalize transactions from an Excel bank statement."""

from __future__ import annotations

import json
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
    default_currency: str = Field(default="USD", description="Default 3-letter currency code for the statement")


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

    def pick(*candidates: str) -> str | None:
        for cand in candidates:
            for col, low in lowered.items():
                if cand == low:
                    return col
        for cand in candidates:
            for col, low in lowered.items():
                if cand in low:
                    return col
        return None

    return StatementColumnMapping(
        date_col=pick(
            "transaction date",
            "posting date",
            "post date",
            "data mov.",
            "data mov",
            "data movimento",
            "data valor",
            "data",
            "date",
        ),
        description_col=pick(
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
        ),
        amount_col=pick(
            "amount",
            "net amount",
            "montante",
            "valor",
            "importância",
            "importancia",
            "value",
        ),
        debit_col=pick("debit", "débito", "debito", "withdrawal", "payment", "outflow", "saída", "saida"),
        credit_col=pick("credit", "crédito", "credito", "deposit", "inflow", "entrada"),
        reference_col=pick("reference", "referência", "referencia", "ref", "check", "documento", "doc", "transaction id", "txn id"),
        currency_col=pick("currency", "moeda", "divisa", "ccy"),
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
        return StatementColumnMapping(
            date_col=mapping.date_col if mapping.date_col in col_set else heuristic.date_col,
            description_col=mapping.description_col if mapping.description_col in col_set else heuristic.description_col,
            amount_col=mapping.amount_col if mapping.amount_col in col_set else heuristic.amount_col,
            debit_col=mapping.debit_col if mapping.debit_col in col_set else heuristic.debit_col,
            credit_col=mapping.credit_col if mapping.credit_col in col_set else heuristic.credit_col,
            reference_col=mapping.reference_col if mapping.reference_col in col_set else heuristic.reference_col,
            currency_col=mapping.currency_col if mapping.currency_col in col_set else heuristic.currency_col,
            default_currency=mapping.default_currency or "USD",
        )
    except Exception:
        return heuristic


def extract_bank_transactions(
    excel_path: str | Path,
    llm: BaseChatModel | None = None,
) -> tuple[list[BankTransaction], list[str]]:
    """Load an Excel bank statement and return normalized BankTransaction records and warnings."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Bank statement file not found: {path}")

    warnings: list[str] = []
    excel_file = pd.ExcelFile(path)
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

        for _, row in df.iterrows():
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
            else:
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
            currency = str(ccy_val).strip().upper() if ccy_val else mapping.default_currency

            all_transactions.append(
                BankTransaction(
                    transaction_id=f"TXN-{txn_counter:03d}",
                    transaction_date=txn_date,
                    description=description or "(no description)",
                    amount=round(abs(raw_amount), 2),
                    raw_amount=round(raw_amount, 2),
                    direction=direction,  # type: ignore[arg-type]
                    currency=currency,
                    reference=str(ref_val).strip() if ref_val is not None else None,
                    raw_row=raw_dict,
                )
            )
            txn_counter += 1

    return all_transactions, warnings
