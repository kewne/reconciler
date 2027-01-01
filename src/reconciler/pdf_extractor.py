"""Extract structured invoice metadata from PDF files (text + OCR/vision fallback)."""

from __future__ import annotations

import base64
import io
import logging
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import pymupdf
import pytesseract
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image
from pydantic import BaseModel, Field

from reconciler.llm import invoke_structured, parse_flexible_amount, parse_flexible_date
from reconciler.models import InvoiceDocument

logger = logging.getLogger(__name__)


class InvoiceExtractionSchema(BaseModel):
    """Structured fields extracted from an invoice PDF."""

    invoice_number: str | None = Field(default=None, description="Invoice number or ID")
    vendor: str | None = Field(default=None, description="Vendor, supplier, or issuer name")
    invoice_date: str | None = Field(default=None, description="Invoice issue date (YYYY-MM-DD preferred)")
    due_date: str | None = Field(default=None, description="Payment due date (YYYY-MM-DD preferred)")
    total_amount: float | None = Field(
        default=None,
        description=(
            "Final payable amount due. For social security, payroll, or tax declarations, "
            "use the payable contribution or tax total rather than the gross remuneration, "
            "salary, or taxable base total."
        ),
    )
    currency: str | None = Field(default=None, description="3-letter currency code (e.g. USD, EUR) if present, else null")
    notes: str | None = Field(default=None, description="Brief summary of line items or payment terms")


def _extract_text_pymupdf(pdf_path: Path) -> str:
    """Extract selectable text from all pages of a PDF."""
    doc = pymupdf.open(pdf_path)
    try:
        pages = [page.get_text("text") for page in doc]
        return "\n".join(pages).strip()
    finally:
        doc.close()


def _render_pdf_pages_to_png_bytes(pdf_path: Path, max_pages: int = 3, dpi: int = 200) -> list[bytes]:
    """Render up to `max_pages` of a PDF into PNG byte buffers."""
    doc = pymupdf.open(pdf_path)
    try:
        images: list[bytes] = []
        for page_index in range(min(len(doc), max_pages)):
            page = doc[page_index]
            pix = page.get_pixmap(dpi=dpi)
            images.append(pix.tobytes("png"))
        return images
    finally:
        doc.close()


def _ocr_images(png_pages: list[bytes]) -> str:
    """Run Tesseract OCR on rendered PNG pages."""
    texts: list[str] = []
    for png_bytes in png_pages:
        img = Image.open(io.BytesIO(png_bytes))
        texts.append(pytesseract.image_to_string(img))
    return "\n".join(texts).strip()


def _vision_extract_text(llm: BaseChatModel, png_pages: list[bytes]) -> str:
    """Use an Ollama multimodal model to transcribe scanned invoice pages."""
    content: list[dict[str, object]] = [
        {
            "type": "text",
            "text": (
                "Transcribe all text, numbers, dates, vendor names, invoice numbers, "
                "and totals from this invoice image accurately."
            ),
        }
    ]
    for png_bytes in png_pages:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    response = llm.invoke(
        [
            SystemMessage(content="You are an accurate document OCR assistant."),
            HumanMessage(content=content),  # type: ignore[arg-type]
        ]
    )
    return response.content if isinstance(response.content, str) else str(response.content)


def _prepare_invoice_text(text: str, max_chars: int = 3500) -> str:
    """Normalize whitespace and keep head + tail sections for long invoices."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    compact = "\n".join(line for line in lines if line)
    if len(compact) <= max_chars:
        return compact
    marker = "\n...\n"
    budget = max_chars - len(marker)
    head_len = int(budget * 0.6)
    tail_len = budget - head_len
    return f"{compact[:head_len].rstrip()}{marker}{compact[-tail_len:].lstrip()}"


def _heuristic_invoice_parse(text: str) -> InvoiceExtractionSchema:
    """Regex-based fallback for common invoice fields (EN/PT) when LLM extraction is unavailable."""
    inv_match = re.search(
        r"(?:fatura[\-\s]*recibo\s*(?:n[º°o]\.?|#|number)?|fatura\s*(?:n[º°o]\.?|#)|"
        r"invoice\s*(?:no\.?|number|#)|\binv\b\s*#?)\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]{1,30})",
        text,
        re.IGNORECASE,
    )
    inv_num = inv_match.group(1) if inv_match else None
    if inv_num and inv_num.lower() in {"invoice", "fatura", "page", "date"}:
        inv_num = None

    total_match = re.search(
        r"(?:total\s*(?:a\s*pagar|geral|fatura|amount|due)?|valor\s*total|amount\s*due|balance\s*due|"
        r"montante\s*total)\s*[:$]?\s*([$€£]?\s*[\d.\s,]+[.,]\d{2}\s*(?:[$€£]|EUR|USD)?)",
        text,
        re.IGNORECASE,
    )
    date_match = re.search(
        r"(?:invoice\s*date|data\s*(?:de\s*emiss[ãa]o|da\s*fatura|documento)?|date)\s*[:]?\s*"
        r"(\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})",
        text,
        re.IGNORECASE,
    )
    if "€" in text or re.search(r"\bEUR\b", text, re.IGNORECASE):
        currency: str | None = "EUR"
    elif "£" in text or re.search(r"\bGBP\b", text, re.IGNORECASE):
        currency = "GBP"
    elif "$" in text or re.search(r"\bUSD\b", text, re.IGNORECASE):
        currency = "USD"
    else:
        currency = None

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    vendor_guess = None
    for line in lines:
        low = line.lower()
        if any(skip in low for skip in ("page ", "página ", "invoice", "fatura", "recibo")):
            continue
        vendor_guess = line
        break

    return InvoiceExtractionSchema(
        invoice_number=inv_num,
        vendor=vendor_guess,
        invoice_date=date_match.group(1) if date_match else None,
        total_amount=parse_flexible_amount(total_match.group(1)) if total_match else None,
        currency=currency,
    )


def extract_invoice_from_pdf(
    pdf_path: Path,
    invoice_id: str,
    llm: BaseChatModel | None = None,
) -> tuple[InvoiceDocument, list[str]]:
    """Extract an InvoiceDocument from a single PDF file."""
    logger.info("Extracting PDF invoice: %s", pdf_path)
    warnings: list[str] = []
    method: Literal["text", "ocr", "vision", "failed"] = "text"

    try:
        text = _extract_text_pymupdf(pdf_path)
    except Exception as exc:
        method = "failed"
        logger.debug(
            "Failed to open %s as PDF (%s: %s); returning method='failed'.",
            pdf_path.name,
            type(exc).__name__,
            exc,
        )
        warnings.append(f"{pdf_path.name}: Failed to open file as PDF ({exc}).")
        return (
            InvoiceDocument(
                invoice_id=invoice_id,
                filename=pdf_path.name,
                file_path=str(pdf_path.resolve()),
                extraction_method=method,
                notes=f"Failed to open file as PDF: {exc}",
                unreadable=True,
                unreadable_reasons=["cannot open as PDF"],
            ),
            warnings,
        )

    non_ws_len = len(re.sub(r"\s+", "", text))
    if non_ws_len < 30:
        logger.debug(
            "PyMuPDF text extraction yielded %d non-whitespace chars (< 30); treating as scanned PDF.",
            non_ws_len,
        )
        png_pages = _render_pdf_pages_to_png_bytes(pdf_path)
        logger.debug("Rendered %d page(s) to PNG at 200 DPI for image extraction.", len(png_pages))
        if shutil.which("tesseract") is not None:
            logger.debug("Tesseract binary found; running OCR on %d page(s).", len(png_pages))
            try:
                ocr_text = _ocr_images(png_pages)
                ocr_non_ws_len = len(re.sub(r"\s+", "", ocr_text))
                if ocr_non_ws_len >= 15:
                    text = ocr_text
                    method = "ocr"
                    logger.debug(
                        "Tesseract OCR succeeded with %d non-whitespace chars (>= 15); selected method='ocr'.",
                        ocr_non_ws_len,
                    )
                else:
                    logger.debug(
                        "Tesseract OCR yielded %d non-whitespace chars (< 15); insufficient text.",
                        ocr_non_ws_len,
                    )
            except Exception as exc:
                logger.debug("Tesseract OCR failed (%s: %s).", type(exc).__name__, exc)
                warnings.append(f"{pdf_path.name}: Tesseract OCR failed ({exc}).")
        else:
            logger.debug("Tesseract binary not found on PATH; skipping OCR.")
            warnings.append(f"{pdf_path.name}: Scanned PDF detected and 'tesseract' binary not found; trying vision fallback.")

        if method == "text" and len(re.sub(r"\s+", "", text)) < 30:
            if llm is not None:
                logger.debug("Attempting vision LLM fallback on %d rendered page(s).", len(png_pages))
                try:
                    vision_text = _vision_extract_text(llm, png_pages)
                    if vision_text.strip():
                        text = vision_text
                        method = "vision"
                        logger.debug(
                            "Vision LLM fallback succeeded with %d non-whitespace chars; selected method='vision'.",
                            len(re.sub(r"\s+", "", vision_text)),
                        )
                    else:
                        logger.debug("Vision LLM fallback returned empty text.")
                except Exception as exc:
                    logger.debug("Vision LLM fallback failed (%s: %s).", type(exc).__name__, exc)
                    warnings.append(f"{pdf_path.name}: Vision fallback failed ({exc}).")
            else:
                logger.debug("Skipping vision LLM fallback because no LLM is configured.")
        else:
            logger.debug(
                "Skipping vision LLM fallback because method='%s' already extracted sufficient text.",
                method,
            )
    else:
        logger.debug(
            "PyMuPDF text extraction yielded %d non-whitespace chars (>= 30); selected method='text'.",
            non_ws_len,
        )

    if not text.strip():
        method = "failed"
        logger.debug("No text could be extracted from %s; returning method='failed'.", pdf_path.name)
        warnings.append(f"{pdf_path.name}: No text could be extracted.")
        return (
            InvoiceDocument(
                invoice_id=invoice_id,
                filename=pdf_path.name,
                file_path=str(pdf_path.resolve()),
                extraction_method=method,
                notes="Failed to extract text from PDF.",
            ),
            warnings,
        )

    heuristic = _heuristic_invoice_parse(text)
    logger.debug(
        "Heuristic regex parse: invoice_number=%r, vendor=%r, invoice_date=%r, total_amount=%r, currency=%r",
        heuristic.invoice_number,
        heuristic.vendor,
        heuristic.invoice_date,
        heuristic.total_amount,
        heuristic.currency,
    )
    parsed = heuristic
    if llm is not None:
        system_prompt = (
            "You are an invoice parsing assistant. Extract the invoice_number, vendor, invoice_date "
            "(YYYY-MM-DD), due_date (YYYY-MM-DD), total_amount (number), currency (3-letter code), and "
            "brief notes from the document text. For total_amount, always extract the final payable "
            "amount due; on social security, payroll, or tax declarations, extract the payable "
            "contribution or tax total rather than the gross remuneration, salary, or taxable base "
            "total. Return null for any field not present."
        )
        prepared_text = _prepare_invoice_text(text)
        logger.debug(
            "Invoking LLM structured extraction (prepared_chars=%d, truncated=%s).",
            len(prepared_text),
            "\n...\n" in prepared_text,
        )
        user_prompt = f"Filename: {pdf_path.name}\n\nInvoice text:\n{prepared_text}"
        try:
            llm_parsed = invoke_structured(llm, InvoiceExtractionSchema, system_prompt, user_prompt)
            logger.debug(
                "LLM structured parse: invoice_number=%r, vendor=%r, invoice_date=%r, due_date=%r, total_amount=%r, currency=%r",
                llm_parsed.invoice_number,
                llm_parsed.vendor,
                llm_parsed.invoice_date,
                llm_parsed.due_date,
                llm_parsed.total_amount,
                llm_parsed.currency,
            )
            llm_ccy = llm_parsed.currency.strip().upper() if llm_parsed.currency and llm_parsed.currency.strip() else None
            # If the LLM returned USD when the PDF text has explicit EUR markers and no USD markers, prefer EUR.
            if (
                llm_ccy == "USD"
                and heuristic.currency == "EUR"
                and "$" not in text
                and not re.search(r"\bUSD\b", text, re.IGNORECASE)
            ):
                resolved_ccy: str | None = "EUR"
                logger.debug(
                    "Overrode LLM currency 'USD' with heuristic 'EUR' (EUR markers present, no USD markers)."
                )
            else:
                resolved_ccy = llm_ccy or heuristic.currency
            parsed = InvoiceExtractionSchema(
                invoice_number=llm_parsed.invoice_number or heuristic.invoice_number,
                vendor=llm_parsed.vendor or heuristic.vendor,
                invoice_date=llm_parsed.invoice_date or heuristic.invoice_date,
                due_date=llm_parsed.due_date,
                total_amount=llm_parsed.total_amount if llm_parsed.total_amount is not None else heuristic.total_amount,
                currency=resolved_ccy,
                notes=llm_parsed.notes,
            )
            amount_source = (
                "llm"
                if llm_parsed.total_amount is not None
                else ("heuristic" if heuristic.total_amount is not None else "none")
            )
            logger.debug(
                "Merged LLM and heuristic results: total_amount=%r (source=%s), currency=%r, invoice_number=%r",
                parsed.total_amount,
                amount_source,
                parsed.currency,
                parsed.invoice_number,
            )
        except Exception as exc:
            logger.debug(
                "LLM structured extraction failed (%s: %s); falling back to heuristic regex results.",
                type(exc).__name__,
                exc,
            )
            warnings.append(f"{pdf_path.name}: LLM structured extraction fell back to regex ({exc}).")
    else:
        logger.debug("No LLM configured; using heuristic regex results.")

    final_date = parse_flexible_date(parsed.invoice_date)
    final_due_date = parse_flexible_date(parsed.due_date)
    final_amount = round(parsed.total_amount, 2) if parsed.total_amount is not None else None
    final_currency = parsed.currency.upper() if parsed.currency else None

    doc = InvoiceDocument(
        invoice_id=invoice_id,
        filename=pdf_path.name,
        file_path=str(pdf_path.resolve()),
        invoice_number=parsed.invoice_number,
        vendor=parsed.vendor,
        invoice_date=final_date,
        due_date=final_due_date,
        total_amount=final_amount,
        currency=final_currency,
        extraction_method=method,
        notes=parsed.notes,
    )
    logger.debug(
        "Extraction complete: method=%s, total_amount=%r, currency=%r, invoice_date=%s, unreadable=%s%s",
        method,
        final_amount,
        final_currency,
        final_date,
        doc.unreadable,
        f" ({', '.join(doc.unreadable_reasons)})" if doc.unreadable else "",
    )

    return doc, warnings


def _is_hidden_path(path: Path, root: Path) -> bool:
    """Return True if any segment of `path` relative to `root` starts with a dot."""
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def _make_unsupported_invoice(file_path: Path, invoice_id: str) -> InvoiceDocument:
    """Build an unreadable InvoiceDocument for a file type that cannot be reconciled."""
    suffix = file_path.suffix.lower()
    reason = f"unsupported file type ({suffix})" if suffix else "unsupported file type (no extension)"
    return InvoiceDocument(
        invoice_id=invoice_id,
        filename=file_path.name,
        file_path=str(file_path.resolve()),
        extraction_method="unsupported",
        notes=f"Unsupported file type for reconciliation: {file_path.name}",
        unreadable=True,
        unreadable_reasons=[reason],
    )


def extract_invoices_from_paths(
    invoice_paths: Sequence[str | Path],
    llm: BaseChatModel | None = None,
    on_file: Callable[[Path, int, int], None] | None = None,
) -> tuple[list[InvoiceDocument], list[str]]:
    """Extract metadata from explicit invoice files and/or directories containing PDF invoices."""
    if not invoice_paths:
        raise ValueError("At least one invoice file or directory must be provided.")

    paths = [Path(p) for p in invoice_paths]
    for path in paths:
        if not path.exists() or (not path.is_file() and not path.is_dir()):
            raise FileNotFoundError(f"Invoice path not found: {path}")

    seen_paths: set[Path] = set()
    discovered: list[tuple[Path, bool]] = []
    for path in paths:
        if path.is_file():
            resolved = path.resolve()
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                discovered.append((path, True))
        else:
            for p in path.rglob("*"):
                if not p.is_file() or _is_hidden_path(p, path):
                    continue
                resolved = p.resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    discovered.append((p, p.suffix.lower() == ".pdf"))

    discovered.sort(key=lambda item: (item[0].name.lower(), str(item[0].resolve()).lower()))
    total_extractable = sum(1 for _, is_extractable in discovered if is_extractable)

    all_warnings: list[str] = []
    if total_extractable == 0:
        if len(paths) == 1:
            all_warnings.append(f"No PDF files found in directory: {paths[0]}")
        else:
            dir_list = ", ".join(str(p) for p in paths)
            all_warnings.append(f"No PDF files found in directories: {dir_list}")

    invoices: list[InvoiceDocument] = []
    extract_idx = 0
    for idx, (file_path, is_extractable) in enumerate(discovered, start=1):
        invoice_id = f"INV-{idx:03d}"
        if is_extractable:
            extract_idx += 1
            if on_file is not None:
                on_file(file_path, extract_idx, total_extractable)
            doc, warnings = extract_invoice_from_pdf(file_path, invoice_id, llm=llm)
            invoices.append(doc)
            all_warnings.extend(warnings)
        else:
            logger.info("Skipping unsupported file in directory scan: %s", file_path)
            invoices.append(_make_unsupported_invoice(file_path, invoice_id))

    return invoices, all_warnings


def extract_invoices_from_directories(
    invoices_dirs: Sequence[str | Path],
    llm: BaseChatModel | None = None,
    on_file: Callable[[Path, int, int], None] | None = None,
) -> tuple[list[InvoiceDocument], list[str]]:
    """Scan one or more directories for PDF invoices and extract metadata from each."""
    if not invoices_dirs:
        raise ValueError("At least one invoices directory must be provided.")

    directories = [Path(d) for d in invoices_dirs]
    for directory in directories:
        if not directory.exists() or not directory.is_dir():
            raise FileNotFoundError(f"Invoices directory not found: {directory}")

    return extract_invoices_from_paths(directories, llm=llm, on_file=on_file)


def extract_invoices_from_directory(
    invoices_dir: str | Path,
    llm: BaseChatModel | None = None,
    on_file: Callable[[Path, int, int], None] | None = None,
) -> tuple[list[InvoiceDocument], list[str]]:
    """Scan a directory for PDF invoices and extract metadata from each."""
    return extract_invoices_from_directories([invoices_dir], llm=llm, on_file=on_file)
