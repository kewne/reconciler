"""Tests for the random invoice PDF generator and its CLI."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil

import pymupdf
import pytest
from typer.testing import CliRunner

from reconciler.cli import generate_invoice_app
from reconciler.invoice_generator import (
    ScanOptions,
    generate_random_invoice_data,
    generate_random_invoice_pdf,
)
from reconciler.pdf_extractor import extract_invoice_from_pdf


def test_generate_random_invoice_data_seeded_and_consistent() -> None:
    fixed_date = date(2026, 5, 10)
    inv_a = generate_random_invoice_data(seed=42, currency="eur", invoice_date=fixed_date, num_items=3)
    inv_b = generate_random_invoice_data(seed=42, currency="EUR", invoice_date=fixed_date, num_items=3)

    assert inv_a == inv_b
    assert inv_a.currency == "EUR"
    assert inv_a.invoice_date == fixed_date
    assert inv_a.due_date > fixed_date
    assert len(inv_a.items) == 3

    expected_subtotal = round(sum(round(i.quantity * i.unit_price, 2) for i in inv_a.items), 2)
    assert inv_a.subtotal == expected_subtotal
    assert inv_a.tax_amount == round(expected_subtotal * inv_a.tax_rate, 2)
    assert inv_a.total_amount == round(expected_subtotal + inv_a.tax_amount, 2)


@pytest.mark.parametrize("currency", ["USD", "EUR"])
def test_generated_pdf_round_trips_through_pdf_extractor(tmp_path: Path, currency: str) -> None:
    out_file = tmp_path / f"sample_{currency.lower()}.pdf"
    written_path, generated = generate_random_invoice_pdf(
        output_path=out_file,
        seed=123,
        currency=currency,
        invoice_date=date(2026, 3, 15),
    )

    assert written_path == out_file
    assert written_path.exists()
    assert written_path.stat().st_size > 0

    extracted, warnings = extract_invoice_from_pdf(written_path, invoice_id="INV-001", llm=None)

    assert warnings == []
    assert extracted.extraction_method == "text"
    assert extracted.vendor == generated.vendor
    assert extracted.invoice_number == generated.invoice_number
    assert extracted.invoice_date == generated.invoice_date
    assert extracted.total_amount == generated.total_amount
    assert extracted.currency == currency


def test_generated_pdf_handles_many_items_across_multiple_pages(tmp_path: Path) -> None:
    out_file = tmp_path / "long_invoice.pdf"
    written_path, generated = generate_random_invoice_pdf(
        output_path=out_file,
        seed=7,
        currency="USD",
        num_items=35,
    )

    assert len(generated.items) == 35
    with pymupdf.open(written_path) as doc:
        assert len(doc) >= 2


def test_generate_invoice_cli_single_and_batch(tmp_path: Path) -> None:
    runner = CliRunner()

    single_pdf = tmp_path / "my_invoice.pdf"
    result_single = runner.invoke(
        generate_invoice_app,
        ["--output", str(single_pdf), "--currency", "EUR", "--seed", "99", "--items", "2"],
    )
    assert result_single.exit_code == 0, result_single.output
    assert single_pdf.exists()

    batch_dir = tmp_path / "batch"
    result_batch = runner.invoke(
        generate_invoice_app,
        ["--output", str(batch_dir), "--count", "3", "--seed", "10"],
    )
    assert result_batch.exit_code == 0, result_batch.output
    pdfs = sorted(batch_dir.glob("*.pdf"))
    assert len(pdfs) == 3


def test_generate_invoice_cli_rejects_file_output_with_multiple_count(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        generate_invoice_app,
        ["--output", str(tmp_path / "single.pdf"), "--count", "2"],
    )
    assert result.exit_code != 0


def test_generated_scanned_pdf_is_raster_only_and_multi_page(tmp_path: Path) -> None:
    out_file = tmp_path / "scanned_long.pdf"
    scan_opts = ScanOptions(dpi=150, max_skew_degrees=1.0, noise_intensity=5.0, jpeg_quality=75)
    written_path, _ = generate_random_invoice_pdf(
        output_path=out_file,
        seed=7,
        currency="USD",
        num_items=35,
        scan_opts=scan_opts,
    )

    assert scan_opts.seed is None  # caller's ScanOptions object is not mutated
    assert written_path == out_file
    with pymupdf.open(written_path) as doc:
        assert len(doc) >= 2
        for page in doc:
            assert page.get_text("text").strip() == ""
            assert len(page.get_images()) == 1


def test_generated_scanned_pdf_respects_seed_determinism(tmp_path: Path) -> None:
    pdf_a, _ = generate_random_invoice_pdf(
        output_path=tmp_path / "a.pdf",
        seed=42,
        currency="EUR",
        invoice_date=date(2026, 4, 1),
        scan_opts=ScanOptions(dpi=150),
    )
    pdf_b, _ = generate_random_invoice_pdf(
        output_path=tmp_path / "b.pdf",
        seed=42,
        currency="EUR",
        invoice_date=date(2026, 4, 1),
        scan_opts=ScanOptions(dpi=150),
    )

    with pymupdf.open(pdf_a) as doc_a, pymupdf.open(pdf_b) as doc_b:
        xref_a = doc_a[0].get_images()[0][0]
        xref_b = doc_b[0].get_images()[0][0]
        assert doc_a.extract_image(xref_a)["image"] == doc_b.extract_image(xref_b)["image"]


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract OCR binary not installed")
@pytest.mark.parametrize("currency", ["USD", "EUR"])
def test_generated_scanned_pdf_round_trips_through_ocr(tmp_path: Path, currency: str) -> None:
    out_file = tmp_path / f"scanned_{currency.lower()}.pdf"
    written_path, generated = generate_random_invoice_pdf(
        output_path=out_file,
        seed=123,
        currency=currency,
        invoice_date=date(2026, 3, 15),
        scan_opts=ScanOptions(),
    )

    extracted, warnings = extract_invoice_from_pdf(written_path, invoice_id="INV-001", llm=None)

    assert warnings == []
    assert extracted.extraction_method == "ocr"
    assert extracted.invoice_number == generated.invoice_number
    assert extracted.invoice_date == generated.invoice_date
    assert extracted.total_amount == generated.total_amount
    assert extracted.currency == currency


def test_generate_invoice_cli_scanned_flag(tmp_path: Path) -> None:
    runner = CliRunner()

    scanned_pdf = tmp_path / "scanned.pdf"
    res_scanned = runner.invoke(
        generate_invoice_app,
        ["--output", str(scanned_pdf), "--currency", "EUR", "--seed", "55", "--scanned"],
    )
    assert res_scanned.exit_code == 0, res_scanned.output
    with pymupdf.open(scanned_pdf) as doc:
        assert doc[0].get_text("text").strip() == ""
        assert len(doc[0].get_images()) == 1

    text_pdf = tmp_path / "text.pdf"
    res_text = runner.invoke(
        generate_invoice_app,
        ["--output", str(text_pdf), "--currency", "EUR", "--seed", "55", "--no-scanned"],
    )
    assert res_text.exit_code == 0, res_text.output
    with pymupdf.open(text_pdf) as doc:
        assert doc[0].get_text("text").strip() != ""
        assert len(doc[0].get_images()) == 0
