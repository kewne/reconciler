"""Generate realistic random invoice PDF documents using PyMuPDF."""

from __future__ import annotations

import io
import random
from datetime import date, timedelta
from pathlib import Path

import pymupdf
from PIL import Image, ImageChops, ImageEnhance
from pydantic import BaseModel, Field

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "EUR": "EUR",
    "GBP": "£",
}

_VENDORS: list[tuple[str, str, str, str]] = [
    ("Acme Cloud Services Ltd.", "140 Market Street, Suite 400, San Francisco, CA 94105", "billing@acmecloud.example", "US-94-3829104"),
    ("Nordic Logistics Group SA", "Avenida da Liberdade 210, 1250-148 Lisboa, Portugal", "finance@nordiclogistics.example", "PT509482716"),
    ("BrightSpark Office Supplies", "221B Baker Street, London NW1 6XE, United Kingdom", "accounts@brightspark.example", "GB-839201455"),
    ("Helios Energy Solutions", "Calle de Alcalá 85, 28009 Madrid, Spain", "invoices@heliosenergy.example", "ES-B84920173"),
    ("Vanguard Software Labs", "500 Terry Francois Blvd, San Francisco, CA 94158", "ar@vanguardlabs.example", "US-82-1940582"),
    ("Atlantic Freight & Cargo", "Rua de Santa Catarina 412, 4000-443 Porto, Portugal", "billing@atlanticfreight.example", "PT513904281"),
    ("Summit IT Consulting", "742 Evergreen Terrace, Austin, TX 78701", "invoicing@summitit.example", "US-77-4920183"),
    ("Emerald Facility Services", "18 St Stephen's Green, Dublin D02, Ireland", "billing@emeraldfacilities.example", "IE-3492018KH"),
]

_CUSTOMERS: list[tuple[str, str]] = [
    ("Horizon Retail Holdings", "88 Pine Street, Floor 12, New York, NY 10005"),
    ("Lusitania Ventures Lda.", "Praça do Marquês de Pombal 14, 1250-162 Lisboa, Portugal"),
    ("BluePeak Manufacturing", "310 Industrial Parkway, Chicago, IL 60607"),
    ("Solstice Media Group", "45 Old Compton Street, London W1D 6HG, United Kingdom"),
    ("Meridian Health Systems", "920 West Peachtree St NW, Atlanta, GA 30309"),
]

_LINE_ITEM_CATALOG: list[tuple[str, float, float]] = [
    ("Cloud Infrastructure Hosting (Monthly)", 120.0, 950.0),
    ("Managed Database Cluster", 85.0, 480.0),
    ("Technical Support & Maintenance", 65.0, 220.0),
    ("Software License Subscription", 29.0, 199.0),
    ("API Usage & Data Transfer Overage", 15.0, 180.0),
    ("Security Audit & Compliance Review", 350.0, 1200.0),
    ("Freight & Express Delivery", 40.0, 310.0),
    ("Office Equipment & Supplies", 25.0, 260.0),
    ("Consulting Services (Hourly)", 90.0, 250.0),
    ("Facility Cleaning & Maintenance", 110.0, 420.0),
]

_TAX_RATES: list[float] = [0.0, 0.06, 0.08, 0.10, 0.20, 0.23]


class InvoiceLineItem(BaseModel):
    """Single billed line item on a generated invoice."""

    description: str
    quantity: int = Field(ge=1)
    unit_price: float = Field(ge=0.0)
    line_total: float = Field(ge=0.0)


class ScanOptions(BaseModel):
    """Options controlling rasterized scanned-invoice simulation."""

    dpi: int = Field(default=200, ge=72, le=600)
    max_skew_degrees: float = Field(default=1.2, ge=0.0, le=10.0)
    noise_intensity: float = Field(default=6.0, ge=0.0, le=50.0)
    jpeg_quality: int = Field(default=80, ge=10, le=100)
    seed: int | None = None


class GeneratedInvoice(BaseModel):
    """Structured data for a randomly generated invoice."""

    invoice_number: str
    vendor: str
    vendor_address: str
    vendor_email: str
    vendor_tax_id: str
    customer: str
    customer_address: str
    invoice_date: date
    due_date: date
    currency: str
    items: list[InvoiceLineItem]
    subtotal: float
    tax_rate: float
    tax_amount: float
    total_amount: float
    payment_terms: str
    notes: str


def _format_money(amount: float, currency: str) -> str:
    code = currency.upper()
    if code == "USD":
        return f"${amount:,.2f}"
    if code == "GBP":
        return f"£{amount:,.2f}"
    return f"{amount:,.2f} {code}"


def generate_random_invoice_data(
    *,
    seed: int | None = None,
    currency: str | None = None,
    vendor: str | None = None,
    invoice_date: date | None = None,
    num_items: int | None = None,
) -> GeneratedInvoice:
    """Create realistic randomized invoice data with consistent totals."""
    rng = random.Random(seed)

    selected_vendor, vendor_address, vendor_email, vendor_tax_id = rng.choice(_VENDORS)
    if vendor is not None:
        selected_vendor = vendor

    customer, customer_address = rng.choice(_CUSTOMERS)

    chosen_currency = (currency or rng.choice(list(CURRENCY_SYMBOLS.keys()))).upper()

    if invoice_date is None:
        days_ago = rng.randint(0, 180)
        issue_date = date.today() - timedelta(days=days_ago)
    else:
        issue_date = invoice_date

    payment_days = rng.choice([15, 30, 45, 60])
    due_date = issue_date + timedelta(days=payment_days)

    item_count = num_items if num_items is not None else rng.randint(1, 5)
    if item_count < 1:
        raise ValueError("num_items must be at least 1")

    pool = list(_LINE_ITEM_CATALOG)
    rng.shuffle(pool)
    selected_catalog = [pool[i % len(pool)] for i in range(item_count)]

    items: list[InvoiceLineItem] = []
    for desc, min_price, max_price in selected_catalog:
        qty = rng.randint(1, 8)
        unit_price = round(rng.uniform(min_price, max_price), 2)
        line_total = round(qty * unit_price, 2)
        items.append(
            InvoiceLineItem(
                description=desc,
                quantity=qty,
                unit_price=unit_price,
                line_total=line_total,
            )
        )

    subtotal = round(sum(item.line_total for item in items), 2)
    tax_rate = rng.choice(_TAX_RATES)
    tax_amount = round(subtotal * tax_rate, 2)
    total_amount = round(subtotal + tax_amount, 2)

    invoice_number = f"INV-{issue_date.year}-{rng.randint(10000, 99999)}"
    payment_terms = f"Net {payment_days} days"
    notes = f"Please reference {invoice_number} on your bank transfer. Thank you for your business."

    return GeneratedInvoice(
        invoice_number=invoice_number,
        vendor=selected_vendor,
        vendor_address=vendor_address,
        vendor_email=vendor_email,
        vendor_tax_id=vendor_tax_id,
        customer=customer,
        customer_address=customer_address,
        invoice_date=issue_date,
        due_date=due_date,
        currency=chosen_currency,
        items=items,
        subtotal=subtotal,
        tax_rate=tax_rate,
        tax_amount=tax_amount,
        total_amount=total_amount,
        payment_terms=payment_terms,
        notes=notes,
    )


def _apply_scan_effects(image: Image.Image, scan_opts: ScanOptions, rng: random.Random) -> bytes:
    """Apply subtle scanned-document effects to a rendered page image and encode as JPEG."""
    img = image.convert("RGB")

    if scan_opts.max_skew_degrees > 0:
        angle = rng.uniform(-scan_opts.max_skew_degrees, scan_opts.max_skew_degrees)
        img = img.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=(248, 247, 244),
        )

    if scan_opts.noise_intensity > 0:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.97, 1.02))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.95, 1.05))

        # Tile a small deterministic paper-grain patch for fast, reproducible noise.
        tile_size = 128
        max_drop = min(255.0, scan_opts.noise_intensity * 2.0)
        mean_val = 255.0 - scan_opts.noise_intensity * 0.4
        tile_bytes = bytes(
            max(int(255.0 - max_drop), min(255, int(rng.gauss(mean_val, scan_opts.noise_intensity))))
            for _ in range(tile_size * tile_size)
        )
        tile = Image.frombytes("L", (tile_size, tile_size), tile_bytes)
        grain = Image.new("L", img.size)
        for top in range(0, img.height, tile_size):
            for left in range(0, img.width, tile_size):
                grain.paste(tile, (left, top))
        img = ImageChops.multiply(img, grain.convert("RGB"))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=scan_opts.jpeg_quality, optimize=True)
    return buf.getvalue()


def _rasterize_as_scanned_pdf(source_doc: pymupdf.Document, scan_opts: ScanOptions) -> pymupdf.Document:
    """Convert every page of `source_doc` into a raster-only scanned-style PDF."""
    rng = random.Random(scan_opts.seed)
    raster_doc = pymupdf.open()
    try:
        for source_page in source_doc:
            pix = source_page.get_pixmap(dpi=scan_opts.dpi, colorspace=pymupdf.csRGB, alpha=False)
            page_image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            jpeg_bytes = _apply_scan_effects(page_image, scan_opts, rng)

            raster_page = raster_doc.new_page(
                width=source_page.rect.width,
                height=source_page.rect.height,
            )
            raster_page.insert_image(raster_page.rect, stream=jpeg_bytes)
    except Exception:
        raster_doc.close()
        raise
    return raster_doc


def render_invoice_pdf(
    invoice: GeneratedInvoice,
    output_path: Path,
    *,
    scan_opts: ScanOptions | None = None,
) -> Path:
    """Render a GeneratedInvoice into a styled A4 PDF using PyMuPDF.

    When `scan_opts` is provided, each page is rasterized with scanned-document
    effects so the resulting PDF contains only raster images and no text layer.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # A4 dimensions in points (595 x 842)
    page_width = 595.0
    page_height = 842.0
    margin = 48.0
    content_right = page_width - margin

    primary = (0.12, 0.24, 0.42)
    muted = (0.40, 0.44, 0.50)
    dark = (0.12, 0.14, 0.18)
    light_bg = (0.95, 0.96, 0.98)
    border = (0.82, 0.85, 0.90)

    doc = pymupdf.open()
    try:
        page = doc.new_page(width=page_width, height=page_height)

        # Top accent bar
        page.draw_rect(pymupdf.Rect(0, 0, page_width, 10), color=primary, fill=primary)

        # Vendor header (inserted first so text extraction sees vendor at the top)
        y = 52.0
        page.insert_text((margin, y), invoice.vendor, fontsize=18, fontname="helv", color=primary)
        y += 18
        page.insert_text((margin, y), invoice.vendor_address, fontsize=9.5, fontname="helv", color=muted)
        y += 14
        page.insert_text(
            (margin, y),
            f"{invoice.vendor_email}  |  Tax ID: {invoice.vendor_tax_id}",
            fontsize=9.5,
            fontname="helv",
            color=muted,
        )

        # Right-aligned INVOICE title
        page.insert_text((content_right - 130, 56), "INVOICE", fontsize=24, fontname="hebo", color=primary)

        # Divider line
        y += 20
        page.draw_line((margin, y), (content_right, y), color=border, width=1.0)
        y += 22

        # Bill To (left) and Invoice Metadata (right)
        bill_y = y
        page.insert_text((margin, bill_y), "BILL TO", fontsize=9, fontname="hebo", color=muted)
        bill_y += 16
        page.insert_text((margin, bill_y), invoice.customer, fontsize=11.5, fontname="hebo", color=dark)
        bill_y += 15
        page.insert_text((margin, bill_y), invoice.customer_address, fontsize=9.5, fontname="helv", color=muted)

        meta_x = content_right - 220
        meta_y = y
        meta_rows = [
            f"Invoice Number: {invoice.invoice_number}",
            f"Invoice Date: {invoice.invoice_date.isoformat()}",
            f"Due Date: {invoice.due_date.isoformat()}",
            f"Payment Terms: {invoice.payment_terms}",
            f"Currency: {invoice.currency}",
        ]
        for row_text in meta_rows:
            page.insert_text((meta_x, meta_y), row_text, fontsize=9.5, fontname="helv", color=dark)
            meta_y += 15

        y = max(bill_y, meta_y) + 22

        # Line items table header
        col_desc = margin + 8
        col_qty = content_right - 200
        col_unit = content_right - 140
        col_total = content_right - 72

        header_rect = pymupdf.Rect(margin, y, content_right, y + 24)
        page.draw_rect(header_rect, color=primary, fill=primary)
        header_text_y = y + 16
        page.insert_text((col_desc, header_text_y), "Description", fontsize=9.5, fontname="hebo", color=(1, 1, 1))
        page.insert_text((col_qty, header_text_y), "Qty", fontsize=9.5, fontname="hebo", color=(1, 1, 1))
        page.insert_text((col_unit, header_text_y), "Unit Price", fontsize=9.5, fontname="hebo", color=(1, 1, 1))
        page.insert_text((col_total, header_text_y), "Amount", fontsize=9.5, fontname="hebo", color=(1, 1, 1))
        y += 24

        row_height = 24.0
        for idx, item in enumerate(invoice.items):
            if y + row_height > page_height - 160:
                page = doc.new_page(width=page_width, height=page_height)
                y = margin

            row_rect = pymupdf.Rect(margin, y, content_right, y + row_height)
            if idx % 2 == 1:
                page.draw_rect(row_rect, color=light_bg, fill=light_bg)
            page.draw_line((margin, y + row_height), (content_right, y + row_height), color=border, width=0.5)

            text_y = y + 16
            page.insert_text((col_desc, text_y), item.description, fontsize=9.5, fontname="helv", color=dark)
            page.insert_text((col_qty, text_y), str(item.quantity), fontsize=9.5, fontname="helv", color=dark)
            page.insert_text(
                (col_unit, text_y),
                _format_money(item.unit_price, invoice.currency),
                fontsize=9.5,
                fontname="helv",
                color=dark,
            )
            page.insert_text(
                (col_total, text_y),
                _format_money(item.line_total, invoice.currency),
                fontsize=9.5,
                fontname="helv",
                color=dark,
            )
            y += row_height

        # Totals box
        y += 18
        totals_x = content_right - 220
        page.insert_text(
            (totals_x, y),
            f"Net Amount: {_format_money(invoice.subtotal, invoice.currency)}",
            fontsize=10,
            fontname="helv",
            color=dark,
        )
        y += 16
        tax_pct = int(round(invoice.tax_rate * 100))
        page.insert_text(
            (totals_x, y),
            f"Tax ({tax_pct}%): {_format_money(invoice.tax_amount, invoice.currency)}",
            fontsize=10,
            fontname="helv",
            color=dark,
        )
        y += 10
        total_box = pymupdf.Rect(totals_x - 8, y, content_right, y + 28)
        page.draw_rect(total_box, color=primary, fill=light_bg, width=1.0)
        page.insert_text(
            (totals_x, y + 19),
            f"Total Amount: {_format_money(invoice.total_amount, invoice.currency)}",
            fontsize=12,
            fontname="hebo",
            color=primary,
        )

        # Notes footer
        footer_y = max(y + 60, page_height - 90)
        if footer_y < page_height - 30:
            page.draw_line((margin, footer_y - 16), (content_right, footer_y - 16), color=border, width=0.5)
            page.insert_text((margin, footer_y), "Notes", fontsize=9, fontname="hebo", color=muted)
            page.insert_text((margin, footer_y + 14), invoice.notes, fontsize=9, fontname="helv", color=muted)

        if scan_opts is not None:
            raster_doc = _rasterize_as_scanned_pdf(doc, scan_opts)
            try:
                raster_doc.save(output_path)
            finally:
                raster_doc.close()
        else:
            doc.save(output_path)
    finally:
        doc.close()

    return output_path


def generate_random_invoice_pdf(
    output_path: Path | None = None,
    *,
    seed: int | None = None,
    currency: str | None = None,
    vendor: str | None = None,
    invoice_date: date | None = None,
    num_items: int | None = None,
    scan_opts: ScanOptions | None = None,
) -> tuple[Path, GeneratedInvoice]:
    """Generate a random invoice and write it to a PDF file.

    If `output_path` is None, writes `<invoice_number>.pdf` in the current directory.
    If `output_path` is an existing directory (or has no `.pdf` suffix), writes inside that directory.
    When `scan_opts` is provided, produces a raster-only PDF simulating a scanned invoice.
    """
    invoice = generate_random_invoice_data(
        seed=seed,
        currency=currency,
        vendor=vendor,
        invoice_date=invoice_date,
        num_items=num_items,
    )

    effective_scan_opts = scan_opts
    if effective_scan_opts is not None and effective_scan_opts.seed is None and seed is not None:
        effective_scan_opts = effective_scan_opts.model_copy(update={"seed": seed})

    default_filename = f"{invoice.invoice_number.lower()}.pdf"
    if output_path is None:
        target = Path(default_filename)
    elif output_path.is_dir() or output_path.suffix.lower() != ".pdf":
        target = output_path / default_filename
    else:
        target = output_path

    written_path = render_invoice_pdf(invoice, target, scan_opts=effective_scan_opts)
    return written_path, invoice
