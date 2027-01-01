# Bank Statement & Invoice Reconciler

A Python CLI agent built with **LangChain** and **Ollama** (model: `bonsai-2`) that reconciles an Excel bank statement against PDF invoice files and/or directories of PDF invoice documents.

## Features
- **Excel Bank Statement Extraction**: Reads `.xlsx` files, automatically detects header rows, and uses Ollama + structured parsing to normalize transactions (handling signed `Amount` or separate `Debit`/`Credit` columns).
- **PDF Invoice Extraction (Text + OCR/Vision Fallback)**: Extracts text from PDFs via PyMuPDF (`pymupdf`). For scanned/image-only PDFs, falls back to Tesseract OCR (`pytesseract`) if available, or Ollama vision.
- **Two-Stage 1-to-1 and Many-to-One Reconciliation**: First runs a deterministic 1-to-1 heuristic matcher (matching on exact amount first and breaking ties with a combined date + description score), then passes remaining unmatched transactions and invoices with precomputed candidates (including ties, near-amount, and many-to-one subset-sum matches) to a LangChain `ChatOllama` model for batched adjudication.
- **Console, Markdown & Excel Reporting**: Prints a rich summary table to the terminal, writes a detailed Markdown report (`reconciliation_report.md`), and optionally writes an annotated copy of the statement `.xlsx` workbook (`--output-xlsx`) with a `Matched Invoice` column, light-red highlighting on unmatched transaction rows, and a separate `Unmatched Invoices` worksheet covering:
  1. Matched bank transactions and their corresponding invoice document(s)
  2. Unmatched bank transactions
  3. Unmatched invoice documents

## Installation

### Local setup with mise (recommended on macOS for Metal)

A [`mise.toml`](mise.toml) configuration is included to install Python 3.12, Ollama (using Metal natively on Apple Silicon), and Tesseract OCR, and to manage the `.venv` virtual environment automatically:

```bash
mise trust
mise install
mise run setup
```

`mise run setup` installs the Python package in editable mode (`pip install -e ".[dev]"`) and pulls the default `bonsai-2` model. You can also run `mise run ollama` to start the Ollama server manually or `mise run test` to run the test suite.

### Manual installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Ensure Ollama is running locally and your model is available:

```bash
ollama pull bonsai-2
```

For scanned PDFs using Tesseract OCR, install `tesseract` (e.g. `brew install tesseract` on macOS). If Tesseract is not installed, the extractor falls back to Ollama vision.

## Dev Container

A VS Code Dev Container configuration is included in `.devcontainer/` with Python 3.12, Tesseract OCR (`eng` and `por`), and the Ollama CLI pre-installed, and it automatically installs the project in editable mode (`pip install -e ".[dev]"`).

1. Open the repository in VS Code and run **Dev Containers: Reopen in Container**.
2. Once inside the container, pull the default model (stored in a persistent Docker volume):

```bash
ollama pull bonsai-2
```

## Usage

### Reconcile a bank statement against invoices

```bash
reconcile path/to/bank_statement.xlsx path/to/invoices_dir/
reconcile path/to/bank_statement.xlsx path/to/invoices_q1/ path/to/invoices_q2/
reconcile path/to/bank_statement.xlsx path/to/invoice_1.pdf path/to/invoice_2.pdf
reconcile path/to/bank_statement.xlsx path/to/invoice_1.pdf path/to/invoices_dir/
```

### Extract data from a single invoice

```bash
extract-invoice path/to/invoice.pdf
extract-invoice path/to/invoice.pdf --debug
```

Prints a table with the extracted `Description`, `Amount`, and `Date` using the same extraction pipeline as `reconcile` (supports `--base-url`, `--auto-start-ollama/--no-auto-start-ollama`, and `--debug` to log the path taken through the extraction algorithm).

### Extract transactions from a bank statement

```bash
extract-statement path/to/bank_statement.xlsx
```

Prints a table with the extracted transactions (`Txn ID`, `Date`, `Description`, `Amount`, `Direction`, and `Reference`) using the same extraction pipeline as `reconcile` (supports `--base-url`, `--default-currency`, and `--auto-start-ollama/--no-auto-start-ollama`).

### Generate random invoice PDFs

```bash
generate-invoice --output path/to/invoice.pdf
generate-invoice --output path/to/invoices_dir/ --count 5 --currency EUR --seed 42
generate-invoice --output path/to/scanned_invoice.pdf --scanned
```

Creates realistic random invoice PDFs (supports `--output`/`-o`, `--count`/`-n`, `--currency`/`-c`, `--seed`, `--items`, and `--scanned/--no-scanned` to render pages as raster-only scanned images with no selectable text layer).

### Options
- `--base-url TEXT` / `OLLAMA_BASE_URL` env var: Ollama server URL (default: `http://localhost:11434`)
- `--output PATH`: Output Markdown report path (default: `reconciliation_report.md`)
- `--output-xlsx PATH`: Optional output path for an annotated copy of the Excel bank statement (`.xlsx`) with a `Matched Invoice` column, light-red unmatched transaction rows, and an `Unmatched Invoices` worksheet
- `--amount-tolerance FLOAT`: Allowed amount difference for matching (default: `0.01`)
- `--date-window-days INT`: Preferred date window in days between invoice and bank transaction (default: `14`)
- `--max-group-size INT`: Maximum number of transactions combined in a many-to-one match (default: `5`)
- `--default-currency TEXT`: Fallback 3-letter currency code (e.g. `EUR`, `USD`) when the bank statement has no currency
- `--auto-start-ollama/--no-auto-start-ollama`: Auto-start `ollama serve` if local Ollama is not running (default: enabled)

## Running Tests

```bash
pytest
```
