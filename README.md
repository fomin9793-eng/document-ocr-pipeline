# Document OCR Pipeline

Batch transcription of thousands of photographed paper pages with vision LLMs: verbatim text, page numbers, document types, dates, signatures and corrections, assembled into searchable volumes with an Excel-ready index.

## Problem → Solution

A large paper archive (tens of bound volumes, ~15,000 pages) existed only as phone photos. Reading and indexing it by hand would take months, and classic OCR fails on handwriting, stamps and poor photos.

This tool sends each photo to a vision model through OpenRouter, receives a strict JSON description of the page, and rebuilds the archive as Markdown volumes plus a CSV index. It runs unattended, survives interruptions, stays within a hard budget, and re-reads only the difficult pages with a stronger model.

## Features

- **Verbatim transcription** in the original language, with `[illegible]` markers instead of guesses
- **Structured metadata** per page: page number, document type, date, author, persons, signatures, corrections, stamps, confidence
- **Two-model pilot**: runs a cheap and a strong model on the same sample and builds a side-by-side HTML report with a cost forecast for the whole archive
- **Targeted recheck**: only low-confidence (or handwritten) pages go to the expensive model
- **Resumable and parallel**: thread pool, per-photo result files, exponential backoff on 429/5xx, safe to stop and restart
- **Budget control**: every call's cost is logged to `costs.jsonl`; a hard USD limit stops the run
- **Privacy option**: routes only to providers that do not train on submitted data
- **Archive assembly**: groups pages into volumes by detected covers, reports missing and duplicate page numbers

## Architecture

```mermaid
flowchart LR
    A[photos/ <br> phone photos] --> B[order by EXIF time]
    B --> C{pilot}
    C -->|model A + model B| D[pilot.html <br> quality & cost comparison]
    B --> E[run <br> cheap vision model, 6 workers]
    E --> F[work/ocr/*.json]
    F --> G{low confidence?}
    G -->|yes| H[recheck <br> strong model]
    H --> I[work/recheck/*.json]
    F --> J[assemble]
    I --> J
    J --> K[volumes/*.md]
    J --> L[index.csv]
    J --> M[page_check.txt <br> gaps & duplicates]
    E -.-> N[(costs.jsonl <br> budget stop)]
```

## Tech stack

Python 3 · `requests` · Pillow (EXIF ordering, resizing) · `concurrent.futures` · OpenRouter API (Gemini, Claude vision models) · JSON / CSV / Markdown

## How to run

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...        # see .env.example

# put photos into ./photos (subfolders allowed)
python doc_ocr.py models gemini      # choose models and check prices
python doc_ocr.py pilot 40           # compare two models on 40 pages -> work/pilot.html
python doc_ocr.py run                # transcribe everything (restartable)
python doc_ocr.py recheck            # re-read difficult pages
python doc_ocr.py assemble           # build volumes and index
python doc_ocr.py status             # progress and spend
```

Settings (models, workers, budget, recheck policy) are at the top of `doc_ocr.py`.

## Example output

`examples/output/` contains output generated from **fictional** sample pages:
- `sample_page_result.json` — model answer for one page
- `volume_01.md` — an assembled volume
- `index.csv` — page index
- `page_check.txt` — gap report (page 3 is detected as missing)

## Real-world use

Used to digitise and index a ~15,000-page archive. Downstream analysis modules (entity-based extraction of amounts with verbatim-quote verification, exported to Excel) are kept private because they are tied to confidential data.

## Author

Anton Fomin — [github.com/fomin9793-eng](https://github.com/fomin9793-eng) — Fomin9793@gmail.com

See [LICENSE](LICENSE): published for portfolio review; all rights reserved.
