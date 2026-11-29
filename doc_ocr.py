# -*- coding: utf-8 -*-
"""
doc_ocr.py — batch transcription of photographed document pages with vision LLMs (via OpenRouter).

Built for large paper archives (thousands of photographed pages in binders/volumes):
verbatim text, page numbers, document type, dates, signatures, corrections and stamps,
assembled into one Markdown file per volume plus a searchable CSV index.

Commands (run from the project folder):
  python doc_ocr.py models [filter]   — list vision models available on OpenRouter with prices
  python doc_ocr.py pilot [N]         — test run on N photos (default 40) with two models,
                                         side-by-side HTML report: work/pilot.html
  python doc_ocr.py run               — transcribe all photos (resumable: stop and restart any time)
  python doc_ocr.py recheck           — re-read difficult pages with a stronger model
  python doc_ocr.py assemble          — build volumes: work/volumes/*.md, work/index.csv, page-gap report
  python doc_ocr.py status            — progress and money spent

The API key is read from the OPENROUTER_API_KEY environment variable (see .env.example).
"""

import base64
import csv
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

try:
    import requests
    from PIL import Image, ImageOps
except ImportError:
    print("Missing libraries. Run:  pip install -r requirements.txt")
    sys.exit(1)

# ============================ SETTINGS ============================
BASE = Path(__file__).resolve().parent
PHOTOS = BASE / "photos"                        # input photos (all subfolders are scanned)
WORK = BASE / "work"                            # all results and logs

# OpenRouter model ids. Check exact names with:  python doc_ocr.py models
MODEL_OCR = "google/gemini-2.5-flash"           # cheap model for the bulk run
MODEL_CHECK = "anthropic/claude-sonnet-4.5"     # strong model for pilot comparison and rechecks

# Which pages to re-read with the strong model (recheck command):
#   "low"         — only where the cheap model reported low confidence
#   "handwritten" — additionally all handwritten pages
#   "none"        — no recheck
RECHECK = "low"

WORKERS = 6            # parallel requests
MAX_SIDE = 1600        # downscale photos to this long side (px) before sending
JPEG_QUALITY = 85
MAX_USD = 60.0         # hard budget stop ($)
DENY_TRAINING = True   # route only to providers that do not train on submitted data

API_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
# ==================================================================

PROMPT = """You are transcribing a photograph of one page (or a two-page spread) from a bound paper document file.

Rules:
- Transcribe the text VERBATIM in its original language, keeping the original spelling, punctuation and paragraphs.
- Mark unreadable fragments as [illegible]. Do not guess and do not correct anything.
- The page number is usually written by hand or stamped in the top right corner.
- If the photo shows a volume cover, set is_cover = true and put the volume number in volume_number_on_cover.
- If the photo shows a spread of two pages, return two objects in "pages" (left page first).
- Report corrections, erasures, additions, different inks, inconsistent dates and missing signatures.
- If the photo is not a document page (finger, empty frame, blurred), set doc_type = "not a page" and confidence = "low".

Answer with JSON ONLY, no explanations, exactly in this structure:
{"pages": [{
  "is_cover": false,
  "volume_number_on_cover": null,
  "sheet_number": "145",
  "doc_type": "meeting minutes",
  "doc_date": "2024-03-12",
  "author": "who drew up the document",
  "persons": ["people mentioned, with their role"],
  "text": "full text of the page",
  "handwritten": false,
  "signatures": "who signed / where signatures are missing",
  "corrections": "corrections, erasures, additions — where and what",
  "stamps_marks": "seals, stamps, notes",
  "illegible": ["what could not be read"],
  "confidence": "high"
}]}
confidence: high — everything read with certainty; medium — some doubtful places; low — much illegible or a poor photo."""

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
_lock = threading.Lock()
_stop = threading.Event()


# ------------------------------------------------------------------ utilities
def say(*a):
    print(*a, flush=True)


def api_key():
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k:
        say("API key not found. Set the OPENROUTER_API_KEY environment variable (see .env.example).")
        sys.exit(1)
    return k


_spent = None


def spent_usd():
    """Total spend, restored from work/costs.jsonl so the budget survives restarts."""
    global _spent
    if _spent is None:
        _spent = 0.0
        f = WORK / "costs.jsonl"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    _spent += float(json.loads(line).get("cost") or 0)
                except Exception:
                    pass
    return _spent


def log_cost(photo, model, usage, stage):
    rec = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "photo": photo,
        "model": model,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "cost": (usage or {}).get("cost"),
    }
    global _spent
    with _lock:
        spent_usd()
        _spent += float(rec["cost"] or 0)
        with open(WORK / "costs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def photo_list():
    """All photos in shooting order (EXIF timestamp). The order is cached in work/order.json."""
    cache = WORK / "order.json"
    files = sorted(p for p in PHOTOS.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        say(f"No photos found in {PHOTOS}.")
        sys.exit(1)
    if cache.exists():
        order = json.loads(cache.read_text(encoding="utf-8"))
        if len(order) == len(files):
            return [PHOTOS / r for r in order]
    say(f"Detecting shooting order of {len(files)} photos (one time)...")

    def key(p):
        ts = ""
        try:
            with Image.open(p) as im:
                exif = im.getexif().get_ifd(0x8769)
                ts = (exif.get(36867) or "") + "." + str(exif.get(37521) or "0").zfill(3)
        except Exception:
            pass
        return (ts or "9999", p.name)

    files.sort(key=key)
    rel = [str(p.relative_to(PHOTOS)) for p in files]
    cache.write_text(json.dumps(rel, ensure_ascii=False, indent=0), encoding="utf-8")
    return files


def out_path(photo, stage="ocr"):
    rel = photo.relative_to(PHOTOS)
    name = str(rel.with_suffix("")).replace(os.sep, "__").replace("/", "__")
    return WORK / stage / f"{name}.json"


def encode(photo, max_side=MAX_SIDE, quality=JPEG_QUALITY):
    with Image.open(photo) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def parse_json(text):
    """Tolerant JSON parsing: strips code fences and cuts out the outermost object."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        data = json.loads(t)
    except Exception:
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("no JSON in the answer")
        data = json.loads(t[a:b + 1])
    if isinstance(data, list):
        data = {"pages": data}
    if "pages" not in data:
        data = {"pages": [data]}
    return data


# ------------------------------------------------------------------ API request
def ask_model(photo, model, key, stage):
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encode(photo)}},
            ],
        }],
        "temperature": 0,
        "max_tokens": 8000,
        "usage": {"include": True},
    }
    if DENY_TRAINING:
        body["provider"] = {"data_collection": "deny"}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "X-Title": "doc-ocr-pipeline"}
    last_err = ""
    for attempt in range(6):
        if _stop.is_set():
            raise RuntimeError("stopped")
        try:
            r = requests.post(f"{API_URL}/chat/completions", headers=headers, json=body, timeout=180)
        except requests.RequestException as e:
            last_err = f"network: {e}"
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code in (429, 500, 502, 503, 504, 408):
            last_err = f"HTTP {r.status_code}"
            time.sleep(min(90, 5 * 2 ** attempt))   # exponential backoff
            continue
        if r.status_code == 402:
            _stop.set()
            raise RuntimeError("OpenRouter balance is empty (HTTP 402). Top up and run again.")
        if r.status_code == 404 and "data policy" in r.text.lower():
            _stop.set()
            raise RuntimeError(f"Model {model} is not available with training disabled. "
                               "Choose another model or set DENY_TRAINING = False.")
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        resp = r.json()
        if "error" in resp:
            last_err = str(resp["error"])[:300]
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        usage = resp.get("usage") or {}
        log_cost(str(photo.relative_to(PHOTOS)), model, usage, stage)
        content = resp["choices"][0]["message"].get("content") or ""
        try:
            data = parse_json(content)
        except Exception as e:
            last_err = f"could not parse JSON: {e}"
            if attempt >= 1:
                return {"pages": [], "error": last_err, "raw": content[:20000],
                        "model": model, "usage": usage}
            continue
        data["model"] = model
        data["usage"] = usage
        return data
    raise RuntimeError(f"failed after retries: {last_err}")


def process(photos, model, stage, label):
    """Parallel, resumable processing: photos with an existing result file are skipped."""
    key = api_key()
    (WORK / stage).mkdir(parents=True, exist_ok=True)
    todo = [p for p in photos if not out_path(p, stage).exists()]
    done0 = len(photos) - len(todo)
    say(f"{label}: total {len(photos)}, already done {done0}, remaining {len(todo)}. Model: {model}")
    if not todo:
        return
    start, ok, fail = time.time(), 0, 0
    errors_file = WORK / f"errors_{stage}.txt"

    def one(p):
        if _stop.is_set():
            return p, None, "stopped"
        if spent_usd() > MAX_USD:
            _stop.set()
            return p, None, f"budget limit of ${MAX_USD} reached"
        try:
            data = ask_model(p, model, key, stage)
            data["photo"] = str(p.relative_to(PHOTOS))
            out_path(p, stage).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            return p, data, None
        except Exception as e:
            return p, None, str(e)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(one, p) for p in todo]
        for i, f in enumerate(as_completed(futs), 1):
            p, data, err = f.result()
            if err:
                fail += 1
                with open(errors_file, "a", encoding="utf-8") as fh:
                    fh.write(f"{datetime.now():%Y-%m-%d %H:%M} {p.name}: {err}\n")
                if _stop.is_set() and fail == 1:
                    say("STOP:", err)
            else:
                ok += 1
            if i % 25 == 0 or i == len(todo):
                el = time.time() - start
                left = (len(todo) - i) * el / max(i, 1)
                say(f"  {done0 + i}/{len(photos)}  errors {fail}  spent ${spent_usd():.2f}  "
                    f"~{left / 60:.0f} min left")
    say(f"Done: {ok} ok, {fail} errors. Total spent ${spent_usd():.2f}.")
    if fail:
        say(f"Errors logged to {errors_file}. Just run the command again — it only fetches what is missing.")


# ------------------------------------------------------------------ commands
def cmd_models(filt=""):
    r = requests.get(f"{API_URL}/models", timeout=60)
    r.raise_for_status()
    rows = []
    for m in r.json().get("data", []):
        mods = (m.get("architecture") or {}).get("input_modalities") or []
        if "image" not in mods:
            continue
        if filt and filt.lower() not in m["id"].lower():
            continue
        pr = m.get("pricing") or {}
        try:
            pin, pout = float(pr.get("prompt", 0)) * 1e6, float(pr.get("completion", 0)) * 1e6
        except Exception:
            pin = pout = 0
        rows.append((pin + pout, m["id"], pin, pout))
    rows.sort()
    say(f"{'model':55} {'in $/1M':>10} {'out $/1M':>11}")
    for _, mid, pin, pout in rows:
        say(f"{mid:55} {pin:10.2f} {pout:11.2f}")
    say(f"\nVision models available: {len(rows)}")


def check_models(*models):
    try:
        ids = {m["id"] for m in requests.get(f"{API_URL}/models", timeout=60).json().get("data", [])}
    except Exception:
        return
    for m in models:
        if m not in ids:
            stem = m.split("/")[-1].split("-")[0]
            close = sorted(i for i in ids if stem in i)[:15]
            say(f"Model '{m}' not found on OpenRouter. Similar: {', '.join(close) or '—'}")
            say("Fix MODEL_OCR / MODEL_CHECK at the top of doc_ocr.py.")
            sys.exit(1)


def cmd_pilot(n=40):
    """Run two models on the same sample and build an HTML report to compare quality and cost."""
    check_models(MODEL_OCR, MODEL_CHECK)
    photos = photo_list()[:n]
    before = spent_usd()
    process(photos, MODEL_OCR, "pilot_a", "Pilot, model A")
    a_cost = spent_usd() - before
    process(photos, MODEL_CHECK, "pilot_b", "Pilot, model B")
    b_cost = spent_usd() - before - a_cost
    total = len(photo_list())
    html = [f"""<!doctype html><meta charset="utf-8"><title>Pilot</title>
<style>body{{font:14px sans-serif;margin:16px}} .row{{display:grid;grid-template-columns:320px 1fr 1fr;gap:12px;
border-top:2px solid #999;padding:12px 0}} img{{width:100%}} pre{{white-space:pre-wrap;background:#f6f6f6;padding:8px;
font:12px/1.4 monospace;max-height:600px;overflow:auto}} h3{{margin:0 0 6px}}</style>
<h1>Model comparison on {len(photos)} pages</h1>
<p><b>A</b> = {MODEL_OCR}: ${a_cost:.3f} → for the whole archive ({total} photos) ≈ <b>${a_cost / len(photos) * total:.0f}</b><br>
<b>B</b> = {MODEL_CHECK}: ${b_cost:.3f} → for the whole archive ≈ <b>${b_cost / len(photos) * total:.0f}</b></p>
<p>Check: page numbers, dates, names, handwriting, reported corrections.</p>"""]
    for p in photos:
        thumb = encode(p, 900, 70)
        cols = []
        for st in ("pilot_a", "pilot_b"):
            f = out_path(p, st)
            if not f.exists():
                cols.append("<pre>no answer</pre>")
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            parts = []
            for pg in d.get("pages", []):
                parts.append(f"page: {pg.get('sheet_number')} | {pg.get('doc_type')} | {pg.get('doc_date')} | "
                             f"confidence: {pg.get('confidence')} | handwritten: {pg.get('handwritten')}\n"
                             f"corrections: {pg.get('corrections')}\n\n{pg.get('text')}")
            if d.get("error"):
                parts.append("ERROR: " + d["error"])
            body = "\n\n=====\n\n".join(parts).replace("&", "&amp;").replace("<", "&lt;")
            cols.append(f"<pre>{body}</pre>")
        html.append(f'<div class="row"><div><h3>{p.name}</h3><img src="data:image/jpeg;base64,{thumb}"></div>'
                    f'<div><h3>A</h3>{cols[0]}</div><div><h3>B</h3>{cols[1]}</div></div>')
    (WORK / "pilot.html").write_text("\n".join(html), encoding="utf-8")
    say(f"\nComparison report: {WORK / 'pilot.html'}")


def cmd_run():
    check_models(MODEL_OCR)
    process(photo_list(), MODEL_OCR, "ocr", "Transcription")


def cmd_recheck():
    if RECHECK == "none":
        say("Recheck is disabled (RECHECK = none).")
        return
    check_models(MODEL_CHECK)
    pick = []
    for p in photo_list():
        f = out_path(p, "ocr")
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        pages = d.get("pages", [])
        bad = bool(d.get("error")) or not pages
        bad |= any(pg.get("confidence") == "low" for pg in pages)
        if RECHECK == "handwritten":
            bad |= any(pg.get("handwritten") for pg in pages)
        if bad:
            pick.append(p)
    say(f"Selected for recheck: {len(pick)} photos.")
    process(pick, MODEL_CHECK, "recheck", "Recheck")


def best_result(p):
    for st in ("recheck", "ocr"):
        f = out_path(p, st)
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("pages"):
                return d, st
    return None, None


def cmd_assemble():
    """Group pages into volumes by cover pages, write Markdown + CSV index, report gaps and duplicates."""
    vol_dir = WORK / "volumes"
    vol_dir.mkdir(parents=True, exist_ok=True)
    volumes, vol, missing = {}, 0, []
    for p in photo_list():
        d, st = best_result(p)
        if not d:
            missing.append(p.name)
            continue
        for pg in d["pages"]:
            if pg.get("is_cover"):
                try:
                    vol = int(re.sub(r"\D", "", str(pg.get("volume_number_on_cover"))) or vol + 1)
                except ValueError:
                    vol += 1
            volumes.setdefault(vol, []).append((p, st, d.get("model"), pg))

    idx_rows, report = [], []
    for v in sorted(volumes):
        items = volumes[v]
        md = [f"# Volume {v}\n"]
        nums = []
        for p, st, model, pg in items:
            sh = str(pg.get("sheet_number") or "").strip()
            m = re.search(r"\d+", sh)
            if m:
                nums.append(int(m.group()))
            head = f"## p. {sh or '?'} — {pg.get('doc_type') or ''}"
            if pg.get("doc_date"):
                head += f" ({pg['doc_date']})"
            md.append(head)
            md.append(f"*photo: {p.name}; model: {model}; confidence: {pg.get('confidence')}"
                      f"{'; handwritten' if pg.get('handwritten') else ''}*\n")
            if pg.get("author"):
                md.append(f"Author: {pg['author']}  ")
            for k, title in (("signatures", "Signatures"), ("corrections", "Corrections"),
                             ("stamps_marks", "Stamps/marks")):
                if pg.get(k):
                    md.append(f"{title}: {pg[k]}  ")
            if pg.get("illegible"):
                md.append(f"Illegible: {'; '.join(map(str, pg['illegible']))}  ")
            md.append("\n" + (pg.get("text") or "") + "\n\n---\n")
            idx_rows.append([v, sh, pg.get("doc_type"), pg.get("doc_date"), pg.get("author"),
                             "; ".join(pg.get("persons") or []), pg.get("confidence"),
                             "yes" if pg.get("handwritten") else "", pg.get("corrections") or "",
                             p.name, model])
        (vol_dir / f"volume_{v:02d}.md").write_text("\n".join(md), encoding="utf-8")
        if nums:
            s = set(nums)
            gaps = [n for n in range(min(nums), max(nums) + 1) if n not in s]
            dups = sorted({n for n in nums if nums.count(n) > 1})
            report.append(f"Volume {v}: pages {min(nums)}–{max(nums)}, photos {len(items)}; "
                          f"missing: {gaps[:200] or 'none'}; duplicates: {dups[:100] or 'none'}")
        else:
            report.append(f"Volume {v}: page numbers not recognised, photos {len(items)}")

    with open(WORK / "index.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Volume", "Page", "Document", "Date", "Author", "Persons", "Confidence",
                    "Handwritten", "Corrections", "Photo", "Model"])
        w.writerows(idx_rows)
    if missing:
        report.append(f"\nNot transcribed ({len(missing)}): {', '.join(missing[:300])}")
    (WORK / "page_check.txt").write_text("\n".join(report), encoding="utf-8")
    say("\n".join(report[:120]))
    say(f"\nVolumes: {vol_dir}\nIndex of all pages (opens in Excel): {WORK / 'index.csv'}\n"
        f"Missing and duplicate pages: {WORK / 'page_check.txt'}")


def cmd_status():
    photos = photo_list()
    for st in ("ocr", "recheck", "pilot_a", "pilot_b"):
        d = WORK / st
        if d.exists():
            say(f"{st:8}: {len(list(d.glob('*.json')))} of {len(photos)}")
    say(f"Total spent: ${spent_usd():.2f} (limit ${MAX_USD})")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    WORK.mkdir(exist_ok=True)
    args = sys.argv[1:] or ["help"]
    cmd = args[0]
    if cmd == "models":
        cmd_models(args[1] if len(args) > 1 else "")
    elif cmd == "pilot":
        cmd_pilot(int(args[1]) if len(args) > 1 else 40)
    elif cmd == "run":
        cmd_run()
    elif cmd == "recheck":
        cmd_recheck()
    elif cmd == "assemble":
        cmd_assemble()
    elif cmd == "status":
        cmd_status()
    else:
        say(__doc__)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _stop.set()
        say("\nInterrupted. Everything processed so far is saved — just run the command again.")
