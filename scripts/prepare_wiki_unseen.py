"""Build an unseen-text control: English Wikipedia articles first created after OLMoE's
training data was released (September 2024), cut into prompts exactly like our WikiText-103
set.

OLMoE's training mix contains English Wikipedia, so our WikiText-103
prompts were very likely seen in training. Text written after the mix was released cannot
have been. This script, which needs internet but no GPU and no model weights (only the
tokenizer), writes:

  <out>/wiki2025.jsonl            32 x 256 token ids, the same layout as wikitext.jsonl
  <out>/wiki2025_manifest.json    every article (page id, title, creation time, first edit,
                                  revision used), the filters and the chunk offsets
  <out>/wiki2025_text.txt         the formatted text stream the prompts were cut from

Selection (English Wikipedia's public API):
1. Candidates: the page-creation log of the article namespace, read from the start of each
   month in [--start, --end] (at most --max-log entries a month). Renamed pages are logged
   separately, so these are new pages, not old pages under a new title.
2. A page must still exist, not be a redirect, disambiguation page or "List of ..." page,
   and be at least --min-bytes long.
3. Its first revision must be after --cutoff, and a human-written first edit summary must
   not say that the text was copied, split, merged or translated from elsewhere (Wikipedia
   requires such an attribution when text is reused), so the text itself is new, not only
   the page. Automatic summaries ("Created page with '...'") only quote the page's own
   opening text and are not checked.
4. Its plain text, without references and link sections, must have at least --min-words
   words. Up to --per-month articles per month are taken, in creation order.

Formatting follows WikiText-103 (raw): headings as " = = Heading = = ", punctuation
separated by spaces, "@-@", "@,@" and "@.@" inside hyphenated words and numbers. The text
is then tokenized as one stream and cut into --n chunks of --length tokens at evenly
spaced offsets, as scripts/prepare_data.py does for WikiText.

    python scripts/prepare_wiki_unseen.py --out data/prompts
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests
from transformers import AutoTokenizer

from moe_offload.config import OLMOE_ID, OLMOE_REVISION

API = "https://en.wikipedia.org/w/api.php"
# Wikimedia asks automated clients to identify themselves; a generic project name, no personal details.
HEADERS = {"User-Agent": "cosc738-moe-offload-course-project/0.1 (research script; python-requests)"}
# Human-written edit summaries that say the text came from elsewhere (Wikipedia requires this
# attribution when text is split, copied, merged or translated). Automatic summaries
# ("Created page with '<start of the text>'") quote the page itself and are not checked.
REUSED = re.compile(r"\bsplit|\bcop(y|ied)\b|\bmerg(e|ed|ing)\b|translat|\bimport(ed)?\b|\battribut|content from|"
                    r"\bfrom \[\[|\[\[:[a-z\-]{2,12}:", re.I)
AUTO_SUMMARY = re.compile(r"^\s*Created page with ['\"]", re.I)
DROP_SECTIONS = {"see also", "references", "notes", "external links", "further reading", "bibliography",
                 "sources", "citations", "footnotes", "notes and references", "explanatory notes", "works cited"}


class Wiki:
    def __init__(self, pause: float):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.pause = pause
        self.calls = 0

    def get(self, **params) -> dict:
        params = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", **params}
        last = ""
        for attempt in range(8):
            try:
                r = self.s.get(API, params=params, timeout=60)
            except requests.RequestException as e:  # network hiccup: wait and retry
                last = repr(e)
                time.sleep(10 * (attempt + 1))
                continue
            self.calls += 1
            time.sleep(self.pause)
            if r.status_code == 200:
                data = r.json()
                if data.get("error", {}).get("code") == "maxlag":
                    time.sleep(5 * (attempt + 1))
                    continue
                if "error" in data:
                    raise RuntimeError(f"API error {data['error']}")
                return data
            # rate limited or server trouble: wait as long as the server asks, at least 10 s more each time
            last = f"HTTP {r.status_code}: {r.text[:200]!r}"
            wait = max(float(r.headers.get("Retry-After") or 0), 10 * (attempt + 1))
            print(f"  {last}; waiting {wait:.0f} s", flush=True)
            time.sleep(wait)
        raise RuntimeError(f"API failed after retries ({last}): {params}")


def months(start: date, end: date) -> list[date]:
    out, d = [], date(start.year, start.month, 1)
    while d <= end:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


def creations(w: Wiki, month: date, cont: str | None = None) -> tuple[list[dict], str | None]:
    """The next 500 article creations logged from the start of `month` (and where to go on)."""
    extra = {"lecontinue": cont} if cont else {}
    data = w.get(list="logevents", letype="create", lenamespace="0", ledir="newer", lelimit="500",
                 lestart=f"{month.isoformat()}T00:00:00Z", leprop="ids|title|timestamp|comment", **extra)
    nxt = data.get("continue", {}).get("lecontinue")
    return [e for e in data["query"]["logevents"] if e.get("pageid")], nxt


def page_info(w: Wiki, pageids: list[int]) -> dict[int, dict]:
    out = {}
    for i in range(0, len(pageids), 50):
        data = w.get(prop="info|pageprops", ppprop="disambiguation",
                     pageids="|".join(str(p) for p in pageids[i:i + 50]))
        for p in data["query"]["pages"]:
            out[p["pageid"]] = p
    return out


def first_revision(w: Wiki, pageid: int) -> dict:
    data = w.get(prop="revisions", pageids=str(pageid), rvlimit="1", rvdir="newer",
                 rvprop="ids|timestamp|comment|size")
    return data["query"]["pages"][0]["revisions"][0]


def plain_text(w: Wiki, pageid: int) -> tuple[str, int, str]:
    """Plain text of the current revision (with == headings ==), its revision id and title."""
    data = w.get(prop="extracts|revisions", pageids=str(pageid), explaintext="1", exsectionformat="wiki",
                 rvprop="ids|timestamp")
    p = data["query"]["pages"][0]
    return p.get("extract", ""), p["revisions"][0]["revid"], p["title"]


def drop_link_sections(text: str) -> str:
    """Remove reference / link sections (and everything under them up to the next heading of
    the same or a higher level)."""
    out, skip_level = [], None
    for line in text.splitlines():
        m = re.match(r"^(=+)\s*(.*?)\s*\1\s*$", line)
        if m:
            level = len(m.group(1))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if m.group(2).strip().lower() in DROP_SECTIONS:
                skip_level = level
                continue
        if skip_level is None:
            out.append(line)
    return "\n".join(out)


def wikitext_style(title: str, text: str) -> str:
    """Format like WikiText-103 (raw): ' = Title = ', ' = = Heading = = ', paragraphs as lines
    with a leading space, punctuation split off, @-@ / @,@ / @.@ inside words and numbers."""
    def tok(s: str) -> str:
        s = re.sub(r"(?<=\d),(?=\d)", " @,@ ", s)
        s = re.sub(r"(?<=\d)\.(?=\d)", " @.@ ", s)
        s = re.sub(r"(?<=\w)-(?=\w)", " @-@ ", s)
        s = re.sub(r"(\w)n't\b", r"\1 n't", s)
        s = re.sub(r"(\w)'(s|re|ve|ll|d|m)\b", r"\1 '\2", s)
        s = re.sub(r'([,;:!?()\[\]"“”])', r" \1 ", s)
        s = re.sub(r"\.(\s|$)", r" .\1", s)
        return re.sub(r"\s+", " ", s).strip()

    lines = [f" = {tok(title)} = ", ""]
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(=+)\s*(.*?)\s*\1$", line)
        if m:
            eq = " ".join("=" * len(m.group(1)))
            lines += ["", f" {eq} {tok(m.group(2))} {eq} ", ""]
        else:
            lines.append(f" {tok(line)} ")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/prompts"))
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--cutoff", default="2024-10-01", help="first revision must be after this (UTC)")
    ap.add_argument("--per-month", type=int, default=3)
    ap.add_argument("--max-log", type=int, default=3000, help="creation-log entries read per month at most")
    ap.add_argument("--min-bytes", type=int, default=8000, help="minimum page length (wikitext bytes)")
    ap.add_argument("--min-words", type=int, default=800, help="minimum words of plain text")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between API requests")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cutoff = datetime.fromisoformat(args.cutoff).replace(tzinfo=timezone.utc)

    w = Wiki(args.pause)
    tok = AutoTokenizer.from_pretrained(OLMOE_ID, revision=OLMOE_REVISION)
    tok.model_max_length = 10**9
    chosen, rejected = [], {}

    def reject(why: str) -> None:
        rejected[why] = rejected.get(why, 0) + 1

    seen_pages: set[int] = set()
    for month in months(date.fromisoformat(args.start), date.fromisoformat(args.end)):
        taken, read, cont = 0, 0, None
        before = dict(rejected)
        while taken < args.per_month and read < args.max_log:
            log, cont = creations(w, month, cont)
            log = [e for e in log if e["pageid"] not in seen_pages]
            read += len(log)
            info = page_info(w, sorted({e["pageid"] for e in log}))
            for e in log:
                if taken == args.per_month:
                    break
                seen_pages.add(e["pageid"])
                p = info.get(e["pageid"], {})
                if p.get("missing") or p.get("ns") != 0:
                    reject("deleted or not an article"); continue
                if p.get("redirect"):
                    reject("redirect"); continue
                if "disambiguation" in p.get("pageprops", {}):
                    reject("disambiguation"); continue
                if p["title"].startswith(("List of", "Lists of")):
                    reject("list"); continue
                if p.get("length", 0) < args.min_bytes:
                    reject(f"shorter than {args.min_bytes} bytes"); continue
                rev = first_revision(w, e["pageid"])
                created = datetime.fromisoformat(rev["timestamp"].replace("Z", "+00:00"))
                if created < cutoff:
                    reject("first revision before the cutoff"); continue
                comment = rev.get("comment", "")
                if not AUTO_SUMMARY.match(comment) and REUSED.search(comment):
                    reject("first edit says the text was reused"); continue
                raw, revid, title = plain_text(w, e["pageid"])
                text = drop_link_sections(raw)
                words = len(re.findall(r"\w+", text))
                if words < args.min_words:
                    reject(f"fewer than {args.min_words} words of text"); continue
                chosen.append({"pageid": e["pageid"], "title": title, "created": rev["timestamp"],
                               "first_revid": rev["revid"], "first_comment": comment[:300],
                               "revid": revid, "words": words, "text": wikitext_style(title, text)})
                taken += 1
            if cont is None:
                break
        delta = {k: v - before.get(k, 0) for k, v in rejected.items() if v - before.get(k, 0)}
        print(f"{month:%Y-%m}: {read} creations read, {taken} taken ({w.calls} API calls); rejected "
              + ", ".join(f"{k} {v}" for k, v in sorted(delta.items(), key=lambda kv: -kv[1])), flush=True)

    stream = "".join(a["text"] for a in chosen)
    ids = tok(stream, add_special_tokens=False)["input_ids"]
    stride = len(ids) // args.n
    if stride < args.length:
        raise SystemExit(f"only {len(ids)} tokens from {len(chosen)} articles: too few for {args.n} x {args.length}")
    offsets = [i * stride for i in range(args.n)]
    with (args.out / "wiki2025.jsonl").open("w", newline="\n") as f:
        for o in offsets:
            f.write(json.dumps({"ids": ids[o:o + args.length]}) + "\n")
    (args.out / "wiki2025_text.txt").write_text(stream, encoding="utf-8", newline="\n")
    manifest = {
        "domain": "wiki2025",
        "what": "English Wikipedia articles first created after the cutoff, formatted like WikiText-103 (raw)",
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tokenizer": {"id": OLMOE_ID, "revision": OLMOE_REVISION},
        "n": args.n, "length": args.length, "stream_tokens": len(ids), "chunk_offsets": offsets,
        "selection": {k: v for k, v in vars(args).items() if k not in ("out",)},
        "rejected": rejected, "api_calls": w.calls,
        "articles": [{k: v for k, v in a.items() if k != "text"} for a in chosen],
    }
    (args.out / "wiki2025_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                                     encoding="utf-8", newline="\n")
    print(f"\n{len(chosen)} articles, {len(ids)} tokens -> {args.n} x {args.length} prompts in {args.out / 'wiki2025.jsonl'}")
    print("rejected: " + ", ".join(f"{k}: {v}" for k, v in sorted(rejected.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
