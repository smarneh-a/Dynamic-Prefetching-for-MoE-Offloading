"""Download the pinned OLMoE snapshot and build fixed prompt sets.

Runs on a CPU node with internet access. Writes:
  <out>/wikitext.jsonl   token-id chunks from WikiText-103 (test split)
  <out>/fineweb.jsonl    token-id chunks from FineWeb-Edu (sample-10BT)
  <out>/code.jsonl       token-id chunks from Python files (codeparrot-clean-valid), only
                         with --domains code: the strong-shift control added 5 Dec
  <out>/manifest.json    model and dataset revisions, chunk length, source positions

--domains builds only the named sets and leaves the other files alone; the manifest gains
or updates only their entries. So adding the code set does not touch the WikiText and
FineWeb prompts that jobs A-F ran on:
    python scripts/prepare_data.py --domains code

Prompts are stored as token ids, so every later job sees exactly the same input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

from moe_offload.config import OLMOE_ID, OLMOE_REVISION

WIKITEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1", "test")
FINEWEB = ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train")
# Ungated, plain data files (no loading script), 61,373 rows; pinned to the commit checked
# on 5 Dec. Rows: repo_name, path, content, ...; only files whose path ends in .py are used.
CODE = ("codeparrot/codeparrot-clean-valid", None, "train")
CODE_REVISION = "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd"
CODE_FILE = "file-000000000054.json.gz"


def wikitext_chunks(tok, n: int, length: int) -> tuple[list[list[int]], list[dict]]:
    """Tokenize the whole test split as one stream; take n chunks spaced evenly through it."""
    from datasets import load_dataset  # only the WikiText and FineWeb sets need it

    name, config, split = WIKITEXT
    ds = load_dataset(name, config, split=split)
    text = "".join(ds["text"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    stride = len(ids) // n
    if stride < length:
        raise ValueError(f"wikitext stream has {len(ids)} tokens, too short for {n} x {length}")
    chunks, sources = [], []
    for i in range(n):
        start = i * stride
        chunks.append(ids[start:start + length])
        sources.append({"token_offset": start})
    return chunks, sources


def fineweb_chunks(tok, n: int, length: int) -> tuple[list[list[int]], list[dict]]:
    """Stream documents in order; keep the first n with at least `length` tokens."""
    from datasets import load_dataset

    name, config, split = FINEWEB
    ds = load_dataset(name, config, split=split, streaming=True)
    chunks, sources = [], []
    for row in ds:
        ids = tok(row["text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= length:
            chunks.append(ids[:length])
            sources.append({"doc_id": row.get("id")})
            if len(chunks) == n:
                break
    if len(chunks) < n:
        raise ValueError(f"only {len(chunks)} fineweb documents reached {length} tokens")
    return chunks, sources


def code_rows():
    """Rows of the pinned code dataset, in file order, read as a stream (only the bytes
    needed are downloaded). Its one data file is gzip-compressed JSON lines; read with
    huggingface_hub directly, so no dataset loader is involved."""
    import gzip

    from huggingface_hub import HfFileSystem

    path = f"datasets/{CODE[0]}@{CODE_REVISION}/{CODE_FILE}"
    with HfFileSystem().open(path, "rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def code_chunks(tok, n: int, length: int) -> tuple[list[list[int]], list[dict]]:
    """Stream Python files in order; keep the first n with at least `length` tokens, one
    chunk per file (its first `length` tokens), at most one file per repository so the
    prompts are not dominated by one project."""
    chunks, sources, repos = [], [], set()
    for row in code_rows():
        if not str(row.get("path", "")).endswith(".py") or row.get("repo_name") in repos:
            continue
        ids = tok(row["content"], add_special_tokens=False)["input_ids"]
        if len(ids) >= length:
            chunks.append(ids[:length])
            sources.append({"repo_name": row.get("repo_name"), "path": row.get("path"), "hash": row.get("hash")})
            repos.add(row.get("repo_name"))
            if len(chunks) == n:
                break
    if len(chunks) < n:
        raise ValueError(f"only {len(chunks)} code files reached {length} tokens")
    return chunks, sources


def write_jsonl(path: Path, chunks: list[list[int]]) -> None:
    with path.open("w") as f:
        for ids in chunks:
            f.write(json.dumps({"ids": ids}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/prompts"))
    parser.add_argument("--n", type=int, default=32, help="prompts per domain")
    parser.add_argument("--length", type=int, default=256, help="tokens per prompt")
    parser.add_argument("--domains", default="wikitext,fineweb",
                        help="prompt sets to build (wikitext, fineweb, code); others are left as they are")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = args.domains.split(",")
    builders = {"wikitext": (WIKITEXT, wikitext_chunks, None), "fineweb": (FINEWEB, fineweb_chunks, None),
                "code": (CODE, code_chunks, CODE_REVISION)}
    if unknown := [d for d in wanted if d not in builders]:
        raise SystemExit(f"unknown domains {unknown}; choose from {sorted(builders)}")

    print(f"downloading {OLMOE_ID} @ {OLMOE_REVISION}")
    path = snapshot_download(
        repo_id=OLMOE_ID,
        revision=OLMOE_REVISION,
        allow_patterns=["*.json", "*.safetensors"],
    )
    print(f"model snapshot: {path}")

    tok = AutoTokenizer.from_pretrained(OLMOE_ID, revision=OLMOE_REVISION)
    tok.model_max_length = 10**9  # tokenizing a long stream on purpose; silence the warning

    api = HfApi()
    mpath = args.out / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {
        "model": {"id": OLMOE_ID, "revision": OLMOE_REVISION},
        "length": args.length,
        "n_per_domain": args.n,
        "domains": {},
    }
    if (manifest["length"], manifest["n_per_domain"]) != (args.length, args.n):
        raise SystemExit(f"{mpath} has {manifest['n_per_domain']} x {manifest['length']} tokens per domain; "
                         f"build the new set with the same --n and --length")
    for domain in wanted:
        spec, build, pinned = builders[domain]
        print(f"building {domain} prompts")
        chunks, sources = build(tok, args.n, args.length)
        write_jsonl(args.out / f"{domain}.jsonl", chunks)
        manifest["domains"][domain] = {
            "dataset": spec[0],
            "config": spec[1],
            "split": spec[2],
            "dataset_revision": pinned or api.dataset_info(spec[0]).sha,
            "sources": sources,
        }
        print(f"  wrote {len(chunks)} x {args.length} tokens to {args.out / (domain + '.jsonl')}")

    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
