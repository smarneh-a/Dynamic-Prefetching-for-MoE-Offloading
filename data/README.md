# data/

Prompt sets used by the experiments. This folder holds the **unseen-text control**
(`wiki2025`). The WikiText-103, FineWeb-Edu and Python-code prompt sets are described in the
main [README](../README.md) ("Data" section) and are rebuilt with `scripts/prepare_data.py`.

## prompts/wiki2025: unseen-text control

| File | Content |
|---|---|
| `prompts/wiki2025.jsonl` | 32 prompts of 256 token ids, one JSON object per line: `{"ids": [...]}`. Same layout as `wikitext.jsonl`. |
| `prompts/wiki2025_manifest.json` | Every article used (page id, title, creation time, first revision id and edit summary, revision id of the text, word count), the selection settings, the rejected counts and the chunk offsets. |
| `prompts/wiki2025_text.txt` | The formatted text stream the prompts were cut from. |

SHA-256 of `wiki2025.jsonl`:
`ebbf4fbb88011e75f5da6b578f74cd726e419ab4c4cb6095bf978d5e4d3bb1ee` (the same file was used on
the cluster).

### Why

WikiText-103 is built from English Wikipedia, which is part of OLMoE's training data
(OLMoE-Mix, released September 2024). Prediction accuracy measured on WikiText could
therefore be inflated. This set uses Wikipedia articles created after the training data was
released: the same domain as WikiText, but text the model cannot have seen. It is a control,
not a domain shift.

### How it was built

Built on 5 Dec 2026 with `scripts/prepare_wiki_unseen.py` (default settings), from English
Wikipedia's public API. The script needs internet access and the OLMoE tokenizer, but no GPU
and no model weights.

1. **Candidates.** For each month from January 2025 to November 2026, the page-creation log
   of the article namespace is read from the start of the month (at most 3,000 entries a
   month). Renamed pages are logged separately, so these are new pages.
2. **Filters.** A page is kept only if:
   - it still exists and is an article, not a redirect, a disambiguation page or a
     "List of ..." page;
   - it is at least 8,000 bytes long;
   - its first revision is after 1 October 2024;
   - the first edit summary, when written by a person, does not say the text was split,
     copied, merged, translated or imported from elsewhere (Wikipedia requires such an
     attribution when text is reused). Automatic summaries ("Created page with '...'") only
     quote the page's own text and are not checked;
   - its plain text, without references and link sections ("See also", "References",
     "External links", ...), has at least 800 words.
3. **Selection.** The first 3 articles of each month that pass the filters, in creation
   order: 23 months x 3 = **69 articles**, created between 1 January 2025 and 1 November 2026.
4. **Formatting.** Each article is formatted like raw WikiText-103: the title as ` = Title = `,
   headings as ` = = Heading = = `, punctuation separated by spaces, and `@-@`, `@,@`, `@.@`
   inside hyphenated words and numbers.
5. **Prompts.** The 69 articles are joined into one stream and tokenized with the OLMoE
   tokenizer (`allenai/OLMoE-1B-7B-0924`, revision `6d84c48`), giving 152,307 tokens. The
   stream is cut into 32 chunks of 256 tokens at evenly spaced offsets (every 4,759 tokens),
   as `scripts/prepare_data.py` does for WikiText.

Rejected while selecting (counts from the manifest):

| Reason | Pages |
|---|---|
| redirect | 3,556 |
| shorter than 8,000 bytes | 498 |
| fewer than 800 words of text | 146 |
| disambiguation page | 22 |
| "List of ..." page | 17 |
| first edit says the text was reused | 14 |
| first revision before the cutoff | 1 |

To rebuild (the result can differ if articles have been edited or deleted since; the
manifest records the exact revisions used):

    python scripts/prepare_wiki_unseen.py --out data/prompts

### Limitation

The text is new, but the topics may not be: a new article can cover a subject, or cite
sources, that were in the training data.

### License

The text comes from English Wikipedia and is available under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The manifest lists the title,
page id and revision id of every article, which identifies the source and its authors' edit
history.
