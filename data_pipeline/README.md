# Assignment 4: filtering Common Crawl into training data

My implementation of the components of Stanford CS336 (Spring 2025) Assignment 4: HTML text extraction, language identification, PII masking, harmful-content and quality classifiers, Gopher quality rules, exact and fuzzy deduplication, a parallel end-to-end pipeline, and a small training comparison of filtered vs. unfiltered text.

The course runs this on a cluster with its own copies of the data and classifiers. Here everything runs on a MacBook (Apple M5, 10 cores, 24 GB), on one WARC file and six WET files downloaded from Common Crawl. Every number below was produced by a script in this repository; raw results are in [`results/`](results/).

## Data and models downloaded

All downloads live in the gitignored `data/` folder.

| File | Source | Size |
|---|---|---|
| `data/cc/sample.warc.gz` (WARC 00000 of segment 1791170053823.21, crawl CC-MAIN-2026-43, October 2026) | data.commoncrawl.org | 924 MB |
| `data/cc/sample.warc.wet.gz` (the matching WET file) | data.commoncrawl.org | 64 MB |
| `data/cc/wet_extra/extra_{1..6}.warc.wet.gz` (WET 00000 of six other segments of the same crawl) | data.commoncrawl.org | 6 × ~64 MB |
| `data/classifiers/lid.176.bin` (fastText language ID) | dl.fbaipublicfiles.com | 131 MB |
| `data/classifiers/dolma_jigsaw_nsfw.bin`, `dolma_jigsaw_hatespeech.bin` (the Dolma Jigsaw classifiers the assignment uses) | huggingface.co/allenai/dolma-jigsaw-fasttext-bigrams-{nsfw,hatespeech} | 992 MB each |
| `data/wiki/enwiki-20231101-train-00002-of-00041.parquet` (156k English Wikipedia articles) | huggingface.co/datasets/wikimedia/wikipedia | 280 MB |

The exact Common Crawl paths are in `data/cc/SOURCE.txt` and `data/cc/extra_wet.paths`. The assignment suggests a CC-MAIN-2025 crawl; I used the most recent complete crawl at the time (CC-MAIN-2026-43).

Extra Python packages: `fastwarc`, `resiliparse` (both install from prebuilt macOS arm64 wheels), `fasttext` 0.9.3, `scipy` (for A3). `pyarrow` and `tiktoken` were already installed.

## What maps to what

| Assignment section | Code | Tests |
|---|---|---|
| 2.1 Reading WARC/WET | `extract.py`: `iter_warc_html`, `iter_wet` (FastWARC) | |
| 2.2 HTML to text, encoding | `extract.py`: `decode_html`, `extract_text_from_html_bytes` (Resiliparse) | `tests/test_data_extract.py` |
| 2.3 Language ID | `classifiers.py`: `identify_language` | `tests/test_data_extract.py` |
| 2.4 PII masking | `pii.py`: `mask_emails`, `mask_phone_numbers`, `mask_ips` | `tests/test_data_pii.py` (35 cases) |
| 2.5 Harmful content | `classifiers.py`: `classify_nsfw`, `classify_toxic_speech` | |
| 2.6 Gopher quality rules | `gopher.py`: `gopher_quality_filter` | `tests/test_data_gopher.py` |
| 2.7 Quality classifier | `scripts/data_train_quality.py`, `classifiers.py`: `quality_score` | |
| 3 Exact line dedup, MinHash + LSH | `dedup.py` (NumPy only, no datasketch) | `tests/test_data_dedup.py` |
| 4 Pipeline, parallelism | `pipeline.py`, `scripts/data_run_pipeline.py` | |
| 4 Training on filtered data | `scripts/data_make_lm_corpora.py`, `scripts/data_train_compare.sh` | |

## Results

### HTML to text, and comparison with Common Crawl's WET files

The WARC file holds 22,022 HTTP responses, of which 21,651 are HTML. `scripts/data_compare_wet.py` extracts all of them in 30 s on 6 processes ([`results/extraction_vs_wet.json`](results/extraction_vs_wet.json)).

Encoding: 21,260 pages (98.2%) decode as strict UTF-8; 246 more use their declared HTTP charset; the remaining 145 rely on Resiliparse's `detect_encoding` (mostly cp1252, GB18030, cp1251 and Shift-JIS). 497 pages (2.3%) produce no text at all. These are mostly JavaScript-rendered pages or empty bodies.

Of the 21,651 pages, 21,454 have a WET record (matched by `WARC-Refers-To`). Comparing my extraction with the WET text of the same page:

| | |
|---|---|
| word-set Jaccard, median (10th–90th percentile) | 0.95 (0.76–0.99) |
| pages with Jaccard ≥ 0.9 / < 0.5 | 72.8% / 3.6% |
| my text length ÷ WET length, median | 1.08 |
| identical after collapsing whitespace | 110 pages (0.5%) |

The two extractions contain mostly the same words, but they are laid out differently. A diff of a few pages shows the main differences:
- The WET text begins with the page `<title>`; Resiliparse leaves it out.
- Resiliparse puts a blank line between block elements and renders each `<li>` as a line starting with "•".
- Resiliparse keeps image alt text, while WET keeps some form placeholder text.

This difference in layout matters later. The bullets alone are enough to fail one of Gopher's rules (see below).

### Language identification

fastText `lid.176.bin` on the 21,154 non-empty pages ([`results/langid.json`](results/langid.json)):
- **42.4% of documents are English** (41.2% of characters). Next come Russian (6.6%), German (6.5%), French (5.2%), Spanish (4.9%), Japanese (4.9%) and Chinese (4.8%).
- Confidence on English pages is low: the median P(en) is 0.78, and 25% of English pages score below 0.64. Navigation menus, product names and mixed-language boilerplate pull the score down.

**Spot check.** I drew 50 random pages (seed 0) and labeled each one myself by reading its text: 600 characters, more where the page was mixed. The labels are in [`results/langid_labels.json`](results/langid_labels.json). The top-1 prediction agreed with my label on **50 of 50**. Three pages were genuinely mixed-language, and I labeled them by their majority language:
- an English UI over a Finnish product listing
- an English page with German image captions
- Traditional Chinese with English category names

So the sample is too small to find errors, but it does show a threshold problem. At P(en) ≥ 0.65, 8 of the 25 pages I labeled English would be dropped, all of them English pages heavy with navigation. At 0.5, none were dropped and no non-English page got through. **The pipeline uses 0.5.**

### PII masking

Regexes for email addresses, US-style phone numbers (optional +1, area code with or without parentheses, separators space, dot or dash) and IPv4 addresses (each octet 0–255). Look-arounds stop matches inside longer digit runs. The tests cover tricky positives (sentence-final periods, `+tag` addresses, `(283) 182 3829`) and negatives (16-digit card numbers, ZIP+4, `256.1.1.1`, `1.2.3.4.5`).

Across the 8,050 English pages of the WARC there are 4,034 email matches (on 2,055 pages), 5,786 phone matches (1,952 pages) and 167 IPv4 matches (28 pages) ([`results/pii_counts_english.json`](results/pii_counts_english.json)). I read 25 random matches of each type in context ([`results/spotchecks.json`](results/spotchecks.json)):

| Type | Real PII | False positives |
|---|---|---|
| email | 25 / 25 | 0 |
| phone | 23 / 25 | 2: a 10-digit product SKU, a company registration number |
| IPv4 | **5 / 25** | 20: report section numbers like `7.8.4.1` (15), legal section numbers (2), software version strings (3) |

The email pattern works well. The phone pattern is good, but it cannot tell a phone number from any other 10 digits. It also masks non-US numbers only partly: for `+91 …`, the country code stays. The IPv4 pattern is mostly wrong on web text, because dotted four-part numbers are far more often outline numbering than addresses. It errs toward recall on purpose (masking a section number costs little), but 20% precision is poor. A context rule, such as rejecting matches followed by ". " and a capitalised word, would help. I did not add one.

### Harmful content

The Dolma Jigsaw fastText classifiers, applied to the English pages with a cutoff of P > 0.5. They flag 33 pages as NSFW and 64 as toxic (0.4% and 0.8%). I read the 20 top-scoring pages for each classifier and 20 random unflagged pages ([`results/spotchecks.json`](results/spotchecks.json)):
- **NSFW:** 17 of the top 20 are pornographic pages. The 3 false positives are near-empty pages (an error message, an HTML fragment, a shop stub) with under ~40 words.
- **Toxic:** the top 20 are the *same* pornographic pages (17), plus 3 near-empty pages. None was hate speech or harassment. Jigsaw's "toxic" label includes obscenity, so on web pages this classifier mostly duplicates the NSFW one.
- **Random unflagged:** 20 of 20 benign. No missed harmful content, though 20 pages is too few to measure recall.

### Gopher quality rules

The four rules the assignment asks for:
- 50 to 100,000 words
- mean word length between 3 and 10 characters
- at most 30% of lines ending in an ellipsis
- at least 80% of words containing a letter

`gopher_failures(full=True)` adds three more of the paper's rules: the symbol-to-word ratio, the bullet-line fraction, and the stop-word count. The pipeline uses the four rules only.

On the English WARC pages, 2,420 of 8,050 (30%) fail at least one rule. The per-rule counts are below (a page can fail several):

| Rule | Pages failing |
|---|---|
| < 80% alphabetic words | 1,950 |
| word count | 512 |
| ellipsis lines | 227 |
| mean word length | 25 |

**The alphabetic-words rule is mostly measuring the extractor.** Resiliparse renders every list item with a standalone "•", and navigation menus are long lists. If standalone bullet and separator tokens (`• | - – · » › /`) are ignored, only **270 of the 1,950** pages still fail ([`results/gopher_bullets.json`](results/gopher_bullets.json)). The same pages extracted by Common Crawl's WET pipeline fail Gopher at 13%, not 30% (`funnel_wetval.json`). Gopher's thresholds were tuned on DeepMind's own extraction, so they should be re-checked for each extractor. I kept the rule as specified and report the effect, rather than tuning it silently.

### Quality classifier

The assignment's positives are pages linked from Wikipedia. Fetching those means crawling tens of thousands of third-party URLs, so I used a documented proxy: **Wikipedia article text** (positives) against **random English Common Crawl text** (negatives). The negatives come from a WET file of a different crawl segment (`extra_1`), so the classifier never scores a page it was trained on. Both sides keep only documents with at least 100 words, have their whitespace collapsed, and are truncated to the first 500 words.

There are 7,433 documents per class, with a 90/10 split. fastText was trained with 5 epochs, lr 0.5, word bigrams and dimension 64. **Held-out accuracy is 98.7%** (precision 98.2%, recall 99.0% for the Wikipedia class) ([`results/quality_classifier.json`](results/quality_classifier.json)).

That accuracy is high because the task is easy, not because the classifier measures quality well. Wikipedia text has no navigation, no prices and a recognisable register, so the classifier is close to a boilerplate detector:
- On raw English Common Crawl pages it gives the median page **P(wiki) = 2 × 10⁻⁵**. The first 500 words of most pages are menus.
- After exact line dedup has removed cross-page boilerplate, the scores spread out (median 3.8 × 10⁻⁴, 90th percentile 0.15).

I made two pipeline decisions from this. The quality filter runs **after** line dedup. Its threshold, **P(wiki) ≥ 3 × 10⁻⁴**, is about the median score, so it keeps roughly the better half. Because the probabilities are not calibrated for web text, the score is used as a ranking, not as an absolute probability.

**It is a weak ranker.** I read 12 random line-deduplicated pages on each side of the threshold:
- *Above:* mostly prose (a news profile, a law-firm post about a data breach, a student-essay page, a celebrity-news article, a camper-van story, a restaurant review). But it also kept two product pages, a page of "lorem ipsum" placeholder text, and an SEO-spam casino article.
- *Below:* mostly landing, product, category, support-ticket and login pages. It also dropped a church ministry page and an AI-industry article that scored just under the threshold.

A classifier with positives that look like good *web* pages, as in the assignment's design, should do better.

### Deduplication

**Exact line dedup** counts each line by a 16-byte BLAKE2b hash over the whole corpus, then removes every copy of each repeated line. Blank lines are exempt, because removing them would delete every paragraph break.

**MinHash + LSH** works as follows:
- Normalise the text: NFD, strip accents, lowercase, punctuation becomes spaces, collapse whitespace.
- Take word 5-grams, hashed with CRC32.
- Build a signature from 120 hashes, h(x) = (ax + b) mod (2³¹ − 1).
- Split the signature into 20 bands of 6 rows. This gives candidate probability ≥ 0.99 at Jaccard 0.8. The assignment's example of 100 hashes in 10 bands catches only ~68% of pairs at exactly 0.8.
- Verify each candidate pair with the exact Jaccard similarity of the n-gram sets, then cluster with union-find.
- Keep one random member per cluster.

The tests plant near-duplicates (1% of words changed, Jaccard > 0.8) among random documents, alongside heavily edited copies (30% of words changed) that must *not* be merged. They also check that a signature estimates Jaccard within its standard error, and that formatting-only changes are caught.

On real data:

| Corpus | Non-blank lines before / after line dedup | Documents removed by MinHash |
|---|---|---|
| WARC sample (5,588 pages after Gopher) | 778,680 / 396,830 (−49%) | 0 of 2,803 |
| 5 WET files (36,083 pages after Gopher) | 5,636,107 / 1,977,399 (−65%) | 21 of 18,962 (2 clusters of 4 and 19 pages) |

Line dedup removes half to two thirds of all lines. Most of that is boilerplate repeated across pages of the same site. Fuzzy dedup finds almost nothing here, because Common Crawl already deduplicates URLs within a crawl and each file is a random 1/100,000 slice of it. Near-duplicates become common only when many files of a crawl, or many crawls, are combined.

### End-to-end funnel

`scripts/data_run_pipeline.py` runs in two stages ([`results/funnel_warc.json`](results/funnel_warc.json)):
- **Stage 1, per document, on 6 worker processes:** extraction, language ID, harmful classifiers, Gopher. It scored the whole WARC in **15 s**. The workers are forked after the 2 GB of fastText models are loaded, so they share them copy-on-write.
- **Stage 2, whole corpus:** line dedup, quality, MinHash and PII masking. It takes about 1 s here.

Tokens are GPT-2 tokens of the extracted text.

**WARC sample (my Resiliparse extraction):**

| Stage | Documents | Tokens | Tokens kept |
|---|---|---|---|
| HTML responses | 21,651 | 79.2M | 100% |
| non-empty text | 21,154 | 79.2M | 100% |
| English, P(en) ≥ 0.5 | 8,050 | 16.3M | 20.6% |
| not NSFW / toxic | 7,983 | 15.9M | 20.1% |
| passes Gopher rules | 5,588 | 11.4M | 14.4% |
| exact line dedup (documents left with ≥ 50 words) | 5,354 | 8.2M | 10.3% |
| quality classifier, P(wiki) ≥ 3e-4 | 2,803 | 4.7M | 5.9% |
| MinHash dedup, then PII masking | 2,803 | 4.7M | 5.9% |

PII masking replaced 927 emails, 1,168 phone numbers and 35 IPv4 strings in the 2,803 kept pages.

**Five WET files (Common Crawl's extraction), used for training below** ([`results/funnel_wet.json`](results/funnel_wet.json)). Scoring took 39 s:

| Stage | Documents | Tokens |
|---|---|---|
| input | 105,667 | 348.9M |
| English | 41,997 | 68.4M |
| not NSFW / toxic | 41,600 | 67.9M |
| Gopher | 36,083 | 60.5M |
| line dedup | 32,967 | 38.7M |
| quality | 18,962 | 26.1M |
| MinHash + PII | 18,941 | 26.1M (7.5% of input) |

Language ID removes the most text: 79% of tokens, since only 42% of documents are English and non-English text uses more GPT-2 tokens per character. Line dedup and the quality filter come next.

**Examples.** These are from `scripts/data_examples.py warc`, seed 0. I describe them rather than quote them.
- *Kept:* a structured explainer on marketing tools; a local-news profile of a software developer; a travel-guide review of a restaurant. Line dedup removed most of their site menus, though not all: menu items that appear on only one page of a site in this sample survive.
- *Removed by Gopher:* an online-shop product page, a game wiki item page and an event login page. All three fail the alphabetic-words rule: they are almost entirely bullet-separated menu items.
- *Removed after line dedup or by the quality filter:* a car-parts store category page; a legal-database landing page that shows only metadata and a paywall; an empty blog category page whose text is a repeated menu.
- *Removed as harmful:* explicit pornographic video pages, plus one lingerie shop. It is debatable whether the shop is harmful, but it is clearly NSFW-adjacent.

### Filtered vs. unfiltered training

Two identical models were trained, differing only in the training text:
- **Same setup:** the A1 Transformer in the 256x4 shape (5.8M non-embedding parameters), same seed, same schedule (lr 4e-3, cosine), the same 10M training tokens each, and a shared 10k BPE vocabulary. The vocabulary was trained on 50 MB of each corpus, so it is not tuned to only one side.
- **Filtered:** the pipeline's output for five WET files (18,941 documents, 32.6M tokens).
- **Unfiltered:** the raw WET documents from the same five files, in every language, with no filtering, in random order, capped at 300 MB (38,692 documents, 112M tokens).
- **Evaluation:** both are evaluated on the same held-out text, the pipeline's output for a WET file from a different crawl segment that neither model saw (`scripts/data_make_lm_corpora.py`, `scripts/data_train_compare.sh`).

| Training text | Validation loss on held-out filtered text | Perplexity |
|---|---|---|
| Filtered | **4.835** | 126 |
| Unfiltered | 5.436 | 230 |

With the same number of training tokens, the model trained on filtered text reaches a loss 0.60 nats lower on clean English web text. That is 45% lower perplexity.

How far this goes:
- **The evaluation set favours the filtered model.** It is drawn from the same distribution as the filtered training data. The unfiltered model spent much of its capacity on other languages, navigation menus and boilerplate. So this shows that filtering concentrates a small model's capacity on the target distribution, not that filtered data is better in general. The course evaluates on downstream benchmarks; at 5.8M parameters those would be at chance.
- **One seed, one size, 10M tokens.** I didn't measure run-to-run variance. The gap is large next to the differences between runs in the A3 study, but it is still one comparison.
- **Throughput is not comparable.** The filtered run took 14.8 min and the unfiltered 9.9 min. That reflects other jobs sharing the GPU, not the data.

## Limitations

- **Small sample.** One WARC (21,651 pages) and five WET files (105,667 pages) are about 0.006% of one crawl. Rates such as 0.4% NSFW will vary between files.
- **Hand checks are small, and I did them myself.** 50 language labels and 25 PII matches per type are spot checks, not evaluations. With 50 of 50 correct, language-ID accuracy could still plausibly be as low as ~93% (95% Clopper–Pearson lower bound).
- **The quality classifier is a proxy of a proxy.** Wikipedia text stands in for pages linked from Wikipedia. It mainly separates boilerplate from prose, and its threshold is a quantile, not a calibrated probability.
- **IPv4 masking has 20% precision** on web text, as measured above.
- **The Gopher alphabetic-words rule depends on the extractor**, as shown above. Thresholds were not re-tuned.

## Reproduce

```bash
uv pip install --python .venv/bin/python fastwarc resiliparse fasttext scipy
# downloads: see the table above (curl into data/cc, data/classifiers, data/wiki)
export PYTHONPATH=.
python scripts/data_compare_wet.py data/cc/sample.warc.gz data/cc/sample.warc.wet.gz
python scripts/data_langid.py sample && python scripts/data_langid.py report
python scripts/data_train_quality.py --wiki data/wiki/enwiki-20231101-train-00002-of-00041.parquet \
    --cc data/cc/wet_extra/extra_1.warc.wet.gz --n 8000
python scripts/data_run_pipeline.py score --warc data/cc/sample.warc.gz --name warc
python scripts/data_run_pipeline.py funnel --name warc
python scripts/data_spotcheck.py pii; python scripts/data_spotcheck.py harmful
python scripts/data_spotcheck.py counts; python scripts/data_spotcheck.py bullets
python scripts/data_run_pipeline.py score --wet data/cc/wet_extra/extra_{2,3,4,5,6}.warc.wet.gz --name wet
python scripts/data_run_pipeline.py funnel --name wet
python scripts/data_run_pipeline.py score --wet data/cc/sample.warc.wet.gz --name wetval
python scripts/data_run_pipeline.py funnel --name wetval
python scripts/data_make_lm_corpora.py
python scripts/train_tokenizer.py data/lm/tok_mix.txt --vocab-size 10000 --out runs/data_tok --processes 6
for n in filtered_train unfiltered_train filtered_valid; do
  python scripts/tokenize_data.py data/lm/$n.txt runs/data_tok data/lm/$n.npy; done
TOKENS=1e7 scripts/data_train_compare.sh    # the run reported above used 10M tokens per model
.venv/bin/python -m pytest tests/test_data_*.py
```

## References

- Rae et al., *Scaling Language Models: Methods, Analysis & Insights from Training Gopher* (2021), Appendix A
- Joulin et al., *Bag of Tricks for Efficient Text Classification* (2016): fastText
- Soldaini et al., *Dolma: an Open Corpus of Three Trillion Tokens* (2024): the Jigsaw classifiers
- Broder, *On the Resemblance and Containment of Documents* (1997): MinHash
- Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets*, ch. 3: LSH banding
- Bevendorff et al., Resiliparse / FastWARC (ChatNoir project)
- Penedo et al., *The FineWeb Datasets* (2024); Li et al., *DataComp-LM* (2024): fastText quality filtering
