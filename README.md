# Medvediev_nosql_2

Semantic search over arXiv scientific papers: **Pinecone** (vector database) + **`allenai/specter2_base`**
(embeddings).

## Pipeline

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `01_prepare_data.py` | Samples 10,000 papers (balanced by year and category) → `data/arxiv_subset.parquet` |
| 2 | `02_embed.py` | Embeddings of `title [SEP] abstract`, 768 dimensions, normalized → `embeddings/embeddings.npy` |
| 3 | `03_load_to_pinecone.py` | Creates the `arxiv-papers` index (cosine) and loads the vectors |
| 4 | `04_search.py` | Semantic search, filters, metric comparison |
| 5 | `05_chunking.py` | Fixed-size and semantic chunking |
| 6 | `06_hybrid_search.py` | BM25 + vectors + RRF |

Run: `python scripts/0N_<name>.py` (first `pip install -r requirements.txt` and set `PINECONE_API_KEY`).

**1. Data preparation** — 10,000 papers, 39 years (1986–2026):

![01_prepare_data.py](docs/images/01.jpg)

**2. Embeddings** — vector norm 1.0:

![02_embed.py](docs/images/02.jpg)

**3. Loading into Pinecone** — 10,000 vectors:

![03_load_to_pinecone.py](docs/images/03.jpg)

---

## 1.2. Choice of tools

### 1. Pinecone, Qdrant, Chroma

| | **Pinecone** | **Qdrant** | **Chroma** |
|---|---|---|---|
| **Deployment** | Managed cloud service (serverless or pods); self-hosting is not possible | Docker, Kubernetes, a single binary, or Qdrant Cloud | Embedded in the Python process, a standalone server, or Chroma Cloud |
| **License** | Proprietary, closed source, pay per use | Apache 2.0 (Rust) | Apache 2.0 |
| **Performance** | Scales effortlessly, but its internals cannot be tuned | Most control: HNSW, payload filters, quantization, sparse vectors | Enough for small and medium collections, less proven at large scale |
| **Trade-off** | Vendor lock-in, cost | You operate and tune it yourself | Simplicity costs maturity at scale |
| **When to choose** | Production with no administration, SLA and elasticity needed. Fits this pipeline: the index is created with a single API call | Data must stay on your own infrastructure, or complex filters and hybrid search are needed | Prototype, notebook, local application |

### 2. Why `specter2_base` and not `all-MiniLM-L6-v2`

The data are titles and abstracts of scientific papers, and search is needed by scientific topic. The model card
([huggingface.co/allenai/specter2_base](https://huggingface.co/allenai/specter2_base)) says:

> "SPECTER2 has been trained on over 6M triplets of scientific paper citations"

> "The base model is trained on citation links between papers"

That is, papers that cite each other are treated as close, not just papers that share similar words.
`all-MiniLM-L6-v2` is a general-purpose model for sentences of everyday language: it was not trained on scientific specifics. 
Its advantages are a smaller size (384 dimensions) and speed, but here accuracy on scientific text matters more.

### 3. What the model card says about the similarity metric

**Nothing: the card does not recommend any metric** (no mention of cosine, dot product, L2, or normalization). 
There is only an example that takes the first token:

```python
embeddings = output.last_hidden_state[:, 0, :]  # first token as the embedding
```

So the choice of metric is ours: `metric="cosine"` in the index and `normalize_embeddings=True` in
`02_embed.py`. For unit vectors, cosine, dot product and L2 give the same ranking.

**Why this matters when creating the index.** The metric and the dimension (768) are set when the index is created
and cannot be changed: to change them, the index has to be recreated and reloaded. 
A metric that does not match the vectors does not raise an error; it silently returns a wrong ranking.

## Why cosine = dot product for normalized embeddings

```
cos(a, b) = (a · b) / (‖a‖ · ‖b‖)
```

Normalization means `‖a‖ = ‖b‖ = 1`, so the denominator equals 1 and `cos(a, b) = a · b`. Geometrically:
`a · b = ‖a‖·‖b‖·cos θ`, and for unit vectors only `cos θ` remains.

Verified on the data: the norms of all 10,000 vectors lie between 0.9999998 and 1.0000001 (float32 error),
so cosine and dot product in `04_search.py` give identical scores and order.

---

## Search (`scripts/04_search.py`)

The query `"teaching machines to recognize objects in pictures"` (top) and `"reinforcement learning"`
without a filter and with filter A (`year >= 2021` and `category == "cs.LG"`):

![Semantic search and filter A](docs/images/04_1.jpg)

### Cosine, dot product and L2 (query `"reinforcement learning"`)

The bottom table of the screenshot shows the metrics on the normalized embeddings:

![Metric comparison on normalized embeddings](docs/images/04_2.jpg)

**1. Do the top-5 for cosine and dot product match?** Yes: the same 5 papers in the same order,
even with identical values (0.8777, 0.8658, …). The embeddings are normalized, and the query is encoded the same way.

**2. Does L2 differ?** The set and the order are the same, only the values differ, because L2 is a
distance (lower = closer). For unit vectors:

```
‖a − b‖² = 2 − 2·cos(a, b)
```

L2 is a monotonically decreasing function of cosine, so only the scale and the direction change.

**3. What if the embeddings were not normalized?** The metrics would stop agreeing:

- **Cosine** does not depend on vector length, so it would not change.
- **Dot product** = `‖a‖·‖b‖·cos`: long vectors get a higher score simply because of their length.
- **L2** depends on both direction and length.

Check: the same embeddings multiplied by a random factor of ×0.5–2 (`seed=42`):

![The same with random vector lengths](docs/images/04_3.jpg)

| Comparison with cosine | Shared in top-5 | Same order |
|------------------------|-----------------|------------|
| Dot product | 2 of 5 | no |
| L2 distance | 1 of 5 | no |

**Conclusion:** for non-normalized vectors, when meaning matters rather than length, use cosine or
normalize before loading. Our index uses `metric="cosine"`.

### Search comparison with filters

Filter A: `year >= 2021` and `cs.LG`; filter B: `year < 2015`.

The middle table of the screenshot is the filter comparison (the top one shows the results for filter B):

![Filter comparison](docs/images/04_2.jpg)

- **The filter is applied during the search:** Pinecone returns the 5 closest among the papers that pass it,
  rather than cutting items out of an already computed top-5.
- **A: 0 of 5 shared.** Without a filter the top-5 are papers from 1999–2017, mostly `cs.AI`/`cs.NE`. With the
  filter, only recent `cs.LG` papers remain. The best score is lower (0.8523 vs 0.8777): the pool is narrower (317 papers),
  not the results worse.
- **B: 2 of 5 shared.** 6,041 papers (60%) are from before 2015, so the condition is weak.
- **Category is the primary one only** (the first from the `categories` field): an RL paper whose primary category is `cs.AI` does not pass filter A.

"The last 5 years" is counted from the run date; the numbers shown are for 2026 (`year >= 2021`).

---

## Chunking (`scripts/05_chunking.py`)

The script splits the 30 papers with the longest abstracts in two ways, puts the chunks into two indexes
(`arxiv-chunks-fixed`, `arxiv-chunks-semantic`) and searches them with three queries.

- **Fixed-size:** 80 words, overlap 20.
- **Semantic:** whole sentences are joined until 80 words would be exceeded.

Statistics (`Fixed 80/N` — a chunk of 80 words, N words shared with the next one):

![Chunking statistics and the first query](docs/images/05_1.jpg)

| Strategy | Chunks | Cut a sentence | Sentences kept whole | Words stored / words in text |
|----------|--------|----------------|----------------------|------------------------------|
| Fixed 80/0 | 125 | 98% | 74% | 1.00× |
| Fixed 80/10 | 134 | 98% | 85% | 1.12× |
| **Fixed 80/20 (used)** | 151 | 99% | 91% | 1.28× |
| Fixed 80/40 | 202 | 99% | 97% | 1.79× |
| **Semantic ≤80** | 140 | 0% | 100% | 1.00× |

Results of the other two queries ("genetic algorithm…" and "dissipation in magnetized…"):

![Queries 2 and 3, fixed-size and semantic chunks](docs/images/05_2.jpg)

![Query 3, semantic chunks](docs/images/05_3.jpg)

### 1. Which strategy gives more meaningful chunks?

**Semantic.** Its chunks consist of whole sentences, so they start at the beginning of a thought and can be read on their own:
none of the 140 chunks cuts a sentence. In Fixed-size, 98–99% of chunks start or end mid-sentence.

Example from the query "reasoning under uncertainty…": fixed chunk #3 starts with
"to look at a distribution of probabilities…" — with no subject, while the semantic chunk from the same place
starts with "Cheeseman [1], Henrion [5] and others think it useful to look at a distribution…".

### 2. Are there cut sentences and how does this affect the embeddings?

**Yes, many:** with an overlap of 20 words, 149 of 151 chunks (99%) cut a sentence, and 9% of sentences
do not fit whole into any chunk (26% without overlap). Example at the boundary of two chunks:

```
... is key in addressing such uncertainties. Simply || fitting individual agents with precomputed coordination plans will not do ...
```

The model encodes only the text it sees, so a chunk that starts from a sentence fragment lacks its subject and
context, and a cut sentence is represented in each of the two chunks by only half.

### 3. How does overlap affect the number of chunks and coverage?

- **Count:** the step between chunks = `chunk_size − overlap`, so more overlap means more chunks:
  125 → 134 → 151 → 202 for overlap 0, 10, 20, 40.
- **Coverage:** every word lands in a chunk at any overlap, so word coverage is always
  100%. What grows is the share of sentences that stay whole in at least one chunk: 74% → 85% → 91% → 97%.
- **Cost:** repeated words are stored and embedded twice (1.00× → 1.12× → 1.28× → 1.79×), with more
  vectors and duplicates in the results. An overlap of 20 words (25% of a chunk) is a compromise: 91% of sentences whole at 1.28× storage.

---

## Hybrid search: BM25 + vectors + RRF (`scripts/06_hybrid_search.py`)

**"BERT fine-tuning"** (exact term):

![BERT fine-tuning](docs/images/06_1.jpg)

**"Yann LeCun convolutional networks"** (author name):

![Yann LeCun convolutional networks](docs/images/06_2.jpg)

**"making computers understand human emotions from text"** (paraphrase) and the summary:

![Paraphrase and the summary table](docs/images/06_3.jpg)

### Method comparison: three queries × three methods (top-3)

| Query | BM25 | Vector | Hybrid (RRF, k=60) | Best (my judgment) |
|-------|------|--------|--------------------|--------------------|
| **BERT fine-tuning** | 1. Domain Adversarial Fine-Tuning…<br>2. Interpretable Entity Representations…<br>3. Weight Spectra Induced… | 1. Bayesian Optimization in AlphaGo<br>2. Diminishing Stereotype Bias…<br>3. Variance Reduction Methods for Sublinear RL | 1. Domain Adversarial Fine-Tuning…<br>2. Bayesian Optimization in AlphaGo<br>3. Interpretable Entity Representations… | BM25 |
| **Yann LeCun convolutional networks** | 1. Predicting Alzheimer’s disease… 3D CNN<br>2. Extracting 3D Vascular Structures…<br>3. Generative Models for Stochastic Processes… | 1. Creation of a Deep Convolutional Auto-Encoder in Caffe<br>2. DenseNet Models for Tiny ImageNet<br>3. Steps Toward Deep Kernel Methods… | 1. Harmonic Networks…<br>2. Modelling response to trypophobia…<br>3. Extracting 3D Vascular Structures… | none |
| **making computers understand human emotions from text** | 1. Measuring Cultural Relativity of Emotional Valence…<br>2. Computer modeling of feelings and emotions…<br>3. VoiceMoji… | 1. Beyond Context to Cognitive Appraisal…<br>2. A Sentimental Education: Sentiment Analysis…<br>3. A Matter of Opinion: Sentiment Analysis… | 1. Beyond Context to Cognitive Appraisal…<br>2. Measuring Cultural Relativity…<br>3. Computer modeling of feelings and emotions… | hybrid |

### 1. Which method gave the better result and why?

**There is no universal winner; the result depends on the query.**

- **"BERT fine-tuning" — BM25 is best, but not perfect.** All 5 papers are about fine-tuning, but only
  one mentions BERT (the corpus has 33): BM25 weighs term frequency, so papers with many "fine-tuning"
  outrank the one with a single "BERT". Vector search found nothing relevant (AlphaGo, RL): for the model a
  short question with a rare abbreviation carries almost no meaning. The hybrid is worse than BM25 (2 of 5
  irrelevant): RRF gives both lists the same weight and does not know that one of them is noise.
- **"Yann LeCun…" — neither method coped.** LeCun does not appear in the titles and abstracts at all, and the
  only paper with him among its authors did not make it into the results: per the task, BM25 indexes only title and
  abstract. Both methods found papers about convolutional networks, i.e. the words
  "convolutional networks" matched, not the author. So we could not show BM25's advantage on names here.
- **Paraphrase — hybrid is best.** All 5 hybrid papers are about emotions. Vector search found
  papers closer in meaning (sentiment analysis), but also added random ones (video QA, "charisma"); BM25
  latched onto words (emoji, text input). RRF kept at the top the papers that rank well in both.

**Summary:** hybrid search protects against the error of one method when both are partly right, but
it does not help when one of the lists is noise.

### 2. Are there documents in the hybrid top-5 that are not in the top-5 of either method alone?

**Yes, in two queries out of three:** 3 of 5 in the author query, 2 of 5 in the emotions query, none in "BERT fine-tuning".

The reason: RRF sums the contributions of both lists, so a paper with moderate ranks in both beats a paper that is first in only one.

In "BERT fine-tuning" the lists share no papers even in the top-50, so the fusion simply alternates them and no new papers appear.

### 3. How does the RRF parameter `k` affect the results (k=60 vs k=1)?

The contribution of rank `r` is `1/(k + r)`; `k` sets how fast the value of lower ranks falls:

| | rank 1 | rank 2 | rank 10 | rank 50 | rank 1 vs 10 |
|---|--------|--------|---------|---------|--------------|
| k=1 | 0.5000 | 0.3333 | 0.0909 | 0.0196 | 5.5× larger |
| k=60 | 0.0164 | 0.0161 | 0.0143 | 0.0091 | 1.15× larger |

- **k=1:** the top positions dominate; the results look like an alternation of the tops of both methods.
- **k=60:** the curve is flat, and what matters most is how many lists contain the document — consensus.

The top-5 for `k=1` and `k=60` matched as follows: 
"BERT fine-tuning" — 5/5, same order;
"Yann LeCun…" — 2/5; 
"emotions" — 3/5.
So the smaller `k` is, the more trust is placed in the top positions of each method. 
The larger it is, the more agreement between methods is rewarded.
---

## Part 6. Analysis and conclusions

### 1. Semantic search vs keyword search

Semantic search compares **meaning**, not words, so it works well for descriptive queries where the
topic matters rather than a specific string: for the query "making computers understand human emotions from text" vector search
found papers about sentiment analysis that hardly contain any of the query words, while BM25 latched
onto word matches ("computers", "text") and raised papers about emoji and text input methods. 
Likewise, the query "teaching machines to recognize objects in pictures" found papers about
pattern recognition and ImageNet whose titles contain none of the query words. 
Keyword search (BM25) is stronger when an **exact token** matters: 
an abbreviation, the name of a method or library, an identifier, a rare term, a name. 
For "BERT fine-tuning" BM25 found 5 papers about fine-tuning, while vector search
returned noise (AlphaGo, reinforcement learning): for the model a short question with a rare
abbreviation carries almost no meaning. But BM25 is imperfect here too: only one of the five papers mentions BERT,
because BM25 also weighs the frequency of the word "fine-tuning".

**General rule:** if the user describes *what* they are looking for in their own words (synonyms, paraphrase,
an idea) — semantic search; if they know the *exact form* of what they are looking for (term, abbreviation, name,
code) — BM25; when the type of queries is not known in advance — hybrid search, which helps when both methods are
partly right (the emotions query) but does not guarantee success if one of the lists is noise.
The author query showed the limit of both: there is no `authors` field in the index, so nobody found the name.
Names need indexing of the authors field or a metadata filter, not a better metric.

### 2. Effect of chunk size

**A chunk that is too small (10–15 words).** The vector is built from a few words and has no context:
the subject, condition or clarification stay in neighboring chunks, so the chunk resembles many queries at once
or none. The results fill up with fragments that are hard to read on their own, and with several fragments
of the same paper. Cost is a bottleneck too: there are several times more chunks, hence more vectors,
embeddings and storage. Tiny fragments already occurred in our run: without overlap, Fixed-size left a 1-word "tail".

**A chunk that is too large (500+ words).** The vector averages many topics, so each of them is represented
more weakly, and the exact place of the answer in the text is lost: search returns a whole
page rather than a paragraph. A model has a maximum input length, so the excess is simply truncated and does not reach the
embedding. Larger chunks also increase the context that then has to be passed on, for example to an LLM.

**The optimal size depends on the task.** For finding a specific fact or quote, chunks of
a sentence or a paragraph (roughly 50–200 words) are better; for topics and summarization, larger ones;
the model and the type of text also matter. The value is usually tuned experimentally by comparing result
quality on real queries, and sentence-based chunking is combined with a small overlap.
Our abstracts are only 150–250 words, so chunking here is mostly illustrative; for full paper texts it is necessary.

### 3. An index with the euclidean metric and normalized vectors

If the index were created with `metric="euclidean"` while the model returned normalized vectors
(`‖a‖ = ‖b‖ = 1`), **the order of the results would not change**. Derivation:

```
‖a − b‖² = (a − b)·(a − b) = a·a − 2·a·b + b·b = ‖a‖² − 2·(a · b) + ‖b‖²
```

For unit vectors `‖a‖² = ‖b‖² = 1` and `a · b = cos(a, b)`, therefore:

```
‖a − b‖² = 2 − 2·cos(a, b)        ⇒        ‖a − b‖ = √(2 − 2·cos(a, b))
```

The right-hand side is a strictly decreasing function of `cos`: the higher the cosine similarity, the smaller the distance. 
Since the function is monotonic, the papers closest by L2 are exactly the most similar by cosine, in the same order, 
so the search returns the same documents.

Only the **scale and direction of the score** change: it is now a distance where lower = closer, 
rather than a similarity in the range [−1, 1]. So code that expects "higher = better", sorts in
descending order or has a cut-off threshold would work backwards or incorrectly, without any error. 
Cosine is recovered from the distance as `cos = 1 − d²/2`. If the vectors were not
normalized, the relationship would no longer hold and L2 would give a different ranking from cosine.

### 4. Pinecone Starter limits and a task with 10 million papers

**Free-tier limits**:

- 1 project per organization, up to 5 serverless indexes per project, and only the AWS region `us-east-1`. 
  In the project created 3 indexes, so it's not hit the limit.
- 2 GB of storage per organization. 
  10,000 vectors × 768 × 4 bytes are only ≈31 MB plus metadata, so the limit did not get in the way.
- 1M read units and 2M write units per month: repeated runs of the scripts and
  loading chunks consume them, and when they run out the API returns 429.
- Separately: the maximum upsert batch size (1,000 records and 2 MB) and rate limits on requests. 
- Besides quotas, the vector count in an index updates with a delay (eventual consistency), 
  so the scripts wait for the expected counter value.

**If the dataset had 10 million papers.** The vectors alone would take
10,000,000 × 768 × 4 bytes ≈ 30.7 GB, i.e. ≈15 times more than the Starter limit (not counting
metadata and overhead), and a paid plan or a self-managed cluster would be needed.
Several parts of the pipeline would also have to change:

- **Embeddings.** Project' 10,000 texts took ≈1.5 min on a single Mac (≈110 texts/s), so 10 million would take almost a day.
  A GPU or a cluster is needed, with batch processing with checkpoints and incremental loading.
- **Storage and cost.** Compress the vectors (float16, int8 quantization, dimensionality reduction), keep in
  metadata only what is needed for filters, and put the rest (full abstracts) in a separate database or object storage keyed by id.
- **Loading.** Parallel batches of up to 1,000 records with retries, or bulk import from files, instead of sequential upsert.
- **Hybrid search.** In-memory BM25 and the local metric comparison in numpy do not scale to
  this size: Elasticsearch/OpenSearch or sparse vectors in the vector database itself are needed, and the
  metric checks should be run on a sample.
