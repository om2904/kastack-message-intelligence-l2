# KaStack Message Intelligence — L2

An explainable extension of the L1 message-intelligence application. L2 keeps the L1 classification/task/event/privacy foundation and adds priority updates, related-message grouping, privacy-aware routing, semantic retrieval, evidence-based question answering, and benchmarking.

## L1 → L2 architecture

```text
L1 messages + L1 structured outputs
              +
         L2 messages
              ↓
   chronological processing
              ↓
  ┌───────────┼────────────┐
  ↓           ↓            ↓
Priority   Related       Privacy
Engine     Groups        Router
  └───────────┼────────────┘
              ↓
       Semantic Retrieval
              ↓
     Evidence-based Assistant
              ↓
   Answer + message IDs + group IDs + relevance
```

## L2 components

### 1. Priority and Action Engine

`l2_engine.py` calculates priority from multiple signals rather than a single keyword:

- deadline proximity
- urgent language
- action requirement
- deadline signals
- sensitivity
- latest status

The output includes message ID, task/event ID, priority, reason, signals, confidence, status, and deadline. When messages are related, later chronological evidence is used to compute effective current status/priority.

### 2. Related-message grouping

Messages are grouped using chronology plus subject anchors and token similarity. Exact shared subject anchors receive stronger weight than generic word overlap. Current status is derived from the latest chronological message so an old cancellation/completion does not automatically override a later update.

Outputs include:

- group ID
- title
- related message IDs
- related task/event IDs
- summary
- current status
- latest deadline/time
- confidence

### 3. Semantic retrieval and assistant

The assistant uses a local TF-IDF index with unigram/bigram features and cosine similarity. It retrieves evidence first, then applies deterministic status/privacy reasoning. Every response displays supporting message IDs, related group ID when available, and a short evidence-selection reason.

If explicit evidence is unavailable, the assistant says that evidence is insufficient rather than inventing an answer.

### 4. Privacy-aware routing

Routing is intentionally local and explainable:

- `local` — no sensitive external-processing risk detected
- `confirmation_required` — sensitive personal information requires confirmation before external processing
- `blocked` — authentication secrets such as OTPs, passwords, and tokens must not be sent externally

Sensitive values are masked before display.

### 5. Benchmarking

`benchmark.py` compares a simple token-overlap baseline with TF-IDF bigram retrieval. It records:

- baseline query time
- optimized query time
- index-build time
- queries with non-zero evidence
- mean top-1 TF-IDF relevance
- number of indexed messages
- number of benchmark queries

These are performance/retrieval proxies, not fabricated accuracy measurements. Result quality should be manually reviewed against the supplied demo queries.

## Running locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

For the full L2 development run, keep the supplied L1 and L2 datasets outside GitHub and use the application upload controls.

## L2 demo

The supplied `l2_demo_messages.csv` and `l2_demo_queries.csv` are intentionally **not included** in this repository. Upload them to the running application during the demonstration.

Run the eight supplied queries through the UI; do not hardcode query-ID answers.

## Generated outputs

The application generates:

- `priority_results.csv`
- `related_groups.csv`
- `privacy_routing.csv`
- `demo_query_results.csv`
- `benchmark_report.csv`

Sensitive-looking values must remain masked in all generated outputs.

## Testing

The local L2 test suite validates the supplied demo behavior:

```bash
python tests_l2.py
```

It checks that all eight queries run, all three privacy route types are present, required relationships are found, unsupported approval is not asserted as fact, and sensitive values are not present in masked outputs.

## Cloud demo

The public Streamlit application does not bundle the supplied L1/L2 datasets. During the demonstration, upload the unseen L2 demo batch and query file through the interface.

## AI-tool usage declaration

AI development tools were used during development for code scaffolding, debugging, explanation, and review. The final implementation was tested and understood by the candidate. No external AI API is used by the application to process the supplied raw messages. Retrieval and routing run locally using Python/open-source libraries and deterministic rules.

## Assumptions and limitations

- TF-IDF is lexical/semantic-lightweight retrieval, not a generative LLM.
- Related-message grouping can be less reliable when messages use completely different terminology without a shared subject anchor.
- Priority confidence is a rule-derived confidence signal, not a statistically calibrated probability.
- Benchmark quality is intentionally presented as a proxy because the supplied dataset does not provide gold labels.
- Ambiguous updates are preserved as `Unclear` rather than guessed.
