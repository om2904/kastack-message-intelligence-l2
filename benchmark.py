import time
from pathlib import Path
import sys
import pickle

import pandas as pd

from l2_engine import build_search_index, retrieve


def baseline_retrieve(query, messages, top_k=6):
    """
    Simple lexical baseline retrieval.
    """

    q = set(
        str(query)
        .lower()
        .split()
    )

    scored = []

    for _, row in messages.iterrows():

        words = set(
            str(row.message)
            .lower()
            .split()
        )

        scored.append(
            (
                len(q & words),
                row.message_id,
            )
        )

    scored.sort(
        reverse=True
    )

    return scored[:top_k]


def estimate_index_size_bytes(index):
    """
    Estimate the serialized size of the actual TF-IDF
    retrieval index used by l2_engine.py.

    The index is a dictionary containing:
      - vectorizer
      - sparse TF-IDF matrix
      - messages dataframe

    We serialize the complete index with pickle and measure
    the resulting byte size.

    This is an index-size measurement, NOT the complete
    application size.
    """

    try:

        serialized = pickle.dumps(
            index,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

        return len(serialized)

    except Exception:

        return 0


def run(messages_path, queries_path, out_dir):

    out_dir = Path(out_dir)

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LOAD DATA
    # ========================================================

    messages = pd.read_csv(
        messages_path
    )

    queries = pd.read_csv(
        queries_path
    )

    messages["timestamp"] = pd.to_datetime(
        messages["timestamp"],
        errors="coerce",
    )

    # ========================================================
    # BASELINE
    # ========================================================

    baseline_times = []

    baseline_nonzero = 0

    for query in queries["query"]:

        start = time.perf_counter()

        rows = baseline_retrieve(
            query,
            messages,
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        baseline_times.append(
            elapsed
        )

        if (
            rows
            and rows[0][0] > 0
        ):

            baseline_nonzero += 1

    # ========================================================
    # BUILD TF-IDF INDEX
    # ========================================================

    start = time.perf_counter()

    index = build_search_index(
        messages
    )

    index_build_time = (
        time.perf_counter()
        - start
    )

    # ========================================================
    # MEASURE ACTUAL INDEX SIZE
    # ========================================================

    index_size_bytes = (
        estimate_index_size_bytes(
            index
        )
    )

    index_size_kb = (
        index_size_bytes / 1024
    )

    # ========================================================
    # TF-IDF RETRIEVAL
    # ========================================================

    optimized_times = []

    optimized_nonzero = 0

    top_scores = []

    for query in queries["query"]:

        start = time.perf_counter()

        rows = retrieve(
            query,
            index,
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        optimized_times.append(
            elapsed
        )

        if (
            not rows.empty
            and float(
                rows.iloc[0].relevance_score
            ) > 0
        ):

            optimized_nonzero += 1

        if not rows.empty:

            top_scores.append(
                float(
                    rows.iloc[0]
                    .relevance_score
                )
            )

    # ========================================================
    # CALCULATE METRICS
    # ========================================================

    baseline_query_time = (
        sum(baseline_times)
        / len(baseline_times)
        * 1000
        if baseline_times
        else 0
    )

    tfidf_query_time = (
        sum(optimized_times)
        / len(optimized_times)
        * 1000
        if optimized_times
        else 0
    )

    mean_top1_relevance = (
        sum(top_scores)
        / len(top_scores)
        if top_scores
        else 0
    )

    # ========================================================
    # REPORT
    # ========================================================

    report = pd.DataFrame(
        [
            {
                "metric":
                    "baseline_query_time_ms",
                "value":
                    round(
                        baseline_query_time,
                        3,
                    ),
            },

            {
                "metric":
                    "tfidf_query_time_ms",
                "value":
                    round(
                        tfidf_query_time,
                        3,
                    ),
            },

            {
                "metric":
                    "index_build_time_ms",
                "value":
                    round(
                        index_build_time * 1000,
                        3,
                    ),
            },

            {
                "metric":
                    "tfidf_index_size_bytes",
                "value":
                    index_size_bytes,
            },

            {
                "metric":
                    "tfidf_index_size_kb",
                "value":
                    round(
                        index_size_kb,
                        3,
                    ),
            },

            {
                "metric":
                    "baseline_queries_with_evidence",
                "value":
                    baseline_nonzero,
            },

            {
                "metric":
                    "tfidf_queries_with_evidence",
                "value":
                    optimized_nonzero,
            },

            {
                "metric":
                    "tfidf_mean_top1_relevance",
                "value":
                    round(
                        mean_top1_relevance,
                        4,
                    ),
            },

            {
                "metric":
                    "messages_indexed",
                "value":
                    len(messages),
            },

            {
                "metric":
                    "queries_benchmarked",
                "value":
                    len(queries),
            },
        ]
    )

    # ========================================================
    # SAVE
    # ========================================================

    report.to_csv(
        out_dir / "benchmark_report.csv",
        index=False,
    )

    return report