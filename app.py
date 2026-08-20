import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import run as run_l1
from l2_engine import (
    run_l2,
    run_demo_queries,
    build_priority,
    build_groups,
    build_privacy,
    answer_query,
    mask_text,
)
from benchmark import run as run_benchmark


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="KaStack Message Intelligence L2",
    page_icon="🧠",
    layout="wide",
)


# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).parent
OUT = BASE / "outputs"


# ============================================================
# HEADER
# ============================================================

st.title("🧠 KaStack Message Intelligence — L2")

st.caption(
    "L1 extension: priority → related-message groups → "
    "privacy routing → semantic retrieval → evidence-based assistant"
)


# ============================================================
# SIDEBAR INPUTS
# ============================================================

with st.sidebar:

    st.header("L2 inputs")

    l2_upload = st.file_uploader(
        "Upload L2 messages CSV",
        type=["csv"],
        key="l2",
    )

    q_upload = st.file_uploader(
        "Upload L2 demo queries CSV",
        type=["csv"],
        key="queries",
    )

    l1_upload = st.file_uploader(
        "Optional: upload original L1 messages CSV "
        "for full chronological merge",
        type=["csv"],
        key="l1",
    )

    st.divider()

    st.info(
        "Public demo mode uses uploaded unseen L2 data. "
        "Supplied L1/L2 datasets are never bundled in "
        "the repository."
    )


# ============================================================
# REQUIRE L2 DATASET
# ============================================================

if l2_upload is None:

    st.info(
        "Upload the supplied L2 demo/development CSV "
        "to run the L2 extension."
    )

    st.stop()


# ============================================================
# READ L2 DATASET SAFELY
# ============================================================

try:

    l2_upload.seek(0)

    if l2_upload.size == 0:

        st.error(
            "The uploaded L2 messages file is empty. "
            "Please upload a valid CSV."
        )

        st.stop()

    l2 = pd.read_csv(l2_upload)

except pd.errors.EmptyDataError:

    st.error(
        "The uploaded L2 messages CSV contains no readable data."
    )

    st.stop()

except Exception as exc:

    st.error(
        f"Unable to read the L2 messages CSV: {exc}"
    )

    st.stop()


# ============================================================
# VALIDATE L2 COLUMNS
# ============================================================

required = {
    "message_id",
    "timestamp",
    "sender",
    "message",
}

missing = required - set(l2.columns)

if missing:

    st.error(
        f"Missing required columns: {sorted(missing)}"
    )

    st.stop()


# ============================================================
# CHRONOLOGICAL ORDER
# ============================================================

l2["timestamp"] = pd.to_datetime(
    l2["timestamp"],
    errors="coerce",
)

l2 = (
    l2
    .sort_values(
        "timestamp",
        kind="stable",
    )
    .reset_index(drop=True)
)


# ============================================================
# OPTIONAL L1 MERGE
# ============================================================

if l1_upload is not None:

    try:

        l1_upload.seek(0)

        if l1_upload.size == 0:

            st.warning(
                "The L1 upload is empty. "
                "Continuing with L2 messages only."
            )

            l1 = None

        else:

            l1 = pd.read_csv(l1_upload)

    except pd.errors.EmptyDataError:

        st.warning(
            "The L1 upload contains no readable data. "
            "Continuing with L2 messages only."
        )

        l1 = None

    except Exception as exc:

        st.warning(
            f"Unable to read the L1 file: {exc}. "
            "Continuing with L2 messages only."
        )

        l1 = None

    if l1 is not None:

        if "timestamp" not in l1.columns:

            st.warning(
                "L1 dataset has no timestamp column. "
                "Continuing with L2 messages only."
            )

            merged = l2.copy()

        else:

            l1["timestamp"] = pd.to_datetime(
                l1["timestamp"],
                errors="coerce",
            )

            merged = pd.concat(
                [l1, l2],
                ignore_index=True,
            )

            merged = (
                merged
                .sort_values(
                    "timestamp",
                    kind="stable",
                )
                .reset_index(drop=True)
            )

    else:

        merged = l2.copy()

else:

    merged = l2.copy()


# ============================================================
# L2 PROCESSING
# ============================================================

priority = build_priority(merged)

groups, _ = build_groups(merged)

privacy = build_privacy(merged)


# ============================================================
# TEMPORARY OUTPUT DIRECTORY
# ============================================================

run_dir = Path(
    tempfile.mkdtemp(
        prefix="kastack_l2_"
    )
)


priority.to_csv(
    run_dir / "priority_results.csv",
    index=False,
)

groups.to_csv(
    run_dir / "related_groups.csv",
    index=False,
)

privacy.to_csv(
    run_dir / "privacy_routing.csv",
    index=False,
)


# ============================================================
# LOAD L1 REFERENCE OUTPUTS
# ============================================================

l1_class = None
l1_tasks = None
l1_sensitive = None

try:

    l1_class = pd.read_csv(
        OUT / "classification_results.csv"
    )

    l1_tasks = pd.read_csv(
        OUT / "tasks_events.csv"
    )

    l1_sensitive = pd.read_csv(
        OUT / "sensitive_results.csv"
    )

except Exception:

    pass


# ============================================================
# KPI ROW
# ============================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "L2 messages loaded",
    len(l2),
)

c2.metric(
    "Actionable items",
    len(priority),
)

c3.metric(
    "Related groups",
    len(groups),
)

sensitive_count = 0

if not privacy.empty and "sensitivity_type" in privacy.columns:

    sensitive_count = int(
        privacy["sensitivity_type"]
        .notna()
        .sum()
    )

c4.metric(
    "Sensitive / privacy routes",
    sensitive_count,
)


st.divider()


# ============================================================
# TABS
# ============================================================

tabs = st.tabs(
    [
        "📌 Priority",
        "🔗 Related Groups",
        "🔐 Privacy Routing",
        "🔎 Semantic Assistant",
        "📏 Benchmark",
        "🧪 Mandatory Demo",
        "ℹ️ L1 → L2",
    ]
)


# ============================================================
# TAB 1 — PRIORITY
# ============================================================

with tabs[0]:

    st.subheader(
        "Priority & Action Engine"
    )

    if priority.empty:

        st.info(
            "No actionable messages detected."
        )

    else:

        st.dataframe(
            priority,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Priority combines deadline proximity, urgency, "
            "action requirement, sensitivity, and latest status. "
            "Later messages can update effective priority/status."
        )


# ============================================================
# TAB 2 — RELATED GROUPS
# ============================================================

with tabs[1]:

    st.subheader(
        "Related-message groups"
    )

    if groups.empty:

        st.info(
            "No related-message groups detected."
        )

    else:

        st.dataframe(
            groups,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Grouping uses chronology plus shared subject "
            "anchors and token similarity. It does not group "
            "messages solely because of one common word."
        )


# ============================================================
# TAB 3 — PRIVACY ROUTING
# ============================================================

with tabs[2]:

    st.subheader(
        "Privacy-aware routing"
    )

    st.warning(
        "🔒 Sensitive values are masked before display. "
        "Raw secrets should never be shown in the public demo."
    )

    if privacy.empty:

        st.info(
            "No privacy-routing records."
        )

    else:

        if "route" in privacy.columns:

            route_counts = (
                privacy["route"]
                .value_counts()
                .rename_axis("route")
                .reset_index(name="messages")
            )

            st.dataframe(
                route_counts,
                use_container_width=True,
                hide_index=True,
            )

        display_privacy = privacy.copy()

        # Defensive masking before display.
        if "masked_text" in display_privacy.columns:

            display_privacy["masked_text"] = (
                display_privacy["masked_text"]
                .astype(str)
                .map(mask_text)
            )

        st.dataframe(
            display_privacy,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# TAB 4 — SEMANTIC ASSISTANT
# ============================================================

with tabs[3]:

    st.subheader(
        "Evidence-based semantic assistant"
    )

    query = st.text_input(
        "Ask a question about the loaded messages"
    )

    if query.strip():

        result = answer_query(
            query,
            merged,
            groups,
            priority,
        )

        st.markdown("### Answer")

        st.write(
            result.get(
                "answer",
                "Insufficient evidence.",
            )
        )

        st.markdown(
            "### Supporting message IDs"
        )

        supporting_ids = result.get(
            "supporting_message_ids",
            [],
        )

        if supporting_ids:

            st.write(
                ", ".join(supporting_ids)
            )

        else:

            st.write("None")

        st.markdown(
            "### Related group"
        )

        st.write(
            result.get(
                "group_id"
            )
            or "None"
        )

        st.markdown(
            "### Why this evidence was selected"
        )

        st.write(
            result.get(
                "reason",
                "No sufficient evidence.",
            )
        )

        evidence = result.get(
            "evidence"
        )

        if evidence:

            ev = pd.DataFrame(
                evidence
            )

            if "message" in ev.columns:

                ev["message"] = (
                    ev["message"]
                    .astype(str)
                    .map(mask_text)
                )

            st.markdown(
                "### Retrieved evidence"
            )

            st.dataframe(
                ev,
                use_container_width=True,
                hide_index=True,
            )

        if not supporting_ids:

            st.warning(
                "Insufficient evidence. "
                "The assistant did not invent an answer."
            )


# ============================================================
# TAB 5 — BENCHMARK
# ============================================================

with tabs[4]:

    st.subheader(
        "Benchmark: baseline vs optimized retrieval"
    )

    # --------------------------------------------------------
    # Safely read uploaded query file
    # --------------------------------------------------------

    queries = None

    if q_upload is not None:

        try:

            q_upload.seek(0)

            if q_upload.size == 0:

                st.warning(
                    "The uploaded query file is empty. "
                    "Please upload l2_demo_queries.csv."
                )

            else:

                queries = pd.read_csv(
                    q_upload
                )

        except pd.errors.EmptyDataError:

            st.warning(
                "The uploaded query file contains no readable CSV data."
            )

        except Exception as exc:

            st.error(
                f"Unable to read the query CSV: {exc}"
            )

    if queries is None or queries.empty:

        st.info(
            "Upload a valid l2_demo_queries.csv "
            "to run the supplied benchmark."
        )

    elif not {
        "query_id",
        "query",
    }.issubset(queries.columns):

        st.warning(
            "Queries file must contain "
            "query_id and query columns."
        )

    else:

        st.success(
            f"Loaded {len(queries)} supplied queries."
        )

        if st.button(
            "Run benchmark",
            key="benchmark_button",
        ):

            bench_dir = Path(
                tempfile.mkdtemp(
                    prefix="kastack_bench_"
                )
            )

            tmp_messages = (
                bench_dir / "messages.csv"
            )

            tmp_queries = (
                bench_dir / "queries.csv"
            )

            l2.to_csv(
                tmp_messages,
                index=False,
            )

            queries.to_csv(
                tmp_queries,
                index=False,
            )

            report = run_benchmark(
                tmp_messages,
                tmp_queries,
                bench_dir,
            )

            st.dataframe(
                report,
                use_container_width=True,
                hide_index=True,
            )

            st.info(
                "Quality is reported as retrieval-evidence "
                "proxies, not as a fabricated accuracy score."
            )


# ============================================================
# TAB 6 — MANDATORY DEMO
# ============================================================

with tabs[5]:

    st.subheader(
        "Supplied L2 demo queries"
    )

    # Safely load queries again for this tab.
    demo_queries = None

    if q_upload is None:

        st.info(
            "Upload l2_demo_queries.csv, then run "
            "all supplied queries here."
        )

    else:

        try:

            q_upload.seek(0)

            if q_upload.size == 0:

                st.warning(
                    "The uploaded query file is empty."
                )

            else:

                demo_queries = pd.read_csv(
                    q_upload
                )

        except pd.errors.EmptyDataError:

            st.warning(
                "The uploaded query file contains no readable CSV data."
            )

        except Exception as exc:

            st.error(
                f"Unable to read the query CSV: {exc}"
            )

    if (
        demo_queries is not None
        and not demo_queries.empty
    ):

        if not {
            "query_id",
            "query",
        }.issubset(demo_queries.columns):

            st.error(
                "Expected query_id and query columns."
            )

        else:

            st.dataframe(
                demo_queries,
                use_container_width=True,
                hide_index=True,
            )

            if st.button(
                "Run all supplied L2 queries",
                key="mandatory_queries_button",
            ):

                results = []

                for row in demo_queries.itertuples(
                    index=False
                ):

                    ans = answer_query(
                        row.query,
                        merged,
                        groups,
                        priority,
                    )

                    results.append(
                        {
                            "query_id": row.query_id,
                            "query": row.query,
                            "answer": ans.get(
                                "answer",
                                "",
                            ),
                            "supporting_message_ids": (
                                ", ".join(
                                    ans.get(
                                        "supporting_message_ids",
                                        [],
                                    )
                                )
                            ),
                            "group_id": ans.get(
                                "group_id"
                            ),
                            "reason": ans.get(
                                "reason",
                                "",
                            ),
                        }
                    )

                result_df = pd.DataFrame(
                    results
                )

                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.success(
                    f"Processed "
                    f"{len(results)}/"
                    f"{len(demo_queries)} "
                    "supplied queries."
                )


# ============================================================
# TAB 7 — L1 → L2
# ============================================================

with tabs[6]:

    st.subheader(
        "How L2 extends L1"
    )

    if l1_class is not None:

        a, b, c = st.columns(3)

        a.metric(
            "L1 classifications",
            len(l1_class),
        )

        b.metric(
            "L1 tasks/events",
            len(l1_tasks)
            if l1_tasks is not None
            else 0,
        )

        c.metric(
            "L1 sensitive results",
            len(l1_sensitive)
            if l1_sensitive is not None
            else 0,
        )

    else:

        st.info(
            "L1 structured outputs are not available "
            "in this deployment directory."
        )

    st.markdown(
        """
**L1:** classification, task/event extraction,
sensitive-data masking.

**L2:** chronological extension, priority updates,
related-message grouping, privacy routing, semantic
retrieval, evidence-backed question answering,
and benchmarking.

The assistant refuses unsupported questions
instead of inventing facts.
"""
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Privacy rule: do not publish supplied L1/L2 datasets. "
    "This application masks sensitive-looking values "
    "before rendering results."
)