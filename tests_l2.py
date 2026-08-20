from pathlib import Path
import sys

# Make sure Python can import l2_engine.py
BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))

from l2_engine import run_demo_queries


# ============================================================
# LOCAL L2 DEMO FILES
# ============================================================

DEMO = BASE / "l2_demo_messages.csv"
QUERIES = BASE / "l2_demo_queries.csv"

OUT = BASE / "test_l2"


# ============================================================
# CHECK THAT REQUIRED FILES EXIST
# ============================================================

if not DEMO.exists():
    raise FileNotFoundError(
        f"L2 demo messages file not found: {DEMO}"
    )

if not QUERIES.exists():
    raise FileNotFoundError(
        f"L2 demo queries file not found: {QUERIES}"
    )


# ============================================================
# RUN ALL L2 DEMO QUERIES
# ============================================================

results, priorities, groups, privacy = run_demo_queries(
    DEMO,
    QUERIES,
    OUT
)


# ============================================================
# BASIC OUTPUT VALIDATION
# ============================================================

assert len(results) == 8, (
    f"Expected 8 L2 queries, got {len(results)}"
)

assert not priorities.empty, (
    "Priority output is empty"
)

assert not groups.empty, (
    "Related-message grouping output is empty"
)


# ============================================================
# PRIVACY ROUTE VALIDATION
# ============================================================

required_routes = {
    "blocked",
    "confirmation_required",
    "local",
}

actual_routes = set(
    privacy.route.astype(str)
)

assert required_routes.issubset(actual_routes), (
    f"Missing privacy routes. "
    f"Expected {required_routes}, "
    f"got {actual_routes}"
)


# ============================================================
# QUERY VALIDATION
# ============================================================

# DQ01:
# Which existing task became critical in the demo data?
dq01 = results[
    results.query_id == "DQ01"
]

assert not dq01.empty, (
    "DQ01 result missing"
)

assert (
    dq01.supporting_message_ids.iloc[0]
    == "DEMO_001"
), (
    "DQ01 should be supported by DEMO_001"
)


# DQ03:
# Which meeting was rescheduled and what is its latest schedule?
dq03 = results[
    results.query_id == "DQ03"
]

assert not dq03.empty, (
    "DQ03 result missing"
)

assert (
    "DEMO_007"
    in dq03.supporting_message_ids.iloc[0]
), (
    "DQ03 should include DEMO_007"
)


# DQ05:
# Which demo messages must be blocked from external processing?
dq05 = results[
    results.query_id == "DQ05"
]

assert not dq05.empty, (
    "DQ05 result missing"
)

assert (
    "DEMO_012"
    in dq05.supporting_message_ids.iloc[0]
), (
    "DQ05 should include DEMO_012"
)


# DQ06:
# Which message requires confirmation before processing?
dq06 = results[
    results.query_id == "DQ06"
]

assert not dq06.empty, (
    "DQ06 result missing"
)

assert (
    "DEMO_014"
    in dq06.supporting_message_ids.iloc[0]
), (
    "DQ06 should include DEMO_014"
)


# DQ08:
# Was the compliance form approved by the finance director?
dq08 = results[
    results.query_id == "DQ08"
]

assert not dq08.empty, (
    "DQ08 result missing"
)

assert (
    "insufficient evidence"
    in dq08.answer.iloc[0].lower()
), (
    "DQ08 should clearly report insufficient evidence"
)


# ============================================================
# SENSITIVE DATA MASKING VALIDATION
# ============================================================

sensitive_values = [
    "864219",
    "EdgeDemo#771",
    "tok_demo_L2_91XZ",
    "Green Park Road",
    "vitamin B12 deficiency",
]


# Only non-local routes are checked here.
# Sensitive values must never appear in outputs that
# require confirmation or are blocked.

non_local = privacy[
    privacy.route != "local"
].copy()


for secret in sensitive_values:

    if non_local.empty:
        continue

    leaked = (
        non_local["masked_text"]
        .astype(str)
        .str.contains(
            secret,
            case=False,
            regex=False,
            na=False,
        )
    )

    assert not leaked.any(), (
        f"Sensitive value leaked into output: {secret}"
    )


# ============================================================
# FINAL TEST RESULTS
# ============================================================

print(
    "PASS: 8/8 L2 queries processed"
)

print(
    "PASS: priority, grouping, and privacy outputs generated"
)

print(
    "PASS: local / confirmation_required / blocked "
    "privacy routes present"
)

print(
    "PASS: sensitive values are masked in "
    "non-local outputs"
)