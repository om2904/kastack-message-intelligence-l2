# KaStack Message Intelligence — L2
(https://kastack-message-intelligence-l2-ffzk74yiwmvhn8pjqegzwm.streamlit.app/)

An explainable local NLP system that extends the L1 message-intelligence pipeline with:

- Priority and action scoring
- Related-message grouping
- Privacy-aware routing
- TF-IDF semantic retrieval
- Evidence-based question answering
- Retrieval benchmarking
- Sensitive-data masking

## L1 → L2 Architecture

```text
L1 Messages
    |
    v
Classification
    |
    v
Task / Event Extraction
    |
    v
Sensitive Information Detection
    |
    v
Chronological L2 Extension
    |
    +--> Priority Engine
    |
    +--> Related Message Groups
    |
    +--> Privacy Routing
    |
    +--> TF-IDF Retrieval
    |
    +--> Evidence-Based Assistant
    |
    +--> Benchmarking
