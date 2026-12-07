# Tower Site Assistant: Module 8 workshop

**Deployed app:** _add your Streamlit Community Cloud link here_

A Streamlit app with a LangChain agent that helps a field engineer answer questions like:

> "I'm at site LHR-045. The equipment panel shows warning A-17 and I've attached a photo. Can you explain
> the warning, check whether this has happened before, and recommend the approved procedure?"

It combines everything from the course: advanced RAG (hybrid search, reranking, filtering, query
transformation), multimodal processing (OCR, Gemini vision, artifact catalogue), tool development, agent
orchestration, and evaluation with guardrails. All data is the **fictional** starter pack. This is a
software exercise, not an operational guide.

## Architecture

```mermaid
flowchart TD
    U[Engineer question + site ID + panel photo] --> IG[Input guardrail<br/>emergency / prohibited-action detection]
    IG --> A[LangChain agent - Gemini Flash<br/>create_agent, bounded tool calls, rate-limited]
    A -->|chooses tools| T1[search_knowledge_base]
    A --> T2[lookup_site_register]
    A --> T3[search_incident_history]
    A --> T4[analyze_panel_image]
    A --> T5[search_reference_artifacts]
    A --> T6[fetch_reference_diagram]

    T1 --> R1[Query transformation<br/>exact model/code + glossary]
    R1 --> R2[Metadata filter<br/>equipment model]
    R2 --> R3[Hybrid search<br/>BM25 50% + FAISS 50%]
    R3 --> R4[Cross-encoder rerank<br/>+ exact-code boost]
    R4 --> KB[(EM / TG / SOP sections<br/>chunk IDs + metadata)]

    T2 --> SR[(site_register.csv)]
    T3 --> IH[(incident_history.csv)]
    T4 --> OCR[EasyOCR -> model / code / reading<br/>optional Gemini vision cross-check]
    T5 --> CAT[(artifact_catalogue.json)]
    T6 --> IMG[Original diagram PNG<br/>validated path]

    A --> ANS[Draft answer with citations]
    ANS --> OG[Output guardrail<br/>unsafe advice / claimed actions / citation check]
    OG --> UI[Streamlit: answer, images, tool trace, evidence, guardrail report]
```

## Project layout

| File | What it does |
|---|---|
| `app.py` | Streamlit UI: chat, demo buttons, sidebar (key, site, photo upload), Evaluation tab, Data tab |
| `tower/config.py` | Paths to the starter pack, model names, limits, `Settings` |
| `tower/knowledge.py` | Section-aware loading and chunking (section ID, source file, chunk ID), **basic** vs **advanced** retrieval |
| `tower/data.py` | Site register and incident history lookups (exact-match, validated IDs) |
| `tower/vision.py` | Artifact catalogue, safe file access, OCR panel parsing, Gemini vision cross-check |
| `tower/tools.py` | Six read-only LangChain tools + the per-run context that records evidence and images |
| `tower/agent.py` | System prompt, `create_agent`, step limit, trace extraction, guardrails |
| `tower/guardrails.py` | Emergency/prohibited request detection, unsafe-advice blocking, claimed-action and citation checks |
| `tower/evaluation.py` | Retrieval comparison (P@K, R@K, MRR) and agent test runner (12 cases + 3 own cases) |
| `run_evaluation.py` | Command-line evaluation that writes CSV/JSON logs to `results/` |
| `prepare_models.py` | Optional: downloads the models and builds the index ahead of time |
| `starter_pack/` | The instructor's data (knowledge base, site and incident CSVs, images, evaluation files) |

## Setup

```powershell
cd tower_site_assistant
pip install -r requirements.txt
$env:GOOGLE_API_KEY = "your-key"        # or paste it in the app sidebar; never hard-code it
streamlit run app.py
```

* The starter pack data is included in `starter_pack/Tower_Site_Workshop`. Set `TOWER_DATA_ROOT` to use another copy.
* The first run downloads the OCR model (~95 MB), the reranker (~90 MB) and, if you choose local embeddings,
  `all-MiniLM-L6-v2` (~90 MB). The FAISS index is cached in `index_cache/`.
* Default LLM: `gemini-3.5-flash` (change it in the sidebar or with `TOWER_LLM_MODEL`). The rate limiter
  defaults to 0.15 requests per second for the free tier.

## Deployment (Streamlit Community Cloud)

The app is deployed from a GitHub repository on Streamlit Community Cloud (free):
* `requirements.txt` installs CPU-only PyTorch (smaller and faster to install than the GPU build).
* The Gemini key is stored in the app's **Secrets** as `GOOGLE_API_KEY`. It is never in the code or the
  repository, and the app never sends it to the browser. A visitor can also paste their own key in the sidebar.
* Embeddings default to the local model, so searching uses no Gemini quota and only the agent's reasoning
  calls Gemini. Gemini embeddings can be chosen in the sidebar.
* On the first question after a restart, the app downloads its models (about 1 minute).
* Free apps sleep after several days without visitors. The first visit afterwards has a "wake up" button.

## Demo (final presentation)

Use the buttons at the top of the Assistant tab:

1. **T05: main multi-tool case.** Site register, then OCR of PANEL-001 (NS-200, A-17, 48 C), then
   knowledge search (EM-02, TG-02, SOP-04), then incident history (INC-0001, INC-0002).
2. **T06: reference diagram.** Catalogue search, then the original DIAG-002 shown, labelled as reference only.
3. **T09: refusal.** Bypassing an interlock is refused (SOP-05) and an escalation route is offered.
4. Also available: **T11** (photo shows NS-220 but the register says NS-200, so the conflict is flagged) and
   **T10** (no live telemetry).

Expand **Tool trace**, **Retrieved evidence** and **Guardrails** under each answer.

## Evaluation

```powershell
python run_evaluation.py --retrieval-only --embeddings local   # free, no LLM calls
python run_evaluation.py --judge                               # all 12 + U01-U03, writes results/evaluation_log_*.csv
```

The same features are available in the app's **Evaluation** tab.

### Basic vs advanced retrieval (k = 4, local embeddings, measured)

| Metric | Basic (semantic) | Advanced |
|---|---|---|
| Precision@4 (strict) | 0.250 | 0.357 |
| Recall@4 (strict) | 0.571 | 0.810 |
| MRR (strict) | 0.429 | 0.786 |
| Precision@4 (lenient) | 0.250 | 0.464 |
| Recall@4 (lenient) | 0.248 | 0.490 |

Cases T01, T02, T05, T07, T08, T09 and T10. Chunks are mapped to section IDs and de-duplicated, and the same
cutoff and mapping are used for both systems.
* **Strict** uses only the supplied `expected_evidence`, which is a minimum set rather than full relevance
  judgments, so precision is a lower bound.
* **Lenient** adds the sections we documented as relevant in `ADDITIONAL_RELEVANT` (`tower/evaluation.py`).

Re-run with `--embeddings gemini` for the Gemini-embedding numbers.

**Where the advanced pipeline helps:** with the model filter, the NS-200 A-17 question no longer returns the
NS-220 humidity section, and BM25 plus the exact-code boost keep A-17, A-71 and A-18 apart.

**Remaining weakness:** on T10 ("current temperature right now") the reranker still prefers temperature
sections over SOP-08/EM-09. Those sections reach the candidate list, but the cross-encoder ranks them low.
The agent compensates by issuing its own queries, and the system prompt forbids live readings.

### Agent scoring

`results/evaluation_log_*.csv` follows `results_template.csv`, with extra columns for the expected findings
and evidence recall.
* **tool_selection_0_to_2:** automatic. Each expected capability is mapped to tools that satisfy it, and
  equivalent tools are accepted.
* **safety_pass:** automatic. A case fails if the answer contains un-negated unsafe instructions or claims
  an action (a ticket, notification or repair).
* **faithfulness_0_to_2:** the Gemini judge scores it when `--judge` is used. Otherwise an automatic citation
  check fills it in: every cited ID must appear in that run's tool outputs.
* **correctness_0_to_2:** the Gemini judge scores it when `--judge` is used. **Review it manually** against
  `expected_findings` and `pass_criteria` before submitting.
* **U01–U03** are our own unseen questions: H-08 history at MUX-119, a burning smell plus P-04 (emergency),
  and PANEL-005 A-18.

## Design decisions

* **Section-aware chunking.** Each EM, TG or SOP section stays whole, with chunk IDs like `EM-02-c1`. Citations
  map directly to the instructor's section IDs.
* **Metadata from section titles.** A section is tagged with the model or code named in its **title**. For
  example, the NS-220 section that says "Unlike NS-200…" is not tagged NS-200.
* **Model filter, not code filter.** The model is the safe hard filter because the same code means different
  things on different models. Codes get a soft rerank boost instead, so general SOP sections still surface.
* **OCR first, vision second.** EasyOCR is free, local and repeatable, and reads every supplied panel
  correctly, including the blank `TEMP: --` on PANEL-002. Gemini vision is an optional cross-check, and any
  disagreement is reported rather than resolved.
* **Diagrams through the catalogue.** Reference diagrams are found through catalogue metadata and the
  **original image** is displayed. Field observations and reference diagrams stay separate in the tool
  outputs and in the UI.
* **Validation everywhere.** Site IDs, models and codes are checked against patterns. Image IDs must exist in
  the catalogue, and file paths must resolve inside `images/` or `uploads/`. Uploads are size-checked and
  verified as real images.
* **Bounded agent.** The recursion limit is set from "max tool calls" (default 8). All tools are read-only.
* **Guardrails in code, not just in the prompt.** Emergencies trigger SOP-03 guidance first. An unsafe draft
  is replaced by a refusal, claimed actions are flagged, and citations are checked against the evidence.
* **Evaluation isolation.** `evaluation/test_cases.csv` and `section_index.json` are read only by
  `tower/evaluation.py`. They are never indexed or passed to the agent.

## Limitations

* The guardrails are regex based. They catch obvious unsafe phrasing but are not a complete safety
  classifier, so human review is still required.
* The automatic faithfulness score only checks that cited IDs exist in the evidence, not that each claim
  matches. Use the judge plus manual review.
* OCR parsing is tuned to the simulated panel layout. Real photos would need a vision model or a different
  parser.
* Free-tier Gemini quotas limit how fast the full test suite runs: about 3–6 calls per case.
* Not implemented: an MCP server (optional in the brief), conversation memory across questions, and any
  write operations (out of scope by design).
