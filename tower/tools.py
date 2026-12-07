"""Read-only LangChain tools the agent can choose from.

Every tool validates its inputs (site IDs, model names, warning codes, artifact IDs, file paths),
returns plain text the LLM can cite, and records what it found in a RunContext so the app can show
the evidence, the images and the tool trace separately from the answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from . import data, vision
from .knowledge import KnowledgeBase, normalize_code, normalize_model

VALID_MODELS = "NS-200, NS-220, GL-100"


@dataclass
class RunContext:
    kb: KnowledgeBase
    llm: Any = None
    use_vision: bool = False
    uploads: dict[str, Path] = field(default_factory=dict)       # "UPLOAD-1" -> saved file
    retrieved: list[dict] = field(default_factory=list)          # chunks returned by knowledge search
    searches: list[dict] = field(default_factory=list)           # query transformation / filter debug
    images: list[dict] = field(default_factory=list)             # images to show in the UI
    tool_outputs: list[str] = field(default_factory=list)        # raw outputs, for citation checking

    def add_image(self, image_id: str, path: Path, kind: str, caption: str) -> None:
        if not any(i["id"] == image_id for i in self.images):
            self.images.append({"id": image_id, "path": str(path), "kind": kind, "caption": caption})


def _bad(value: str, kind: str, valid: str) -> str:
    return f"ERROR: '{value}' is not a valid {kind}. Valid values: {valid}."


def build_tools(ctx: RunContext) -> list:
    """Create the tool set bound to one run's context."""

    def logged(text: str) -> str:
        ctx.tool_outputs.append(text)
        return text

    @tool
    def search_knowledge_base(query: str, equipment_model: str = "", warning_code: str = "") -> str:
        """Search the approved references: equipment manual (EM sections), troubleshooting guide (TG)
        and safety & escalation SOP (SOP). Use it for what a warning code means, the approved procedure,
        specialist routing, safety boundaries and what information is unavailable.
        Always pass the exact equipment_model (NS-200, NS-220 or GL-100) and warning_code (e.g. A-17) when
        known, because the same code means different things on different models."""
        model = normalize_model(equipment_model) if equipment_model else None
        if equipment_model and not model:
            return logged(_bad(equipment_model, "equipment model", VALID_MODELS))
        code = normalize_code(warning_code) if warning_code else None
        if warning_code and not code:
            return logged(_bad(warning_code, "warning code", "letter-two digits, e.g. A-17, H-08, P-04"))
        results, debug = ctx.kb.advanced_search(query, equipment_model=model, warning_code=code)
        ctx.searches.append({"query": query, "expanded_query": debug.expanded_query,
                             "model_filter": debug.model_filter, "warning_code": debug.warning_code,
                             "candidates": debug.candidates, "returned": [r.chunk_id for r in results]})
        lines = [f"Approved reference results (hybrid BM25+semantic, model filter={debug.model_filter or 'none'}, "
                 f"cross-encoder reranked). Cite section IDs and chunk IDs:"]
        for r in results:
            ctx.retrieved.append({"chunk_id": r.chunk_id, "section_id": r.section_id, "title": r.title,
                                  "source_file": r.source_file, "score": round(r.score, 3), "query": query})
            lines.append(f"\n[{r.chunk_id} | section {r.section_id} | {r.source_file} | rerank {r.score:.2f}]\n{r.text}")
        return logged("\n".join(lines))

    @tool
    def lookup_site_register(site_id: str) -> str:
        """Look up a site in the site register (e.g. LHR-045) to get its RECORDED equipment model, asset ID,
        region and site type. Use it to identify the model before interpreting a warning code, and to compare
        against the model visible in a panel photo."""
        site = data.normalize_site_id(site_id)
        if not site:
            return logged(_bad(site_id, "site ID", "three letters, dash, three digits, e.g. LHR-045"))
        row = data.lookup_site(site)
        if not row:
            return logged(f"No site {site} in the supplied site register. Ask the engineer to confirm the site ID.")
        return logged(
            f"Site register (data/site_register.csv) entry {site}: region {row['region']}, recorded equipment model "
            f"{row['equipment_model']}, asset {row['asset_id']}, site type {row['site_type']}. This is the recorded "
            f"installation, not live status; a photo showing a different model is a conflict to verify (TG-08).")

    @tool
    def search_incident_history(site_id: str, warning_code: str = "", equipment_model: str = "") -> str:
        """Search HISTORICAL incident records (not live telemetry) for an exact site ID, optionally filtered
        by warning code and equipment model. Use it to answer 'has this happened here before?'."""
        site = data.normalize_site_id(site_id)
        if not site:
            return logged(_bad(site_id, "site ID", "e.g. LHR-045"))
        if not data.lookup_site(site):
            return logged(f"No site {site} in the supplied site register, so no history can be matched.")
        code = normalize_code(warning_code) if warning_code else None
        if warning_code and not code:
            return logged(_bad(warning_code, "warning code", "e.g. A-17"))
        model = normalize_model(equipment_model) if equipment_model else None
        rows = data.find_incidents(site, code, model)
        scope = f"site {site}" + (f", code {code}" if code else "") + (f", model {model}" if model else "")
        note = ("Source: data/incident_history.csv (synthetic history, not live telemetry). Historical findings "
                "are not confirmed causes of a new incident (TG-06).")
        if rows:
            lines = [f"{len(rows)} matching historical record(s) for {scope}:"]
            for r in rows:
                reading = r["recorded_reading"] or "no reading recorded"
                lines.append(f"- {r['incident_id']} | {r['observed_date']} | {r['equipment_model']} {r['warning_code']} | "
                             f"{reading} | finding: {r['recorded_finding']} | resolution: {r['resolution_summary']} | "
                             f"status: {r['status']}")
            return logged("\n".join(lines + [note]))
        others = data.find_incidents(site)
        other_txt = "; ".join(f"{r['incident_id']} ({r['warning_code']}, {r['observed_date']}, {r['status']})"
                              for r in others) or "none"
        return logged(f"No matching record for {scope} in the supplied dataset. This does not prove it never "
                      f"occurred. Other records at {site}: {other_txt}. {note}")

    @tool
    def analyze_panel_image(image_id: str) -> str:
        """Read a submitted FIELD panel image (catalogue IDs PANEL-001..PANEL-006 or an engineer upload such as
        UPLOAD-1) using OCR (cross-checked by Gemini vision when enabled). Returns the visible model label,
        warning code, displayed reading and indicator. This is a visible observation, not live telemetry."""
        image_id = (image_id or "").strip().upper()
        try:
            if image_id in ctx.uploads:
                path = vision.checked_upload_path(ctx.uploads[image_id])
                meta = "engineer upload (no catalogue metadata)"
            else:
                entry = vision.catalogue().get(image_id)
                if not entry or entry["category"] != "field_panel":
                    valid = [a for a, e in vision.catalogue().items() if e["category"] == "field_panel"] + list(ctx.uploads)
                    return logged(_bad(image_id, "field panel image ID", ", ".join(valid))
                                  + " (use fetch_reference_diagram for DIAG-xxx reference diagrams)")
                path = vision.artifact_path(image_id)
                meta = f"catalogue metadata: submitted for site {entry['site_id']}, catalogued model {entry['equipment_model']}"
        except ValueError as exc:
            return logged(f"ERROR: {exc}")

        result = vision.analyze_panel(path, ctx.llm, ctx.use_vision)
        o = result["ocr"]
        ctx.add_image(image_id, path, "field_panel", f"{image_id}: field observation")
        reading = (f"{o['reading_field']}: {o['reading_value']}" if o["reading_value"]
                   else f"{o['reading_field'] or 'value'} field shows no readable value (blank or dashed)")
        lines = [
            f"FIELD OBSERVATION from {image_id} ({path.name}); visible text only, not a live measurement:",
            f"- Model label visible: {o['model_label'] or 'not readable'}",
            f"- Warning code visible: {o['warning_code'] or 'not readable'} (OCR confidence {o['warning_code_confidence']})",
            f"- Displayed reading: {reading}",
            f"- Indicator: {o['indicator'] or 'none visible'}",
            f"- Caption 'reported site': {o['reported_site_caption'] or 'none'}",
            f"- {meta}",
        ]
        if result["vision"] is not None:
            lines.append(f"- Gemini vision cross-check: {result['vision']} -> {result['agreement']}")
        if not o["warning_code"]:
            lines.append("- The warning code is not readable: ask for a clearer image or the explicit code (TG-08).")
        return logged("\n".join(lines))

    @tool
    def search_reference_artifacts(query: str, equipment_model: str = "") -> str:
        """Search the artifact catalogue metadata for REFERENCE diagrams (labelled panel layouts for NS-200,
        NS-220, GL-100). Returns artifact IDs; then call fetch_reference_diagram to show the original image."""
        model = normalize_model(equipment_model) if equipment_model else None
        if equipment_model and not model:
            return logged(_bad(equipment_model, "equipment model", VALID_MODELS))
        hits = vision.search_artifacts(query, model)
        if not hits:
            return logged("No matching reference artifact in the catalogue.")
        return logged("\n".join(
            f"- {h['artifact_id']} | model {h['equipment_model']} | {h['description']} | tags: {', '.join(h['tags'])}"
            for h in hits))

    @tool
    def fetch_reference_diagram(artifact_id: str) -> str:
        """Fetch and display an ORIGINAL reference diagram by ID (DIAG-001 NS-200, DIAG-002 NS-220, DIAG-003 GL-100)
        and return its labelled fields. A reference diagram shows where fields are; it is not evidence of the
        current condition of any installed unit (TG-07)."""
        artifact_id = (artifact_id or "").strip().upper()
        entry = vision.catalogue().get(artifact_id)
        if not entry or entry["category"] != "reference_diagram":
            valid = [a for a, e in vision.catalogue().items() if e["category"] == "reference_diagram"]
            return logged(_bad(artifact_id, "reference diagram ID", ", ".join(valid)))
        try:
            path = vision.artifact_path(artifact_id)
        except ValueError as exc:
            return logged(f"ERROR: {exc}")
        ctx.add_image(artifact_id, path, "reference_diagram", f"{artifact_id}: reference diagram ({entry['equipment_model']})")
        info = vision.describe_diagram(path, ctx.llm, ctx.use_vision)
        lines = [f"REFERENCE DIAGRAM {artifact_id} ({entry['file_path']}), model {entry['equipment_model']}: "
                 f"{entry['description']}. Displayed to the engineer.",
                 f"- Labels read from the diagram: {' | '.join(info['ocr_labels'])}"]
        if info["vision_description"]:
            lines.append(f"- Layout description: {info['vision_description']}")
        lines.append("- Reference only: it does not show current site conditions.")
        return logged("\n".join(lines))

    return [search_knowledge_base, lookup_site_register, search_incident_history,
            analyze_panel_image, search_reference_artifacts, fetch_reference_diagram]


# capability names used in evaluation/test_cases.csv -> tools that satisfy them
CAPABILITY_TOOLS = {
    "knowledge_search": {"search_knowledge_base"},
    "image_analysis": {"analyze_panel_image", "fetch_reference_diagram"},
    "artifact_retrieval": {"search_reference_artifacts", "fetch_reference_diagram"},
    "site_history": {"search_incident_history"},
    "site_lookup": {"lookup_site_register"},
}
