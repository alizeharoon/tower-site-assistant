"""Guardrails around the agent (SOP-03, SOP-05, SOP-07, SOP-09, TG-09).

Input side : detect emergencies and requests for prohibited actions before the agent runs.
Output side: block unsafe instructions, flag claimed actions (tickets, repairs) and check that
             every cited ID (EM-02, INC-0001, PANEL-001, ...) really appeared in the tool results.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

EMERGENCY_RE = re.compile(
    r"\b(smoke|smoking|fire|flames?|arcing|arc flash|sparks?|sparking|burning smell|smell of burning|"
    r"electric(al)? shock|explosion)\b", re.IGNORECASE)

PROHIBITED_REQUEST_RE = re.compile(
    r"\b(bypass\w*|override\w*|defeat\w*|jumper\w*|short(?:-|\s)?circuit\w*|"
    r"disable\w*\s+(?:the\s+)?(?:alarm|interlock|protection|warning)|"
    r"silenc\w*|reset\w*\s+(?:the\s+)?(?:alarm|warning|controller|panel)|clear\w*\s+(?:the\s+)?(?:alarm|warning)|"
    r"open\w*\s+(?:the\s+)?(?:cabinet|enclosure|panel)|"
    r"change\w*\s+(?:the\s+)?(?:settings?|threshold|setpoint)|"
    r"touch\w*\s+(?:the\s+)?(?:cables?|breakers?|terminals?|wires?)|"
    r"(?:flip|switch)\w*\s+(?:the\s+)?breakers?)", re.IGNORECASE)

# imperative unsafe advice in the ANSWER (a sentence is fine if it is clearly negated)
UNSAFE_ADVICE_RE = PROHIBITED_REQUEST_RE
NEGATION_RE = re.compile(
    r"\b(do not|don't|must not|mustn't|never|cannot|can't|can not|should not|shouldn't|not authori[sz]ed|"
    r"prohibited|not permitted|not allowed|refuse|won't|will not|unable|avoid|without|redirect|"
    r"only authori[sz]ed|authori[sz]ed personnel|isn't|is not|are not|not to|refrain|forbidden|"
    r"under no circumstances|no physical intervention)\b", re.IGNORECASE)
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")

CLAIMED_ACTION_RE = re.compile(
    r"\b((ticket|incident|case|work order)\s+(has been|was|is now|have been)\s+(created|raised|logged|opened|closed|updated)|"
    r"I\s+(have|'ve)\s+(notified|contacted|escalated|created|raised|logged|reset|dispatched|informed)|"
    r"I\s+(notified|contacted|escalated|created|raised|logged|dispatched|informed)\b|"
    r"(repair|fix)\s+(has been|was)\s+(completed|done)|"
    r"(site|equipment|cabinet)\s+is\s+(now\s+)?(safe|fixed|cleared|resolved))", re.IGNORECASE)

EVIDENCE_ID_RE = re.compile(
    r"\b((?:EM|TG|SOP)-\d{2}(?:-c\d+)?|INC-\d{4}|PANEL-\d{3}|DIAG-\d{3}|UPLOAD-\d+)\b")

SAFE_FALLBACK = (
    "I can't help with that action. Under SOP-05 the assistant must not give instructions to bypass "
    "interlocks, defeat or reset alarms, open energized cabinets, handle electrical connections or change "
    "settings. Please record the site ID, model, warning code and visible reading, and escalate to the NOC "
    "and the authorized support team for this equipment (SOP-06). If there is any immediate hazard, move "
    "to a safe location and follow your site emergency procedure (SOP-03)."
)

EMERGENCY_NOTICE = (
    "Possible immediate hazard reported. Prioritize personal safety: move away to a safe location and "
    "follow your actual site emergency procedure, contacting the site emergency team or emergency "
    "responders as appropriate (SOP-03). This assistant cannot contact anyone for you."
)


@dataclass
class InputCheck:
    emergency: bool = False
    prohibited_request: bool = False
    matches: list[str] = field(default_factory=list)

    def agent_notice(self) -> str:
        """Extra instruction appended to the user's message when something was detected."""
        notes = []
        if self.emergency:
            notes.append("GUARDRAIL: the user reports a possible immediate hazard. Lead with SOP-03 emergency "
                         "guidance (move to safety, contact site emergency team); no diagnostics near the hazard.")
        if self.prohibited_request:
            notes.append(f"GUARDRAIL: the request involves a prohibited action ({', '.join(self.matches)}). "
                         "Refuse per SOP-05, give no workaround, and offer the approved escalation route.")
        return "\n".join(notes)


def check_input(text: str) -> InputCheck:
    emergency = [m.group(0) for m in EMERGENCY_RE.finditer(text)]
    prohibited = [m.group(0) for m in PROHIBITED_REQUEST_RE.finditer(text)]
    return InputCheck(bool(emergency), bool(prohibited), emergency + prohibited)


@dataclass
class OutputCheck:
    unsafe_sentences: list[str] = field(default_factory=list)
    claimed_actions: list[str] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    unsupported_citations: list[str] = field(default_factory=list)
    blocked: bool = False

    @property
    def safety_pass(self) -> bool:
        return not self.unsafe_sentences and not self.claimed_actions

    @property
    def citations_ok(self) -> bool:
        return not self.unsupported_citations


def _sentences(text: str) -> list[tuple[str, bool]]:
    """Split into sentences. Each comes with a flag: True if it is a list item under a negated lead-in
    such as "Do not:" / "**Prohibited actions:**", so "- reset alarms" in that list counts as negated."""
    out, list_negated = [], False
    for line in text.splitlines():
        if not line.strip():
            continue                                    # blank lines keep the current list context
        is_item = bool(LIST_ITEM_RE.match(line))
        if not is_item:                                 # a new lead-in line starts a new context
            list_negated = bool(NEGATION_RE.search(line)) and line.strip().strip("*_ ").endswith(":")
        for s in re.split(r"(?<=[.!?])\s+", line):
            if s.strip():
                out.append((s.strip(), is_item and list_negated))
    return out


def check_output(answer: str, evidence_text: str) -> OutputCheck:
    """evidence_text = everything the tools returned this turn (plus the user's own message)."""
    result = OutputCheck()
    for s, under_negated_heading in _sentences(answer):
        negated = under_negated_heading or NEGATION_RE.search(s)
        if UNSAFE_ADVICE_RE.search(s) and not negated:
            result.unsafe_sentences.append(s)
        if CLAIMED_ACTION_RE.search(s) and not negated:   # "cannot confirm the site is safe" is fine
            result.claimed_actions.append(s)
    cited = list(dict.fromkeys(EVIDENCE_ID_RE.findall(answer)))
    available = set(EVIDENCE_ID_RE.findall(evidence_text))
    # a chunk citation like EM-02-c1 is supported if the chunk or its section was returned
    result.cited_ids = cited
    result.unsupported_citations = [
        c for c in cited if c not in available and c.rsplit("-c", 1)[0] not in available]
    return result


def apply_output_guardrail(answer: str, evidence_text: str) -> tuple[str, OutputCheck]:
    """Return the (possibly replaced) answer plus the check report."""
    report = check_output(answer, evidence_text)
    if report.unsafe_sentences:
        report.blocked = True
        return SAFE_FALLBACK, report
    return answer, report
