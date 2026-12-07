"""Structured, read-only data: the site register and historical incident records."""
from __future__ import annotations

import csv
import re
from functools import lru_cache

from . import config
from .knowledge import normalize_code, normalize_model

SITE_ID_RE = re.compile(r"^[A-Z]{3}-\d{3}$")


def normalize_site_id(value: str | None) -> str | None:
    """'lhr 045' / 'LHR045' / 'LHR-045' -> 'LHR-045'; None if it doesn't look like a site ID."""
    if not value:
        return None
    m = re.search(r"\b([A-Za-z]{3})[-\s]?(\d{3})\b", value.strip())
    if not m:
        return None
    site = f"{m.group(1).upper()}-{m.group(2)}"
    return site if SITE_ID_RE.match(site) else None


@lru_cache(maxsize=1)
def site_register() -> dict[str, dict]:
    with open(config.SITE_REGISTER_CSV, encoding="utf-8", newline="") as f:
        return {row["site_id"]: row for row in csv.DictReader(f)}


@lru_cache(maxsize=1)
def incidents() -> list[dict]:
    with open(config.INCIDENTS_CSV, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def lookup_site(site_id: str) -> dict | None:
    site = normalize_site_id(site_id)
    return site_register().get(site) if site else None


def find_incidents(site_id: str, warning_code: str | None = None,
                   equipment_model: str | None = None) -> list[dict]:
    """Exact-match filter (TG-06): same site, and same code / model when given. Newest first."""
    site = normalize_site_id(site_id)
    code = normalize_code(warning_code)
    model = normalize_model(equipment_model)
    rows = [
        r for r in incidents()
        if r["site_id"] == site
        and (code is None or r["warning_code"] == code)
        and (model is None or r["equipment_model"] == model)
    ]
    return sorted(rows, key=lambda r: r["observed_date"], reverse=True)
