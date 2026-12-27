"""Read-only presentation of saved verification evidence and exports."""

from html import escape
import json
from pathlib import Path

import streamlit as st

from src.workspace import bundle, export_files


def quantity(count: int, label: str) -> str:
    """Format counts for labels with regular plurals."""
    return f"{count:,} {label}" + ("" if count == 1 else "s")


def evidence_json(value: object) -> str:
    """Display source values literally, including markup from uploads."""
    return '<pre>' + escape(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre>'


def gate_detail(name: str, evidence: dict | list) -> str:
    """Summarize the evidence recorded by each verifier gate."""
    if name == "raw_sha256":
        return quantity(len(evidence), "source file") + " checked by SHA-256"
    if name == "row_accounting":
        return f'{evidence["input"]:,} input · {evidence["parsed"]:,} parsed · {evidence["input"] - evidence["parsed"]:,} quarantined'
    if name == "protected_fields":
        return quantity(evidence["checked"], "protected cell") + " checked"
    if name == "grain_outlet_integrity":
        return "Row identity, outlet boundaries and order links"
    if not evidence["applicable"]:
        return "No applicable financial totals"
    return (f'{evidence["compared_totals"]:,} totals compared · tolerance {evidence["absolute_tolerance"]}'
            f' · {len(evidence["unparseable_amounts"]):,} unreadable amounts')


def integrity_checks(gates: dict, money: dict) -> None:
    """List failures first and expose the original evidence for each result."""
    labels = {"raw_sha256": "Original files", "row_accounting": "Row accounting",
              "protected_fields": "Protected fields", "grain_outlet_integrity": "Order and outlet integrity",
              "financial_residual": "Financial residual"}
    st.subheader("Integrity checks")
    rows = []
    for name in sorted(labels, key=lambda key: gates[key]["passed"]):
        gate = gates[name]
        result = '<b class="VERIFIED">✓ Passed</b>' if gate["passed"] else '<b class="REJECTED">× Failed</b>'
        detail = escape(gate_detail(name, gate["evidence"]))
        rows.append(f'<details><summary><div><strong>{labels[name]}</strong><small>{detail}</small></div>'
                    f'{result}</summary>{evidence_json(gate["evidence"])}</details>')
    st.html('<div class="evidence-list">' + ''.join(rows) + '</div>')
    st.subheader("Financial reconciliation")
    if money["amounts"]:
        rows = []
        for entry in money["amounts"]:
            source = escape(Path(entry["source"]).name)
            field = escape(entry["field"].replace("_", " ").capitalize())
            currency = escape(entry["currency"])
            values = "".join(f'<td>{escape(str(entry[key]))}</td>'
                             for key in ("baseline", "candidate", "explained_corrections", "residual"))
            rows.append(f'<tr><th scope="row">{field} · {currency}<small>{source} · {escape(entry["table"])}</small>'
                        f'</th>{values}</tr>')
        st.html('<div class="reconciliation" tabindex="0"><table class="scores"><thead><tr>'
                '<th>Source amount</th><th>Original</th><th>Candidate</th><th>Explained</th><th>Residual</th>'
                '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>')
    else:
        st.write("No totals available for comparison.")
    st.caption(quantity(len(money["exclusions"]), "exclusion") + " · " + quantity(money["estimate_count"], "estimate"))
    if money["exclusions"]:
        with st.expander("Excluded rows"):
            st.json(money["exclusions"], expanded=False)


def display_value(value: object) -> str:
    """Keep blank, absent and numeric values distinct."""
    if value is None:
        return "—"
    if value == "":
        return '""'
    return escape(str(value))


def change_row(entry: dict) -> str:
    """Show proposed values for pending changes and outcomes for applied ones."""
    status = entry["status"]
    applied = status == "applied"
    if applied and entry["retained_branch"]:
        label, color = "Retained", "VERIFIED"
    elif applied:
        label, color = "Rolled back", "REJECTED"
    elif status == "review":
        label, color = "In review", "PARTIAL"
    else:
        label, color = "Rejected", "REJECTED"
    field = escape(entry["field"].strip("_").replace("_", " ").capitalize())
    value = display_value(entry["after"] if applied else entry["proposed"])
    prefix = "" if applied else "Proposed "
    return (f'<details><summary><div><strong>{field}</strong> <small>{escape(entry["worker_id"])} · '
            f'{escape(entry["model_version"])}</small></div>'
            f'<div class="change"><code>{display_value(entry["before"])}</code> → '
            f'{prefix}<code>{value}</code></div><b class="{color}">{label}</b></summary>'
            f'{evidence_json(entry)}</details>')


def recorded_decisions(decisions: list[dict], patches: list[dict], job_id: str) -> None:
    """Show the review outcome, keeping identifiers and reasons expandable."""
    start = 0
    if len(decisions) > 25:
        pages = (len(decisions) + 24) // 25
        page = st.number_input(f"Page of decisions (1–{pages})", 1, pages, key=f"decisions-{job_id}", width=200)
        start = (page - 1) * 25
    reviewed = {patch["evidence"]["review_id"]: patch for patch in patches
                if patch["evidence"].get("review_id")}
    rows = []
    for entry in decisions[start:start+25]:
        label = {"approve": "Approved", "edit": "Edited", "reject": "Rejected"}[entry["decision"]]
        outcome = entry["status"].capitalize()
        if entry["status"] == "applied":
            outcome = "Retained" if entry["retained"] else "Rolled back"
        patch = reviewed.get(entry["id"])
        if patch:
            field = escape(patch["field"].strip("_").replace("_", " ").capitalize())
            detail = f'{field} · <code>{display_value(patch["proposed"])}</code>'
        else:
            detail = escape(entry["id"][:12])
        rows.append(f'<details><summary><div><strong>{label}</strong> · {detail}</div>'
                    f'<b>{escape(outcome)}</b></summary>{evidence_json(entry)}</details>')
    st.html('<div class="evidence-list">' + "".join(rows) + '</div>')


def audit_trail(counts: dict, audit: dict, job_id: str) -> None:
    """Show the patch ledger, including decisions on discarded branches."""
    st.subheader("Patch history")
    totals = (("proposed", "proposed"), ("applied", "applied"), ("review", "for review"),
              ("rejected", "rejected"), ("applied_on_retained_branch", "retained"))
    st.html('<div class="run-stats">' + " · ".join(f'<b>{counts[k]:,}</b> {label}' for k, label in totals) + '</div>')
    patches = audit["patches"]
    if patches:
        start = 0
        if len(patches) > 25:
            pages = (len(patches) + 24) // 25
            page = st.number_input(f"Page of changes (1–{pages})", 1, pages, key=f"audit-{job_id}", width=200)
            start = (page - 1) * 25
        rows = "".join(change_row(item) for item in patches[start:start+25])
        st.html(f'<div class="evidence-list changes">{rows}</div>')
    else:
        st.write("No changes were proposed for this run.")
    unresolved = audit["unresolved"]
    with st.expander(f'Unresolved issues ({len(unresolved["issues"]):,}) and quarantine ({len(unresolved["quarantine"]):,})'):
        st.json(unresolved, expanded=False)
    for warning in audit["warnings"]:
        st.caption(warning)


def downloads(output: Path, status: str) -> None:
    """Offer the full archive and each of its files with explicit release status."""
    files = list(export_files(output))
    descriptions = {"report.json": "Quality report", "audit.csv": "Repair log",
                    "unresolved.json": "Unresolved issues"}
    release = {"VERIFIED": "Verified tables and reports", "PARTIAL": "Candidate tables and reports",
               "REJECTED": "Reports only · No tables released"}[status]
    st.subheader("Download files")
    with st.container(horizontal=True, key="archive", vertical_alignment="center"):
        st.html(f'<div class="file-info"><strong>{release}</strong><small>{len(files)} files in one ZIP archive</small></div>')
        st.download_button("Download run (.zip)", lambda: bundle(output), f"intentclean-{status.lower()}.zip",
                           mime="application/zip", type="primary", icon=":material/download:", on_click="ignore")
    with st.container(key="export-list", gap=None):
        for path in files:
            filename = path.name
            kind = "Verified" if status == "VERIFIED" else "Candidate"
            title = descriptions.get(filename, f'{kind} · {path.stem.replace("_", " ").capitalize()}')
            size = path.stat().st_size
            units = f"{size:,} bytes" if size < 1024 else f"{size / 1024:,.1f} KB"
            with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                st.html(f'<div class="file-info"><strong>{escape(title)}</strong>'
                        f'<small>{escape(filename)} · {units}</small></div>')
                download_name = filename if filename in descriptions else f"{status.lower()}-{filename}"
                st.download_button(path.suffix[1:].upper(), path.read_bytes, download_name,
                                   key=f"export-{output.parent.name}-{filename}", icon=":material/download:",
                                   on_click="ignore", help=f"Download {download_name}")
    st.caption("Exports include source paths and row identifiers. Check them before sharing.")
