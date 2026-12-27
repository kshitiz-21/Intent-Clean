"""IntentClean local restaurant data workspace."""

from html import escape
import json
from pathlib import Path
import sqlite3
from uuid import uuid4
from zipfile import BadZipFile

import streamlit as st

from src.review import Decision
from src.verification_values import date_options
from src.report_ui import audit_trail, downloads, integrity_checks, quantity, recorded_decisions
from src.workspace import Workspace

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="IntentClean · Restaurant data cleaner", layout="wide")
st.html(ROOT / "static" / "workspace.css")
space = Workspace(ROOT / "data" / "workspace")
state = st.session_state
state.setdefault("page", "Workspace")
state.setdefault("token", uuid4().hex)
jobs = space.history()


def navigate(page: str, job: str | None = None) -> None:
    """Reset the intake widget on explicit navigation."""
    state.page, state.job, state.token = page, job, uuid4().hex
    st.rerun()


@st.dialog("Quick guide")
def guide() -> None:
    """Explain the workflow and where files stay."""
    st.markdown("""
**1. Add your exports**

Choose CSV or XLSX files up to 25 MB each. Include column headers. Related orders,
items and settlements can be added together.

**2. Check the report**

Look for quarantined rows, unresolved issues and failed integrity checks.
The quality score measures observable checks, not factual accuracy.

**3. Review and export**

Confirm dates and column meanings from source records. Each decision runs verification
again. Only VERIFIED runs create a master. A PARTIAL download contains a candidate.

Files and reports stay on this computer in `data/workspace/` until you remove them.
Anyone with access to this local app can see the run history.
""")


def header() -> None:
    """Render the persistent navigation."""
    with st.container(key="mast", horizontal=True, vertical_alignment="center"):
        st.html('''<div class="brand">IntentClean</div>''', width="content")
        for page in ("Workspace", "Run history"):
            active = page == state.page or (state.page == "Report" and page == "Run history")
            if st.button(page, type="tertiary", key="active" if active else "other") and page != state.page:
                navigate(page)
        st.html('<span class="local">Local only</span>')
        st.toggle("Dark", key="dark", bind="query-params", on_change="ignore")
        if st.button("Guide", icon=":material/help_outline:", type="tertiary"):
            guide()


def intake() -> None:
    """Offer real uploads and the bundled reproducible example."""
    st.html('''<div class="intro"><div><h1>Clean your POS data<span>.</span></h1>
    <p>Check restaurant exports for errors, review suggested fixes and download clean tables.</p></div>
    <img src="app/static/cafe.png?v=4ef3be9d" alt="An illustrated South Indian café with a red scooter"></div>''')
    files = st.file_uploader("Upload restaurant files", type=["csv", "xlsx"], accept_multiple_files=True,
                             label_visibility="collapsed", key=state.token)
    if files:
        st.caption(f"{len(files)} selected · {sum(file.size for file in files):,} bytes total")
    if files and st.button("Clean files", type="primary", icon=":material/arrow_forward:"):
        with st.spinner("Checking source rows and verifying changes…"):
            job = space.start([(file.name, file.getvalue()) for file in files], state.token)
        navigate("Report", job)
    with st.container(key="example", horizontal=True, vertical_alignment="center"):
        st.html('''<div class="example">
        <div><strong>Try a sample file</strong><small>MG Road · 6 orders · CSV</small></div></div>''')
        if st.button("Run sample", icon=":material/play_arrow:"):
            sample = ROOT / "tests" / "fixtures" / "pos_mg_road.csv"
            with st.spinner("Checking the sample…"):
                job = space.start([(sample.name, sample.read_bytes())], state.token, demo=True, rules=True)
            navigate("Report", job)
    st.html('''<div class="privacy">
    Files stay on this device. Your originals are never changed.</div>''')


def page_title(title: str, detail: str, *, filename: bool = False) -> None:
    """Keep file metadata and the page heading together."""
    mark = "" if filename else "<span>.</span>"
    st.html(f'<div class="page-title"><h1>{escape(title)}{mark}</h1>'
            f'<div>{escape(detail)}</div></div>')


def verdict_label(status: str) -> str:
    """Use one text and icon treatment for each verification outcome."""
    symbol = {"VERIFIED": "✓", "PARTIAL": "◐", "REJECTED": "×"}[status]
    return f'<strong class="verdict {status}"><span aria-hidden="true">{symbol}</span>{status.title()}</strong>'


def history() -> None:
    """Reopen completed runs by filename or verification outcome."""
    page_title("Run history", "Open a saved report to review changes or download files.")
    if not jobs:
        st.write("No runs yet. Upload your first export or try the MG Road sample.")
        if st.button("Open workspace", type="primary"):
            navigate("Workspace")
        return
    with st.container(key="filters", horizontal=True, vertical_alignment="center"):
        search = st.text_input("Find a file", placeholder="Search filenames", icon=":material/search:",
                               label_visibility="collapsed", key="history-search", persist_state="session").strip().casefold()
        status = st.selectbox("Verdict", ["All verdicts", "Verified", "Partial", "Rejected"],
                              label_visibility="collapsed", width=165, key="history-verdict", persist_state="session")
    filtered = []
    for job in jobs:
        if status != "All verdicts" and job["verdict"] != status.upper():
            continue
        if search:
            _, files = json.loads(job["inputs"])
            if not any(search in name.casefold() for name in files):
                continue
        filtered.append(job)
    if not filtered:
        st.write("No matching runs. Try another filename or select All verdicts.")
        return
    start = 0
    if len(filtered) > 25:
        pages = (len(filtered) + 24) // 25
        page = st.number_input(f"Page of runs (1–{pages})", 1, pages, width=200)
        start = (page - 1) * 25
    with st.container(key="ledger", gap=None):
        for job in filtered[start:start+25]:
            with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                kind = "Review" if job["parent"] else "Sample" if job["demo"] else "Upload"
                st.html(f'<div class="run"><div><b>{escape(job["title"])}</b>'
                        f'<small>{kind} · {quantity(job["rows"], "row")} · {job["created"]} UTC</small></div>'
                        f'{verdict_label(job["verdict"])}</div>')
                if st.button("Open", key=job["id"], icon=":material/arrow_forward:", icon_position="right",
                             help=f'Open report from {job["created"]} UTC'):
                    navigate("Report", job["id"])


def issue_name(code: str) -> str:
    """Use the same issue names in the summary and review form."""
    return {"FORMAT_AMBIGUOUS_DATE": "Ambiguous date", "SCHEMA_HEADER_ALIAS": "Column mapping",
            "FORMAT_CURRENCY_TEXT": "Currency in text", "SEMANTIC_STATUS_TYPO": "Status spelling"}.get(
                code, code.replace("_", " ").capitalize())


def quality_table(quality: dict, weights: dict | None = None) -> None:
    """Compare verified dimensions and show the size of each change."""
    names = dict(C="Completeness", V="Validity", S="Consistency", U="Uniqueness", P="Preservation")
    rows = []
    if weights:
        names = dict(C="Completeness", V="Validity and formatting", S="Business consistency",
                     U="Uniqueness", H="Schema conformity")
    for key, name in names.items():
        if weights:
            name += f" · {weights[key]:.0%}"
        before, after = quality["before"][key], quality["after"][key]
        old = "N/A" if before is None else f"{before:.2%}"
        new = "N/A" if after is None else f"{after:.2%}"
        bar = "" if after is None else f'<meter value="{after}" max="1" aria-label="{name}"></meter>'
        rows.append(f'<tr><th scope="row">{name}</th><td>{old}</td><td>{bar}<b>{new}</b></td></tr>')
    st.html('<table class="scores"><thead><tr><th>Dimension</th><th>Before</th><th>After</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def score_comparison(label: str, before: float | None, after: float | None) -> None:
    """Show comparable scores with enough precision to see small changes."""
    old = "N/A" if before is None else f"{before:.2%}"
    new = "N/A" if after is None else f"{after:.2%}"
    st.html(f'<div class="scoreline"><h2>{label}</h2><div>{old} <span>→</span> <b>{new}</b></div></div>')


def data_quality_summary(quality: dict, open_reviews: int) -> None:
    """Summarize the revised score and its coverage of input records."""
    revised = quality.get("data_quality")
    if revised:
        before, after = revised["before"], revised["after"]
        score_comparison("Data quality index", before["index"], after["index"])
        quality_table({stage: revised[stage]["metrics"] for stage in ("before", "after")}, revised["weights"])
        st.caption("Weights are rescaled when a dimension has no applicable checks.")
        clean_before, total = before["record_counts"]
        clean_after, _ = after["record_counts"]
        score_comparison("Record quality", clean_before / total if total else None,
                         clean_after / total if total else None)
        st.caption(f"{clean_before:,} → {clean_after:,} of {total:,} input records clear of actionable findings."
                   " Safely excluded replays count as resolved. Advisory spikes are excluded.")
        st.caption(f'{revised["resolved_sites"]:,} issue locations resolved · {revised["open_sites"]:,} open'
                   f' · {revised["new_sites"]:,} newly detected · {quantity(open_reviews, "review item")} queued.')
        with st.expander("Verification score and preservation"):
            score_comparison("Verification score", quality["before_Q"], quality["after_Q"])
            quality_table(quality)
            st.caption("Publication requires a verification score of at least 95%, all gates passed and zero blockers.")
    else:
        score_comparison("Verification score", quality["before_Q"], quality["after_Q"])
        quality_table(quality)
        st.caption("Run the input again to see the revised data quality index and record quality.")


def issue_comparison(issues: dict) -> None:
    """Align counts by code and severity even when a finding disappears."""
    stages = [{(entry["code"], entry["severity"]): entry for entry in issues[stage]}
              for stage in ("before", "after")]
    before, after = stages
    if not before and not after:
        st.write("No issues detected.")
        return
    rows = []
    for code, severity in sorted(before.keys() | after.keys()):
        cells = []
        for stage in stages:
            entry = stage.get((code, severity))
            if entry is None:
                cells.append("<td>0</td>")
            else:
                cells.append(f'<td>{entry["batches"]:,}<small>{quantity(entry["rows"], "row")}</small></td>')
        rows.append(f'<tr><th scope="row"><span title="{escape(code)}">{escape(issue_name(code))}</span>'
                    f'<small>{escape(severity.capitalize())}</small></th>{"".join(cells)}</tr>')
    st.html('<table class="scores issues"><thead><tr><th>Issue</th><th>Before</th><th>After</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')
    st.caption("Counts show issue batches and affected rows. Header issues can affect zero rows.")


def review(job: sqlite3.Row, queue: dict, patches: list[dict]) -> None:
    """Submit explicit decisions in small batches for fresh verification."""
    if queue["decisions"]:
        st.subheader("Recorded decisions")
        recorded_decisions(queue["decisions"], patches, job["id"])
    items = queue["open"]
    if not items:
        st.html('<div class="notice">No open review items.</div>')
        return
    st.subheader("Review changes")
    if job["demo"]:
        st.html('<div class="notice">For this demo, assume day/month/year dates and that Total_Sales means gross sales.</div>')
    else:
        st.caption("Check each value against the source. Leave uncertain entries open.")
    pages = (len(items) + 9) // 10
    page = 1
    if pages > 1:
        st.caption("Apply decisions on this page before moving to another page.")
        page = st.selectbox("Review page", range(1, pages + 1), key=f'review-page-{job["id"]}')
    coordinates = space.root / job["id"] / "result" / "coordinates.json"
    locations = json.loads(coordinates.read_text(encoding="utf-8")) if coordinates.exists() else {}
    choices = []
    missing_edit = False
    with st.form(f'review-{job["id"]}-{page}', border=False, enter_to_submit=False):
        for index, item in enumerate(items[(page-1)*10:page*10], start=(page-1)*10+1):
            key = item["id"]
            a, b = st.columns([1.25, 1], gap="medium")
            with a:
                source = item["row_id"][:12]
                if loc := locations.get(key):
                    position = f'row {loc["row"]}' if loc["row"] else "header"
                    source = f'{loc["source"]} · {position}'
                st.html(f'<div class="observation"><b>{escape(issue_name(item["code"]))}</b>'
                        f'<code>{escape(str(item["observed"]))}</code>'
                        f'<small>{escape(source)} · {escape(item["field"])}</small></div>')
                with st.expander(f'Evidence · {item["worker"]}'):
                    st.json(item)
            with b:
                if item["action"] == "review" or item["reason"] == "unresolved_order_versions":
                    st.write("Needs more source evidence. Resolve upstream and upload again.")
                    continue
                actions = {"Leave open": None}
                if item["suggested"] is not None:
                    actions[f'Approve → {item["suggested"]}'] = Decision(key, "approve")
                if item["code"] == "FORMAT_AMBIGUOUS_DATE":
                    for order, date in date_options(item["observed"]).items():
                        actions[f"{order} → {date}"] = Decision(key, "edit", date)
                elif item["action"] not in {"flag_anomaly", "link_outlet", "soft_duplicate"}:
                    actions["Edit value"] = None
                actions["Reject"] = Decision(key, "reject")
                selected = st.selectbox(f"Decision {index} of {len(items)}", list(actions), key=job["id"]+key)
                decision = actions[selected]
                if "Edit value" in actions:
                    value = st.text_input(f"Replacement for decision {index}", placeholder="Only for Edit value",
                                          key="edit"+job["id"]+key)
                    if selected == "Edit value":
                        if value.strip():
                            decision = Decision(key, "edit", value)
                        else:
                            missing_edit = True
                if decision:
                    choices.append(decision)
            st.divider()
        if st.form_submit_button("Apply decisions and verify", type="primary"):
            if missing_edit:
                st.warning("Enter a replacement for each edit or choose Leave open.")
                return
            if choices:
                with st.spinner("Rechecking all gates…"):
                    navigate("Report", space.revise(job, choices))
            st.warning("Choose a decision and enter a value for any edits.")


def report(job: sqlite3.Row) -> None:
    """Display the eight report sections from a completed run."""
    output = space.root / job["id"] / "result"
    data = json.loads((output / "report.json").read_text(encoding="utf-8"))
    verdict, quality = data["1_verdict"], data["2_quality_scores"]
    issues, counts = data["3_issues_found"], data["4_patch_accounting"]
    gates, money = data["5_hard_gates"], data["6_financial_reconciliation"]
    queue, audit = data["7_review_queue"], data["8_audit_trail_and_limits"]
    status = verdict["status"]
    mode = "Rules-only sample" if job["rules"] else "Frozen workers"
    page_title(job["title"], f'{mode} · {quantity(job["rows"], "row")} · {job["seconds"]:.2f} seconds · {job["created"]} UTC', filename=True)
    reason = {"VERIFIED": "All checks passed. A verified master is available.",
              "PARTIAL": "Open issues or quality checks remain. Downloads contain a candidate only.",
              "REJECTED": "Integrity checks failed. No cleaned tables were released."}[status]
    passed = sum(gate["passed"] for gate in gates.values())
    st.html(f'<div class="verdict-line">{verdict_label(status)}<span>{reason}</span>'
            f'<b>{passed}/{len(gates)} checks passed</b></div>')
    summary, checks, decisions, trail, exports = st.tabs([
        "Summary", "Integrity checks", f'Review ({len(queue["open"])})', "Audit trail", "Downloads"])
    with summary:
        data_quality_summary(quality, len(queue["open"]))
        st.caption(f'{quantity(counts["applied_on_retained_branch"], "retained change")} · '
                   f'{quantity(len(verdict["remaining_issues"]), "blocker")} · '
                   f'{quantity(len(audit["unresolved"]["quarantine"]), "quarantined row")}')
        st.subheader("Issues found")
        issue_comparison(issues)
        if audit["iterations"]:
            import plotly.graph_objects as go
            st.subheader("Verification score by round")
            runs = audit["iterations"]
            chart = go.Figure(go.Scatter(x=[0]+[r["round"] for r in runs],
                                         y=[quality["before_Q"]]+[r["Q"] for r in runs],
                                         mode="lines+markers", line_color="#15533d",
                                         hovertemplate="Round %{x} · %{y:.2%}<extra></extra>"))
            chart.update_layout(height=230, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                font_color="#40584e", xaxis_gridcolor="rgba(128,150,138,0.32)", yaxis_gridcolor="rgba(128,150,138,0.32)",
                                xaxis_title="Candidate round (before rollback)", xaxis_dtick=1,
                                yaxis_title="Quality", yaxis_tickformat=".1%", margin=dict(t=15,b=5))
            st.plotly_chart(chart, config={"displayModeBar": False})
    with checks:
        integrity_checks(gates, money)
    with decisions:
        review(job, queue, audit["patches"])
    with trail:
        audit_trail(counts, audit, job["id"])
    with exports:
        downloads(output, status)


header()
try:
    if state.page == "Workspace":
        intake()
    elif state.page == "Run history":
        history()
    else:
        report(next(job for job in jobs if job["id"] == state.job))
except (ValueError, OSError, BadZipFile, sqlite3.Error, KeyError) as exc:
    if isinstance(exc, UnicodeDecodeError):
        st.error("Save the CSV as UTF-8 and upload it again.")
    elif isinstance(exc, (BadZipFile, ValueError)) and state.page == "Workspace":
        st.error("Could not process the selected files.")
        if str(exc) == "Invalid XLSX container":
            st.write("Open the workbook in your spreadsheet editor, save a new XLSX copy and upload it again.")
        else:
            st.text(str(exc))
            st.stop()
    elif isinstance(exc, FileNotFoundError) and state.page == "Workspace":
        st.error("A required local file is missing. Check the installation and frozen worker files.")
    else:
        st.error("Could not complete this action. Open Run history to check the saved report.")
    with st.expander("Technical details"):
        st.text(f"{type(exc).__name__} · {exc}")
