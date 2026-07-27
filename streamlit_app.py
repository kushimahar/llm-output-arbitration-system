"""Verdict Explorer UI.

Run with: streamlit run streamlit_app.py

Four tabs: arbitrate a single output with inline-annotated evidence and a
critic comparison panel, batch-arbitrate several outputs at once, browse
history, and see critic behavior analytics across everything ever run.
"""
import asyncio
import html
import re

import pandas as pd
import streamlit as st

from src.analytics import compute_analytics
from src.demo_cases import DEMO_CASES
from src.graph import arbitrate, arbitrate_async
from src.models import ArbitrationRequest, ArbitrationResult, Severity
from src.storage import get_arbitration, list_recent, save_arbitration

st.set_page_config(page_title="LLM Output Arbitration System", page_icon="⚖️", layout="wide")

SEVERITY_COLOR = {Severity.HIGH: "#f8d7da", Severity.MEDIUM: "#fff3cd", Severity.LOW: "#e2e3e5"}
SEVERITY_BORDER = {Severity.HIGH: "#dc3545", Severity.MEDIUM: "#d39e00", Severity.LOW: "#6c757d"}


def annotate_output(output_text: str, result: ArbitrationResult) -> str:
    """Wrap confirmed/dismissed issue quotes in colored <mark> spans:
    red border = confirmed, grey = dismissed, only where the quote is an
    actual substring of the output (disagreement-style quotes that
    reference two different sentences are listed separately, not inlined)."""
    spans = []
    for ci in result.verdict.confirmed_issues:
        idx = output_text.lower().find(ci.quote.lower())
        if idx != -1:
            spans.append((idx, idx + len(ci.quote), SEVERITY_COLOR[ci.severity], SEVERITY_BORDER[ci.severity], "confirmed"))
    for df in result.verdict.dismissed_flags:
        idx = output_text.lower().find(df.quote.lower())
        if idx != -1:
            spans.append((idx, idx + len(df.quote), "#eef1f5", "#adb5bd", "dismissed"))

    spans.sort(key=lambda s: s[0])
    merged = []
    for s in spans:
        if merged and s[0] < merged[-1][1]:
            continue  # skip overlaps, keep the first (confirmed issues are added first)
        merged.append(s)

    out = []
    cursor = 0
    for start, end, bg, border, kind in merged:
        out.append(html.escape(output_text[cursor:start]))
        label = "confirmed issue" if kind == "confirmed" else "dismissed flag"
        out.append(
            f'<mark title="{label}" style="background:{bg};border-bottom:2px solid {border};'
            f'padding:0 2px;border-radius:2px">{html.escape(output_text[start:end])}</mark>'
        )
        cursor = end
    out.append(html.escape(output_text[cursor:]))
    return "".join(out)


def render_verdict(result: ArbitrationResult):
    v = result.verdict
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Quality score", f"{v.quality_score:.1f}/10")
    c2.metric("Confidence", f"{v.confidence:.1f}/5")
    c3.metric("Disagreements", len(result.disagreements))
    c4.metric("Short-circuited", "yes" if result.short_circuited else "no")

    st.markdown("#### Annotated output")
    st.caption("Red = confirmed issue · grey = dismissed flag (hover for detail)")
    st.markdown(
        f'<div style="padding:1rem;border:1px solid #e5e7eb;border-radius:8px;line-height:1.6">'
        f'{annotate_output(result.request.output_text, result)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Critic comparison")
    scores = [c.score for c in result.critiques]
    spread = max(scores) - min(scores) if scores else 0
    cols = st.columns(3)
    for col, critique in zip(cols, sorted(result.critiques, key=lambda c: c.dimension.value)):
        is_outlier = spread >= 1.5 and (critique.score == max(scores) or critique.score == min(scores))
        border_color = "#d39e00" if is_outlier else "#1f8a4c"
        with col:
            st.markdown(
                f'<div style="border-top:3px solid {border_color};padding-top:0.5rem">'
                f"<strong>{critique.dimension.value.title()}</strong><br>"
                f"<span style='color:#6b7280;font-size:0.85rem'>{critique.critic_model}</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.metric("Score", f"{critique.score:.1f}/5", label_visibility="collapsed")
            st.caption(f"confidence {critique.confidence:.1f}/5 · {len(critique.issues)} issue(s)")
            if critique.error:
                st.error(f"Degraded: {critique.error}")
            st.caption(critique.reasoning)
            for issue in critique.issues:
                st.markdown(f"- **[{issue.severity.value}]** {issue.problem}")

    if result.disagreements:
        st.markdown("#### Disagreements")
        for d in result.disagreements:
            st.warning(f"**{d.type.value}** ({', '.join(dd.value for dd in d.dimensions_involved)}): {d.description}")

    st.markdown("#### Adjudicator verdict")
    st.info(v.summary)
    if v.confirmed_issues:
        st.markdown("**Confirmed issues**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "severity": ci.severity.value,
                        "problem": ci.problem,
                        "raised by": ", ".join(d.value for d in ci.raised_by),
                        "evidence": ci.evidence,
                    }
                    for ci in v.confirmed_issues
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    if v.dismissed_flags:
        with st.expander(f"Dismissed flags ({len(v.dismissed_flags)})"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"raised by": df.raised_by.value, "problem": df.problem, "reasoning": df.reasoning}
                        for df in v.dismissed_flags
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )


tab_arbitrate, tab_batch, tab_history, tab_analytics = st.tabs(
    ["Arbitrate", "Batch mode", "History", "Analytics"]
)

with tab_arbitrate:
    st.markdown("### Arbitrate a single output")
    example_key = st.selectbox(
        "Load an example", ["(custom)"] + list(DEMO_CASES.keys()), format_func=lambda k: DEMO_CASES[k].label if k in DEMO_CASES else k
    )
    example = DEMO_CASES.get(example_key)

    output_text = st.text_area("Output to evaluate", value=example.output_text if example else "", height=120)
    col_a, col_b = st.columns(2)
    original_prompt = col_a.text_area(
        "Original prompt (optional)", value=(example.original_prompt or "") if example else "", height=100
    )
    context = col_b.text_area(
        "Reference context (optional)", value=(example.context or "") if example else "", height=100
    )

    if st.button("Run arbitration", type="primary"):
        if not output_text.strip():
            st.error("Output text is required.")
        else:
            with st.spinner("Dispatching to 3 critics in parallel, then adjudicating..."):
                request = ArbitrationRequest(
                    output_text=output_text,
                    original_prompt=original_prompt or None,
                    context=context or None,
                    label=example.label if example else None,
                )
                result = arbitrate(request)
                save_arbitration(result)
            st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        st.divider()
        render_verdict(st.session_state["last_result"])

with tab_batch:
    st.markdown("### Batch arbitration")
    st.caption("Edit the table below (defaults to the four demo cases) and run them all concurrently.")

    default_rows = [
        {"output_text": r.output_text, "original_prompt": r.original_prompt or "", "context": r.context or ""}
        for r in DEMO_CASES.values()
    ]
    edited = st.data_editor(pd.DataFrame(default_rows), num_rows="dynamic", use_container_width=True)

    if st.button("Run batch"):
        requests = [
            ArbitrationRequest(
                output_text=row["output_text"],
                original_prompt=row["original_prompt"] or None,
                context=row["context"] or None,
            )
            for _, row in edited.iterrows()
            if str(row["output_text"]).strip()
        ]
        if not requests:
            st.error("Add at least one row with output_text.")
        else:
            with st.spinner(f"Arbitrating {len(requests)} outputs concurrently..."):
                async def _run_batch():
                    return await asyncio.gather(*(arbitrate_async(r) for r in requests))

                results = asyncio.run(_run_batch())
                for r in results:
                    save_arbitration(r)
            st.session_state["batch_results"] = results

    if "batch_results" in st.session_state:
        st.divider()
        rows = []
        for r in st.session_state["batch_results"]:
            excerpt = r.request.output_text[:80] + ("..." if len(r.request.output_text) > 80 else "")
            rows.append(
                {
                    "id": r.arbitration_id,
                    "output (excerpt)": excerpt,
                    "quality score": r.verdict.quality_score,
                    "confidence": r.verdict.confidence,
                    "confirmed issues": len(r.verdict.confirmed_issues),
                    "disagreements": len(r.disagreements),
                    "short-circuited": r.short_circuited,
                }
            )
        st.dataframe(pd.DataFrame(rows).sort_values("quality score"), use_container_width=True, hide_index=True)

with tab_history:
    st.markdown("### Recent arbitrations")
    recent = list_recent(50)
    if not recent:
        st.info("No arbitrations recorded yet -- run one in the Arbitrate tab.")
    else:
        rows = [
            {
                "id": r.arbitration_id,
                "label": r.request.label or "",
                "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M"),
                "quality score": r.verdict.quality_score,
                "confirmed issues": len(r.verdict.confirmed_issues),
            }
            for r in recent
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        selected_id = st.selectbox("View detail for", [r.arbitration_id for r in recent])
        if selected_id:
            st.divider()
            render_verdict(get_arbitration(selected_id))

with tab_analytics:
    st.markdown("### Critic behavior analytics")
    summary = compute_analytics(list_recent(500))
    if summary.total_arbitrations == 0:
        st.info("No arbitrations recorded yet.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total arbitrations", summary.total_arbitrations)
        c2.metric("Avg quality score", f"{summary.avg_quality_score:.1f}/10")
        c3.metric("Agreement rate", f"{summary.agreement_rate*100:.0f}%")
        c4.metric("Short-circuit rate", f"{summary.short_circuit_rate*100:.0f}%")

        st.markdown("#### Per-critic breakdown")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "dimension": d.dimension.value,
                        "avg score": d.avg_score,
                        "avg confidence": d.avg_confidence,
                        "issues raised": d.issues_raised,
                        "issues confirmed": d.issues_confirmed,
                        "issues dismissed": d.issues_dismissed,
                        "overrule rate": f"{d.overrule_rate*100:.0f}%",
                        "error rate": f"{d.error_rate*100:.0f}%",
                    }
                    for d in summary.per_dimension.values()
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        if summary.disagreement_type_counts:
            st.markdown("#### Disagreement types")
            st.bar_chart(pd.Series(summary.disagreement_type_counts))
