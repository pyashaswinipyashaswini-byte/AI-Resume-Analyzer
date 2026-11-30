"""Reusable visual components and CSS styling for the Streamlit UI."""

import html
import streamlit as st

from src.recommender import JobRecommendation

CUSTOM_CSS = """
<style>
.hero-box {
    background: linear-gradient(135deg, #1E1B4B 0%, #312E81 50%, #0F172A 100%);
    border: 1px solid rgba(129, 140, 248, 0.35);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.45);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 0.35rem 0;
}
.hero-subtitle {
    font-size: 0.98rem;
    color: #CBD5E1;
    margin: 0;
}
.pill-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.35rem 0 0.75rem 0;
}
.pill {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}
.pill-info {
    background: rgba(99, 102, 241, 0.18);
    color: #C7D2FE;
    border: 1px solid rgba(129, 140, 248, 0.4);
}
.pill-match {
    background: rgba(16, 185, 129, 0.18);
    color: #A7F3D0;
    border: 1px solid rgba(52, 211, 153, 0.4);
}
.pill-miss {
    background: rgba(245, 158, 11, 0.16);
    color: #FDE68A;
    border: 1px solid rgba(251, 191, 36, 0.4);
}
.stat-card {
    background: #111827;
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    text-align: left;
}
.stat-label {
    font-size: 0.8rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.stat-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 0.2rem;
}
.score-badge {
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.95rem;
}
.score-high {
    background: rgba(16, 185, 129, 0.2);
    color: #6EE7B7;
    border: 1px solid rgba(52, 211, 153, 0.45);
}
.score-mid {
    background: rgba(99, 102, 241, 0.2);
    color: #A5B4FC;
    border: 1px solid rgba(129, 140, 248, 0.45);
}
.score-low {
    background: rgba(245, 158, 11, 0.2);
    color: #FCD34D;
    border: 1px solid rgba(251, 191, 36, 0.45);
}
</style>
"""


def inject_custom_css() -> None:
    """Apply custom dashboard styles to the current Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    """Render a styled gradient hero header card."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">{safe_title}</div>
            <div class="hero-subtitle">{safe_subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(label: str, value: str) -> None:
    """Render a clean KPI stat card."""
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{html.escape(label)}</div>
            <div class="stat-value">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_skill_pills(
    skills: list[str],
    variant: str = "info",
    empty_text: str = "None",
) -> None:
    """Render skills as colored pill badges (`info`, `match`, or `miss`)."""
    if not skills:
        st.caption(empty_text)
        return

    css_class = {
        "info": "pill pill-info",
        "match": "pill pill-match",
        "miss": "pill pill-miss",
    }.get(variant, "pill pill-info")

    pills_html = "".join(
        f'<span class="{css_class}">{html.escape(skill)}</span>'
        for skill in skills
    )
    st.markdown(f'<div class="pill-wrap">{pills_html}</div>', unsafe_allow_html=True)


def render_job_card(rank: int, rec: JobRecommendation) -> None:
    """Render a styled job recommendation card with color-coded match score."""
    if rec.overall_score >= 60.0:
        badge_class = "score-badge score-high"
    elif rec.overall_score >= 30.0:
        badge_class = "score-badge score-mid"
    else:
        badge_class = "score-badge score-low"

    with st.container(border=True):
        left_col, right_col = st.columns([3.2, 1])
        left_col.markdown(f"### #{rank} {rec.title}")
        left_col.caption(f"{rec.company}  •  {rec.location}  •  {rec.level}")
        right_col.markdown(
            f'<div style="text-align:right; padding-top:0.35rem;">'
            f'<span class="{badge_class}">{rec.overall_score:.0f}% Match</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.progress(min(max(rec.overall_score / 100.0, 0.0), 1.0))

        st.markdown("**Matched Skills**")
        render_skill_pills(rec.matched_skills, variant="match", empty_text="No direct skill matches")

        st.markdown("**Missing Skills**")
        render_skill_pills(
            rec.missing_skills,
            variant="miss",
            empty_text="All listed job skills matched!",
        )

        with st.expander("View score breakdown & job description"):
            m1, m2 = st.columns(2)
            m1.metric("TF-IDF Similarity", f"{rec.tfidf_score:.1f}%")
            m2.metric("Skill Coverage", f"{rec.skill_score:.1f}%")
            st.write(rec.description)
