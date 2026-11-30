"""Text cleaning constants and skill extraction utilities."""

import re

# Common English grammar words that add noise to TF-IDF word matching
STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "is", "it", "its", "of", "on", "or", "our",
        "that", "the", "their", "this", "to", "using", "we", "will", "with",
        "you", "your",
    }
)

# Curated catalog of recognizable technical and workplace skills (all lowercase)
DEFAULT_SKILLS: tuple[str, ...] = (
    "python", "java", "c++", "c#", "javascript", "typescript", "sql",
    "html", "css", "react", "node.js", "fastapi", "flask", "django",
    "streamlit", "numpy", "pandas", "scikit-learn", "pytorch", "tensorflow",
    "machine learning", "deep learning", "nlp", "data analysis",
    "data visualization", "data pipelines", "power bi", "tableau", "excel",
    "postgresql", "mysql", "mongodb", "rest api", "git", "github", "docker",
    "kubernetes", "aws", "azure", "gcp", "linux", "ci/cd", "figma", "ui/ux",
    "agile",
)

# Map common spelling variations to a single standard skill name
SKILL_ALIASES: dict[str, str] = {
    "rest apis": "rest api",
    "reactjs": "react",
    "postgres": "postgresql",
    "tf": "tensorflow",
    "ml": "machine learning",
}


def _contains_term(normalized_text: str, term: str) -> bool:
    """Check whether a skill or alias appears as a standalone token or phrase."""
    pattern = rf"(?<![a-z0-9+#]){re.escape(term)}(?![a-z0-9+#])"
    return re.search(pattern, normalized_text) is not None


def extract_skills(
    text: str,
    skill_catalog: tuple[str, ...] = DEFAULT_SKILLS,
) -> set[str]:
    """Find all matching skills from the catalog inside raw text."""
    normalized_text = text.lower()
    found_skills: set[str] = set()

    for skill in skill_catalog:
        if _contains_term(normalized_text, skill):
            found_skills.add(skill)

    for alias, canonical in SKILL_ALIASES.items():
        if _contains_term(normalized_text, alias):
            found_skills.add(canonical)

    return found_skills


def compare_skills(
    resume_text: str,
    job_text: str,
    skill_catalog: tuple[str, ...] = DEFAULT_SKILLS,
) -> dict[str, object]:
    """Compare resume skills against job requirements and compute coverage."""
    resume_skills = extract_skills(resume_text, skill_catalog)
    job_skills = extract_skills(job_text, skill_catalog)

    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    match_percent = (len(matched) / len(job_skills) * 100.0) if job_skills else 0.0

    return {
        "resume_skills": sorted(resume_skills),
        "job_skills": sorted(job_skills),
        "matched": matched,
        "missing": missing,
        "match_percent": match_percent,
    }
