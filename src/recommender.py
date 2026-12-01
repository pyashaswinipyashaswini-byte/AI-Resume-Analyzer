"""Job loading and combined TF-IDF + Skill recommendation engine."""

import json
from dataclasses import dataclass
from pathlib import Path

from src.similarity import score_resume_against_jobs
from src.skills import compare_skills

DEFAULT_JOBS_PATH = Path("data/jobs.json")


@dataclass
class JobRecommendation:
    """Structured recommendation result for a single job posting."""

    job_id: str
    title: str
    company: str
    location: str
    level: str
    description: str
    tfidf_score: float
    skill_score: float
    overall_score: float
    matched_skills: list[str]
    missing_skills: list[str]


def load_jobs(jobs_path: str | Path = DEFAULT_JOBS_PATH) -> list[dict[str, str]]:
    """Load job postings from a JSON file into a list of dictionaries."""
    path = Path(jobs_path)
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Jobs JSON file must contain a list of job objects.")
    return data


def recommend_jobs(
    resume_text: str,
    jobs: list[dict[str, str]],
    top_n: int | None = None,
    tfidf_weight: float = 0.6,
    skill_weight: float = 0.4,
) -> list[JobRecommendation]:
    """Rank job postings by combining TF-IDF similarity and skill overlap."""
    if not jobs or not resume_text.strip():
        return []

    job_texts = [f"{job['title']} {job['description']}" for job in jobs]
    tfidf_scores = score_resume_against_jobs(resume_text, job_texts)

    recommendations: list[JobRecommendation] = []
    for job, job_text, tfidf_raw in zip(jobs, job_texts, tfidf_scores):
        skill_report = compare_skills(resume_text, job_text)
        tfidf_pct = tfidf_raw * 100.0
        skill_pct = float(skill_report["match_percent"])

        if skill_report["job_skills"]:
            overall_pct = (tfidf_weight * tfidf_pct) + (skill_weight * skill_pct)
        else:
            overall_pct = tfidf_pct

        recommendations.append(
            JobRecommendation(
                job_id=job.get("id", ""),
                title=job["title"],
                company=job.get("company", "Unknown"),
                location=job.get("location", "Unspecified"),
                level=job.get("level", "Unspecified"),
                description=job["description"],
                tfidf_score=tfidf_pct,
                skill_score=skill_pct,
                overall_score=overall_pct,
                matched_skills=list(skill_report["matched"]),
                missing_skills=list(skill_report["missing"]),
            )
        )

    recommendations.sort(key=lambda rec: rec.overall_score, reverse=True)
    return recommendations[:top_n] if top_n is not None else recommendations
