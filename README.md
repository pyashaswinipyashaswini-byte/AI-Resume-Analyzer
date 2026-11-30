# AI-Powered Resume Analyzer & Job Recommendation System

A beginner-friendly, 100% local Python NLP web app built with **pypdf**, **NumPy** (TF-IDF & Cosine Similarity from scratch), **Skill Extraction**, and **Streamlit**.

## Features
- **PDF & Text Resume Input:** Upload a `.pdf` resume, paste text, or test immediately with the included sample resume (`data/sample_resume.pdf`).
- **Skill Extraction:** Detects technical skills and common aliases, highlighting matched and missing skills.
- **TF-IDF + Cosine Similarity Engine:** Ranks jobs from `data/jobs.json` using pure Python and NumPy without external APIs.
- **Custom Job Checker:** Paste any job description to get an instant match score and skill gap report.

## Project Structure
- `app.py` — Streamlit web dashboard
- `src/pdf_parser.py` — PDF text extraction using `pypdf`
- `src/similarity.py` — TF-IDF and Cosine Similarity implementation using `numpy`
- `src/skills.py` — Stop-word filtering and skill extraction
- `src/recommender.py` — Hybrid job ranking engine
- `data/jobs.json` — Sample job listings
- `data/sample_resume.pdf` — Sample resume PDF

## Run Locally
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Deploy with GitHub + Streamlit Community Cloud
1. Push this repository to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app** -> select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy!**
