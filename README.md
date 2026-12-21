# ATS Resume Matcher

An AI-powered Applicant Tracking System (ATS) built with Flask that evaluates resumes against job descriptions using hybrid **Semantic + TF-IDF** scoring, skill-gap analysis, batch ranking, and CSV report export.

## ✨ Key Features

🧠 **Hybrid Scoring** | 🎯 **Skill Gap Analysis** | 📄 **Batch Ranking** | 📝 **Flexible JD Input** | 📥 **CSV Export**

- **Hybrid ATS Score (60% Semantic + 40% TF-IDF):** Combines Google Gemini embeddings (`gemini-embedding-001`) for contextual meaning with TF-IDF cosine similarity for exact keyword matching.
- **Graceful Fallback:** Automatically falls back to TF-IDF scoring if `GEMINI_API_KEY` is not configured.
- **Skill Gap Analysis:** Extracts required technical skills from the job description and highlights **Matched** vs. **Missing** skills for each candidate.
- **Batch Resume Processing:** Upload multiple PDF resumes at once and rank candidates from highest to lowest match score.
- **Flexible Job Description Input:** Paste job description text directly or upload a JD PDF.
- **CSV Report Export:** Download a ranked summary (`ats_ranking.csv`) with scores and matched/missing keywords.

## 🏗️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Backend** | Python, Flask 3.0.3, Gunicorn |
| **NLP & ML** | Scikit-learn (TF-IDF, Cosine Similarity), NLTK (Tokenization, Stopwords, Lemmatization) |
| **Semantic Embeddings** | Google Gemini API (`gemini-embedding-001`) via `requests` |
| **PDF Parsing** | PyPDF2 3.0.1 |
| **Frontend** | HTML5, CSS3, Jinja2, JavaScript |
| **Port** | 5000 |

## 🚀 Quick Start

### Prerequisites

    Python 3.10+ | pip | Gemini API Key (optional, for semantic scoring)

### Setup

    # 1. Clone & navigate
    git clone <repo-url>
    cd ATS-Python

    # 2. Install dependencies
    python -m pip install -r requirements.txt

    # 3. Download NLTK data (one-time setup)
    python -m nltk.downloader punkt punkt_tab stopwords wordnet

    # 4. Set Gemini API key (PowerShell)
    $env:GEMINI_API_KEY="your_gemini_api_key"

    # 5. Run the app
    python app.py

    # 6. Open browser
    http://localhost:5000

## 📡 Routes

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Render the resume & JD upload form |
| `/` | POST | Parse PDFs, compute hybrid/semantic/TF-IDF scores & skill gaps, return ranked results |
| `/export-csv` | GET | Download the latest ranked results as `ats_ranking.csv` |

## 📊 How Scoring Works

1. **Text Extraction & Cleaning:** Extracts text from uploaded PDFs using `PyPDF2`, then lowercases, tokenizes, removes stopwords/punctuation, and lemmatizes using `NLTK` for TF-IDF.
2. **TF-IDF Score (40%):** Measures exact keyword overlap between the cleaned resume and job description.
3. **Semantic Score (60%):** Sends raw text to Gemini's `gemini-embedding-001` model to generate dense embeddings and computes cosine similarity—capturing synonyms and related experience (e.g., *"ML"* ↔ *"Machine Learning"*).
4. **Skill Gap Analysis:** Compares JD requirements against `SKILLS_DB` to list matched and missing skills per candidate.

## 📂 Project Structure

    ATS-Python/
    ├── templates/
    │   └── home.html         (Upload form, ranked results UI, auto-fade script)
    ├── app.py                (Flask routes, PDF extraction, scoring & CSV export)
    ├── requirements.txt      (Python dependencies)
    ├── .gitignore
    └── README.md

## 🎯 Workflow

Paste JD (or upload JD PDF) → Upload 1 or more Resume PDFs → **Check Match** → View Ranked Scores & Skill Gaps → **Download CSV Report**