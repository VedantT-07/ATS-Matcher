from flask import *
from PyPDF2 import PdfReader

from nltk import word_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import os
import requests
import csv
import io

wnl = WordNetLemmatizer()
tv = TfidfVectorizer()
GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
LAST_RESULTS = []

def cleaner(text):
    text = text.lower()
    text = word_tokenize(text)
    text = [x for x in text if x not in stopwords.words("english")]
    text = [x for x in text if x not in punctuation]
    text = [wnl.lemmatize(x) for x in text]
    text = " ".join(text)
    return text

def extractPDF(pdf):
    text = ""
    reader = PdfReader(pdf)
    for page in reader.pages:
        text = text + page.extract_text()
    return text

SKILLS_DB = {
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "sql", "nosql", "mongodb", "postgresql", "mysql", "redis",
    "html", "css", "react", "angular", "vue", "node", "express", "flask", "django", "fastapi",
    "machine learning", "ml", "deep learning", "nlp", "nlu", "ai", "computer vision",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "spacy", "nltk",
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "ci/cd", "linux",
    "rest api", "restful", "graphql", "microservices", "agile", "scrum"
}

def analyze_keywords(clean_resume, clean_jd):
    jd_lower = clean_jd.lower()
    resume_lower = clean_resume.lower()

    jd_skills = [skill for skill in SKILLS_DB if skill in jd_lower]

    matched = sorted([s for s in jd_skills if s in resume_lower])
    missing = sorted([s for s in jd_skills if s not in resume_lower])

    return matched, missing

def get_embedding(text):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    resp = requests.post(
        f"{GEMINI_EMBED_URL}?key={api_key}",
        json={"content": {"parts": [{"text": text[:2000]}]}},
        timeout=15,
    )
    if resp.status_code == 200:
        return resp.json()["embedding"]["values"]
    print("Gemini error:", resp.status_code, resp.text[:200])
    return None

def score_resume(resume_text, jd_text):
    clean_resume = cleaner(resume_text)
    clean_jd = cleaner(jd_text)

    vectors = tv.fit_transform([clean_resume, clean_jd])

    vector1 = vectors[0]
    vector2 = vectors[1]

    cs = float(cosine_similarity(vector1, vector2)[0][0])

    emb1 = get_embedding(resume_text)
    emb2 = get_embedding(jd_text)

    if emb1 is not None and emb2 is not None:
        semantic_score = float(cosine_similarity([emb1], [emb2])[0][0])
        hybrid_score = (0.6 * semantic_score) + (0.4 * cs)
    else:
        semantic_score = 0.0
        hybrid_score = cs
        
    matched, missing = analyze_keywords(clean_resume, clean_jd)

    return {
        "hybrid_score": round(hybrid_score * 100, 2),
        "semantic_score": round(semantic_score * 100, 2),
        "tfidf_score": round(cs * 100, 2),
        "matched": matched,
        "missing": missing,
    }

app = Flask(__name__)

@app.route("/", methods=["POST","GET"])
def home():
    global LAST_RESULTS
    if request.method == "POST":
        resume_files = request.files.getlist("resume_pdfs")
        jd_text = request.form.get("jd_text", "").strip()
        jd_pdf = request.files.get("jd_pdf")

        if not jd_text and jd_pdf and jd_pdf.filename:
            jd_text = extractPDF(jd_pdf)

        if not jd_text or not resume_files:
            return render_template("home.html", error="Please provide a Job Description and at least one Resume")

        results = []
        for pdf in resume_files:
            if not pdf.filename:
                continue
            resume_text = extractPDF(pdf)
            scores = score_resume(resume_text, jd_text)
            scores["filename"] = pdf.filename
            results.append(scores)

        results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        LAST_RESULTS = results

        return render_template("home.html", results=results)

    else:
        return render_template("home.html")

@app.route("/export-csv")
def export_csv():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Rank", "Filename", "Hybrid Score (%)", "Semantic Score (%)", "TF-IDF Score (%)", "Matched Keywords", "Missing Keywords"])

    for idx , r in enumerate(LAST_RESULTS, start=1):
        writer.writerow([
            idx,
            r["filename"],
            f"{r['hybrid_score']:.2f}",
            f"{r['semantic_score']:.2f}",
            f"{r['tfidf_score']:.2f}",
            ", ".join(r["matched"]),
            ", ".join(r["missing"]),
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=ats_ranking.csv"},
    )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)