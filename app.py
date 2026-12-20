from flask import *
from PyPDF2 import PdfReader

from nltk import word_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sentence_transformers import SentenceTransformer
wnl = WordNetLemmatizer()
tv = TfidfVectorizer()
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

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

app = Flask(__name__)

@app.route("/", methods=["POST","GET"])
def home():
    if request.method == "POST":
        resume_pdf = request.files["resume_pdf"]
        jd_pdf = request.files["jd_pdf"]

        resume_text = extractPDF(resume_pdf)
        jd_text = extractPDF(jd_pdf)

        clean_resume = cleaner(resume_text)
        clean_jd = cleaner(jd_text)

        vectors = tv.fit_transform([clean_resume, clean_jd])

        vector1 = vectors[0]
        vector2 = vectors[1]

        cs = cosine_similarity(vector1, vector2)[0][0]

        embeddings = sentence_model.encode([resume_text, jd_text])
        semantic_score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

        hybrid_score = (0.6 * semantic_score) + (0.4 * cs)  

        msg = (
            f"Hybrid Score: {hybrid_score * 100:.2f}% "
            f"(Semantic: {semantic_score * 100:.2f}%, "
            f"TF-IDF: {cs * 100:.2f}%)"
        )
        matched, missing = analyze_keywords(clean_resume, clean_jd)
        return render_template("home.html", msg=msg, matched=matched, missing=missing)

    else:
        return render_template("home.html")

if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)