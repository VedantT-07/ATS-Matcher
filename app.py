from flask import *
from PyPDF2 import PdfReader

from nltk import word_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

wnl = WordNetLemmatizer()
tv = TfidfVectorizer()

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

        msg = "Score is " + str(round(cs * 100, 2)) + "%"
        return render_template("home.html", msg=msg)

    else:
        return render_template("home.html")

if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)