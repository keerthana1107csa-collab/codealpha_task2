
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
import re

app = Flask(__name__)
CORS(app)

stemmer = PorterStemmer()

# FAQ dataset
faqs = [
    {
        "question": "What is Python?",
        "answer": "Python is a popular programming language."
    },
    {
        "question": "What is AI?",
        "answer": "AI means Artificial Intelligence."
    },
    {
        "question": "What is Machine Learning?",
        "answer": "Machine Learning allows computers to learn from data."
    },
    {
        "question": "What is NLP?",
        "answer": "NLP helps computers understand human language."
    },
    {
        "question": "What is Deep Learning?",
        "answer": "Deep Learning uses neural networks to learn patterns."
    },
    {
        "question": "What is Computer Vision?",
        "answer": "Computer Vision helps computers understand images and videos."
    }
]

# Text preprocessing
def preprocess(text):
    words = wordpunct_tokenize(text.lower())

    words = [
        stemmer.stem(word)
        for word in words
        if re.match(r"^[a-z]+$", word)
    ]

    return " ".join(words)


questions = [faq["question"] for faq in faqs]

# TF-IDF
vectorizer = TfidfVectorizer(
    preprocessor=preprocess,
    tokenizer=str.split,
    token_pattern=None
)

faq_vectors = vectorizer.fit_transform(questions)


# Chatbot answer function
def get_answer(user_question):

    text = re.sub(
        r"[^\w\s]",
        "",
        user_question.lower()
    ).strip()

    greetings = ["hi", "hello", "hey"]

    if text in greetings:
        return "Hello! Welcome to AI FAQ Chatbot. How can I help you?"

    if text in ["bye", "goodbye"]:
        return "Goodbye! Have a nice day."

    if text in ["thanks", "thank you"]:
        return "You're welcome!"

    user_vector = vectorizer.transform([user_question])

    scores = cosine_similarity(
        user_vector,
        faq_vectors
    )[0]

    best_match = scores.argmax()

    if scores[best_match] < 0.15:
        return "Sorry! I don't know the answer."

    return faqs[best_match]["answer"]


@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json()
    question = data.get("message", "")

    answer = get_answer(question)

    return jsonify({"answer": answer})


@app.route("/")
def home():
    return "AI FAQ Chatbot Python Server is Running!"


if __name__ == "__main__":
    app.run(debug=True, port=5000)
    