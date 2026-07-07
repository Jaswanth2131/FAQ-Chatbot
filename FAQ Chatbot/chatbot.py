import json
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words('english'))

def preprocess(text):
    """Lowercase, remove punctuation and stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return ' '.join(tokens)

def load_faqs(path='faqs.json'):
    with open(path, 'r') as f:
        return json.load(f)

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')  # fast, free, no API key

def build_vectorizer(faqs):
    questions = [faq['question'] for faq in faqs]
    vectors = model.encode(questions)
    return None, vectors  # vectorizer=None, not needed anymore

def get_best_answer(user_input, faqs, vectorizer, vectors, threshold=0.35):
    user_vec = model.encode([user_input])
    scores = cosine_similarity(user_vec, vectors).flatten()
    best_idx = scores.argmax()
    best_score = scores[best_idx]
    if best_score < threshold:
        return None, 0.0
    return faqs[best_idx]['answer'], round(float(best_score) * 100, 1)