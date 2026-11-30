"""TF-IDF and Cosine Similarity engine built with Python and NumPy."""

import re
import numpy as np

from src.skills import STOP_WORDS


def tokenize(text: str) -> list[str]:
    """Convert text to lowercase alphanumeric tokens without stop words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOP_WORDS]


def build_vocabulary(tokenized_docs: list[list[str]]) -> list[str]:
    """Create a sorted list of unique words across all documents."""
    unique_words = set()
    for tokens in tokenized_docs:
        unique_words.update(tokens)
    return sorted(unique_words)


def compute_tf(tokens: list[str], vocab: list[str]) -> np.ndarray:
    """Compute normalized Term Frequency vector for a single document."""
    tf_vector = np.zeros(len(vocab), dtype=float)
    total_tokens = len(tokens)
    if total_tokens == 0:
        return tf_vector

    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1

    for idx, word in enumerate(vocab):
        tf_vector[idx] = counts.get(word, 0) / total_tokens
    return tf_vector


def compute_idf(tokenized_docs: list[list[str]], vocab: list[str]) -> np.ndarray:
    """Compute smoothed Inverse Document Frequency vector across documents."""
    num_docs = len(tokenized_docs)
    doc_sets = [set(tokens) for tokens in tokenized_docs]
    idf_vector = np.zeros(len(vocab), dtype=float)

    for idx, word in enumerate(vocab):
        doc_freq = sum(1 for doc_set in doc_sets if word in doc_set)
        idf_vector[idx] = np.log((1 + num_docs) / (1 + doc_freq)) + 1.0
    return idf_vector


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Measure cosine similarity (0.0 to 1.0) between two vectors."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def score_resume_against_jobs(
    resume_text: str,
    job_descriptions: list[str],
) -> list[float]:
    """Return TF-IDF cosine similarity scores (0.0 to 1.0) for each job."""
    if not job_descriptions:
        return []

    all_docs = [resume_text] + job_descriptions
    tokenized_docs = [tokenize(doc) for doc in all_docs]
    vocab = build_vocabulary(tokenized_docs)
    if not vocab:
        return [0.0] * len(job_descriptions)

    idf = compute_idf(tokenized_docs, vocab)
    tfidf_vectors = [compute_tf(tokens, vocab) * idf for tokens in tokenized_docs]

    resume_vec = tfidf_vectors[0]
    job_vecs = tfidf_vectors[1:]
    return [cosine_similarity(resume_vec, job_vec) for job_vec in job_vecs]
