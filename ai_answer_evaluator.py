#!/usr/bin/env python3
"""
AI POWERED ASSISTANT FOR EVALUATING SUBJECTIVE ANSWERS
Automatic short-answer (about two lines) evaluation using NLP.

What it does
------------
- Compares a student's answer with a reference answer
- Semantic similarity  : BERT sentence embeddings + cosine similarity
- Lexical similarity   : TF-IDF vectorization + cosine similarity
- Keyword matching     : coverage of important terms from the reference
- Hybrid scoring       : weighted mix of semantic + TF-IDF + keywords
- Scalable pipeline    : batch encoding, CSV in / CSV out, many students

Install
-------
    pip install sentence-transformers scikit-learn pandas numpy

Usage
-----
    python3 ai_answer_evaluator.py --demo
    python3 ai_answer_evaluator.py --csv answers.csv --out results.csv

CSV columns required:
    student_id, question_id, student_answer, reference_answer, max_marks
(max_marks is optional, default 5)
"""

import argparse
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
BERT_MODEL = "all-MiniLM-L6-v2"   # BERT-based sentence embedding model

# Hybrid weights (must add up to 1.0)
W_SEMANTIC = 0.60                 # meaning of the answer
W_TFIDF = 0.15                    # weighted word overlap
W_KEYWORD = 0.25                  # important terms present

# Semantic cosine is rarely near 0 or 1, so rescale into a 0-1 range
SEM_LOW, SEM_HIGH = 0.30, 0.85

DEFAULT_MAX_MARKS = 5
BATCH_SIZE = 32


# ----------------------------------------------------------------------------
# TEXT PRE-PROCESSING
# ----------------------------------------------------------------------------
def clean_text(text):
    """Lowercase, remove symbols and extra spaces."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def simple_stem(word):
    """Very light stemming so 'learning' matches 'learn', 'cells' matches 'cell'."""
    for suffix in ("ing", "edly", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokens(text):
    return [simple_stem(w) for w in clean_text(text).split()
            if w not in ENGLISH_STOP_WORDS and len(w) > 2]


# ----------------------------------------------------------------------------
# RESULT CONTAINER
# ----------------------------------------------------------------------------
@dataclass
class EvalResult:
    semantic: float
    tfidf: float
    keyword: float
    final_score: float            # 0 - 1
    marks: float
    feedback: str
    missing_keywords: list


# ----------------------------------------------------------------------------
# EVALUATOR
# ----------------------------------------------------------------------------
class AnswerEvaluator:
    def __init__(self, model_name=BERT_MODEL):
        print(f"Loading BERT model: {model_name} ...")
        self.model = SentenceTransformer(model_name)

    # ---- 1. semantic similarity (BERT embeddings) ------------------------
    def semantic_scores(self, answers, references):
        a_emb = self.model.encode(answers, batch_size=BATCH_SIZE,
                                  convert_to_numpy=True,
                                  normalize_embeddings=True)
        r_emb = self.model.encode(references, batch_size=BATCH_SIZE,
                                  convert_to_numpy=True,
                                  normalize_embeddings=True)
        cos = np.sum(a_emb * r_emb, axis=1)          # row-wise cosine
        scaled = (cos - SEM_LOW) / (SEM_HIGH - SEM_LOW)
        return np.clip(scaled, 0.0, 1.0)

    # ---- 2. TF-IDF + cosine similarity -----------------------------------
    @staticmethod
    def tfidf_score(answer, reference):
        a, r = clean_text(answer), clean_text(reference)
        if not a or not r:
            return 0.0
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        try:
            m = vec.fit_transform([r, a])
        except ValueError:                   # only stop words, empty vocab
            return 0.0
        return float(cosine_similarity(m[0], m[1])[0][0])

    # ---- 3. keyword matching ---------------------------------------------
    @staticmethod
    def keyword_score(answer, reference, top_k=8):
        ref_tokens = tokens(reference)
        if not ref_tokens:
            return 1.0, []
        # rank reference words by TF-IDF weight, keep the top ones as keywords
        vec = TfidfVectorizer(tokenizer=tokens, lowercase=False,
                              token_pattern=None)
        try:
            m = vec.fit_transform([reference])
        except ValueError:
            return 1.0, []
        weights = m.toarray()[0]
        vocab = np.array(vec.get_feature_names_out())
        keywords = list(vocab[np.argsort(weights)[::-1][:top_k]])

        ans_tokens = set(tokens(answer))
        found = [k for k in keywords if k in ans_tokens]
        missing = [k for k in keywords if k not in ans_tokens]
        return len(found) / len(keywords), missing

    # ---- 4. hybrid score -> marks ----------------------------------------
    @staticmethod
    def make_feedback(final):
        if final >= 0.85:
            return "Excellent - answer matches the expected concept."
        if final >= 0.65:
            return "Good - main idea present, a few points missing."
        if final >= 0.40:
            return "Partial - some correct ideas but important points missing."
        return "Poor - answer does not match the expected concept."

    def evaluate_batch(self, answers, references, max_marks=None):
        n = len(answers)
        max_marks = max_marks or [DEFAULT_MAX_MARKS] * n

        sem = self.semantic_scores(answers, references)   # one batched pass
        results = []
        for i in range(n):
            if not clean_text(answers[i]):                # blank answer
                results.append(EvalResult(0, 0, 0, 0, 0,
                                          "No answer given.", []))
                continue
            tf = self.tfidf_score(answers[i], references[i])
            kw, missing = self.keyword_score(answers[i], references[i])

            final = W_SEMANTIC * sem[i] + W_TFIDF * tf + W_KEYWORD * kw
            final = float(np.clip(final, 0, 1))
            marks = round(final * max_marks[i] * 2) / 2   # nearest 0.5 mark
            results.append(EvalResult(round(float(sem[i]), 3), round(tf, 3),
                                      round(kw, 3), round(final, 3), marks,
                                      self.make_feedback(final), missing))
        return results

    def evaluate(self, answer, reference, max_marks=DEFAULT_MAX_MARKS):
        return self.evaluate_batch([answer], [reference], [max_marks])[0]

    # ---- CSV pipeline (scalable) -----------------------------------------
    def evaluate_csv(self, path_in, path_out):
        df = pd.read_csv(path_in)
        if "max_marks" not in df.columns:
            df["max_marks"] = DEFAULT_MAX_MARKS
        res = self.evaluate_batch(df["student_answer"].fillna("").tolist(),
                                  df["reference_answer"].fillna("").tolist(),
                                  df["max_marks"].tolist())
        df["semantic"] = [r.semantic for r in res]
        df["tfidf"] = [r.tfidf for r in res]
        df["keyword"] = [r.keyword for r in res]
        df["final_score"] = [r.final_score for r in res]
        df["marks_awarded"] = [r.marks for r in res]
        df["feedback"] = [r.feedback for r in res]
        df["missing_keywords"] = [", ".join(r.missing_keywords) for r in res]
        df.to_csv(path_out, index=False)
        print(f"Evaluated {len(df)} answers -> {path_out}")
        return df


# ----------------------------------------------------------------------------
# DEMO
# ----------------------------------------------------------------------------
def demo():
    reference = ("Photosynthesis is the process by which green plants use "
                 "sunlight, water and carbon dioxide to make glucose and "
                 "release oxygen.")
    student_answers = [
        "Plants use sunlight, water and carbon dioxide to produce glucose "
        "and give out oxygen.",                                    # good
        "It is how plants make their food using light.",           # partial
        "Photosynthesis is when animals breathe in oxygen.",       # wrong
        "",                                                        # blank
    ]
    ev = AnswerEvaluator()
    results = ev.evaluate_batch(student_answers, [reference] * 4,
                                [5] * 4)
    for ans, r in zip(student_answers, results):
        print("\nAnswer  :", ans or "(blank)")
        print(f"Semantic: {r.semantic}  TF-IDF: {r.tfidf}  "
              f"Keyword: {r.keyword}")
        print(f"Final   : {r.final_score}  ->  {r.marks}/5")
        print("Feedback:", r.feedback)
        if r.missing_keywords:
            print("Missing :", ", ".join(r.missing_keywords))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="run sample demo")
    p.add_argument("--csv", help="input CSV with answers")
    p.add_argument("--out", default="results.csv", help="output CSV")
    args = p.parse_args()

    if args.csv:
        AnswerEvaluator().evaluate_csv(args.csv, args.out)
    else:
        demo()
