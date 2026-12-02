#!/usr/bin/env python3
"""
AI POWERED ASSISTANT FOR EVALUATING SUBJECTIVE ANSWERS  (BERT module)

Step 1 of the project: evaluate a short student answer against a reference
answer using BERT sentence embeddings + cosine similarity.

How it works
------------
1. Tokenize the answer with the BERT tokenizer
2. Pass tokens through the BERT encoder
3. Mean-pool the token vectors (using the attention mask) -> one sentence vector
4. Cosine similarity between student vector and reference vector
5. Rescale similarity to 0-1 and convert to marks

Install
-------
    pip install torch transformers pandas numpy

Usage
-----
    python3 bert_answer_evaluator.py --demo
    python3 bert_answer_evaluator.py --csv answers.csv --out results.csv

CSV columns: student_id, question_id, student_answer, reference_answer, max_marks
"""

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
# A BERT-base model fine-tuned on NLI for sentence similarity.
# (Plain 'bert-base-uncased' also works, but its raw cosine scores are
#  squeezed into a narrow high range and are less reliable.)
MODEL_NAME = "sentence-transformers/bert-base-nli-mean-tokens"

MAX_LENGTH = 64            # answers are about two lines, so short is enough
BATCH_SIZE = 16
DEFAULT_MAX_MARKS = 5

# Cosine similarity range used to scale into 0-1
SIM_LOW, SIM_HIGH = 0.30, 0.90

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# BERT ENCODER
# ----------------------------------------------------------------------------
class BertSentenceEncoder:
    def __init__(self, model_name=MODEL_NAME):
        print(f"Loading BERT model '{model_name}' on {DEVICE} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(DEVICE)
        self.model.eval()

    @staticmethod
    def mean_pool(token_embeddings, attention_mask):
        """Average token vectors, ignoring padding tokens."""
        mask = attention_mask.unsqueeze(-1).float()
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    @torch.no_grad()
    def encode(self, sentences):
        """Return L2-normalised sentence embeddings (n x 768)."""
        all_vecs = []
        for i in range(0, len(sentences), BATCH_SIZE):
            batch = [str(s) if str(s).strip() else "." for s in
                     sentences[i:i + BATCH_SIZE]]
            enc = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=MAX_LENGTH,
                                 return_tensors="pt").to(DEVICE)
            out = self.model(**enc)
            vecs = self.mean_pool(out.last_hidden_state, enc["attention_mask"])
            all_vecs.append(F.normalize(vecs, p=2, dim=1).cpu())
        return torch.cat(all_vecs, dim=0)


# ----------------------------------------------------------------------------
# EVALUATOR
# ----------------------------------------------------------------------------
class BertAnswerEvaluator:
    def __init__(self):
        self.encoder = BertSentenceEncoder()

    @staticmethod
    def feedback(score):
        if score >= 0.85:
            return "Excellent - answer matches the expected concept."
        if score >= 0.65:
            return "Good - main idea present, a few points missing."
        if score >= 0.40:
            return "Partial - some correct ideas but important points missing."
        return "Poor - answer does not match the expected concept."

    def evaluate_batch(self, answers, references, max_marks=None):
        n = len(answers)
        max_marks = max_marks or [DEFAULT_MAX_MARKS] * n

        a_vec = self.encoder.encode(answers)
        r_vec = self.encoder.encode(references)
        cosine = (a_vec * r_vec).sum(dim=1).numpy()        # similarity per pair

        scaled = np.clip((cosine - SIM_LOW) / (SIM_HIGH - SIM_LOW), 0, 1)

        results = []
        for i in range(n):
            if not str(answers[i]).strip():                 # blank answer
                results.append(dict(cosine=0.0, score=0.0, marks=0.0,
                                    feedback="No answer given."))
                continue
            score = float(scaled[i])
            marks = round(score * max_marks[i] * 2) / 2     # nearest 0.5
            results.append(dict(cosine=round(float(cosine[i]), 3),
                                score=round(score, 3), marks=marks,
                                feedback=self.feedback(score)))
        return results

    def evaluate_csv(self, path_in, path_out):
        df = pd.read_csv(path_in)
        if "max_marks" not in df.columns:
            df["max_marks"] = DEFAULT_MAX_MARKS
        res = self.evaluate_batch(df["student_answer"].fillna("").tolist(),
                                  df["reference_answer"].fillna("").tolist(),
                                  df["max_marks"].tolist())
        for key in ("cosine", "score", "marks", "feedback"):
            df[key] = [r[key] for r in res]
        df.to_csv(path_in if path_out is None else path_out, index=False)
        print(f"Evaluated {len(df)} answers -> {path_out}")
        return df


# ----------------------------------------------------------------------------
# DEMO
# ----------------------------------------------------------------------------
def demo():
    reference = ("Photosynthesis is the process by which green plants use "
                 "sunlight, water and carbon dioxide to make glucose and "
                 "release oxygen.")
    answers = [
        "Plants use sunlight, water and carbon dioxide to produce glucose "
        "and give out oxygen.",
        "It is how plants make their food using light.",
        "Photosynthesis is when animals breathe in oxygen.",
        "",
    ]
    ev = BertAnswerEvaluator()
    results = ev.evaluate_batch(answers, [reference] * len(answers),
                                [5] * len(answers))
    for ans, r in zip(answers, results):
        print("\nAnswer  :", ans or "(blank)")
        print(f"Cosine  : {r['cosine']}   Score: {r['score']}   "
              f"Marks: {r['marks']}/5")
        print("Feedback:", r["feedback"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="run sample demo")
    p.add_argument("--csv", help="input CSV with answers")
    p.add_argument("--out", default="results.csv", help="output CSV")
    args = p.parse_args()

    if args.csv:
        BertAnswerEvaluator().evaluate_csv(args.csv, args.out)
    else:
        demo()
