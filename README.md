# AI-Powered Assistant for Evaluating Subjective Answers

An automated short-answer evaluation system built with **Natural Language Processing (NLP)** that compares student responses against reference answers and generates objective scores using a hybrid **BERT + TF-IDF + Keyword** pipeline.

---

## Overview

Evaluating descriptive/subjective short answers manually is time-consuming and prone to inconsistency. This project provides a scalable, automated grading pipeline designed for two-line descriptive answers. It combines deep semantic understanding (via BERT sentence embeddings) with lexical overlap (TF-IDF) and domain keyword coverage to produce fair, explainable marks.

### Key Highlights
- **Hybrid Scoring Mechanism (`ai_answer_evaluator.py`):**
  - **Semantic Similarity (60%):** Uses `all-MiniLM-L6-v2` (`sentence-transformers`) and cosine similarity to capture meaning even when students paraphrase.
  - **TF-IDF Similarity (15%):** Measures weighted lexical overlap between student and reference answers.
  - **Keyword Matching (25%):** Checks coverage of important non-stopword terms from the reference answer.
- **Dedicated BERT Module (`bert_answer_evaluator.py`):** Implements a standalone PyTorch + Hugging Face `transformers` pipeline (`sentence-transformers/bert-base-nli-mean-tokens`) with mean-pooling and attention-mask handling.
- **Scalable Batch Processing:** Supports CSV input/output (`student_id, question_id, student_answer, reference_answer, max_marks`) and batch encoding for evaluating large classes efficiently.
- **Sample Dataset / Config (`AnswerEvaluator.json`):** Included project JSON configuration/data.

---

## Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3 |
| **NLP & Deep Learning** | `sentence-transformers`, Hugging Face `transformers`, PyTorch (`torch`) |
| **Machine Learning** | `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`) |
| **Data Processing** | `pandas`, `numpy` |

---

## Installation & Usage

### 1. Install Dependencies
```bash
pip install sentence-transformers scikit-learn pandas numpy torch transformers
```

### 2. Run the Hybrid Evaluator
```bash
# Run built-in demo
python3 ai_answer_evaluator.py --demo

# Evaluate a CSV file of student answers
python3 ai_answer_evaluator.py --csv answers.csv --out results.csv
```

### 3. Run the Standalone BERT Evaluator
```bash
# Run built-in demo
python3 bert_answer_evaluator.py --demo

# Evaluate a CSV file
python3 bert_answer_evaluator.py --csv answers.csv --out results.csv
```

### Expected CSV Format
```csv
student_id,question_id,student_answer,reference_answer,max_marks
S001,Q1,"Photosynthesis converts light energy into chemical energy.","Plants use sunlight to convert CO2 and water into glucose and oxygen.",5
```

---

## Author

**Devadath SB**  
B.Tech. Electronics & Communication Engineering  
Email: devadathsb5663@gmail.com | GitHub: [@Devdeth5663](https://github.com/Devdeth5663)
