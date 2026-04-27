# Semantic Text Matcher

An NLP-powered semantic search engine utilizing **Sentence-BERT (SBERT)** and cosine similarity to match queries against a corpus of text based on contextual meaning, rather than simple keyword overlap.

## Objective
Traditional text matching relies heavily on exact keyword hits, which fails to capture context or synonyms. This pipeline utilizes state-of-the-art transformer models to convert natural language into dense vector embeddings. By calculating the Euclidean/Cosine distance between these vectors, the system can accurately determine the semantic relevance between a target query (e.g., a job description) and a dataset (e.g., a pool of resumes).

## Technical Architecture
* **Language/Framework:** Python 3
* **Transformer Model:** `all-MiniLM-L6-v2` (via Hugging Face `sentence-transformers`)
* **Vector Math:** Scikit-Learn (Cosine Similarity) & NumPy

## Installation & Setup

1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`

## Usage

Run the core script to see the semantic engine evaluate a sample job query against a mock database of candidate profiles:

```bash
python semantic_matcher.py