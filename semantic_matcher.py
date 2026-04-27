import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SemanticMatcher:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initializes the Semantic Matcher with a pre-trained Sentence-BERT model.
        'all-MiniLM-L6-v2' is chosen for a great balance of speed and performance.
        """
        print(f"Loading NLP Model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Model loaded successfully.\n")

    def encode_texts(self, texts):
        """Converts a list of strings into dense vector embeddings."""
        return self.model.encode(texts)

    def find_best_matches(self, query, corpus, top_k=3):
        """
        Finds the best semantic matches for a query against a corpus of text.
        Returns a sorted list of tuples: (score, text)
        """
        # Encode the query and the corpus
        query_embedding = self.encode_texts([query])
        corpus_embeddings = self.encode_texts(corpus)

        # Calculate cosine similarities (returns a 2D array, we grab the first row)
        similarities = cosine_similarity(query_embedding, corpus_embeddings)[0]

        # Pair scores with the corpus texts and sort them descending
        scored_results = list(zip(similarities, corpus))
        scored_results.sort(key=lambda x: x[0], reverse=True)

        return scored_results[:top_k]

if __name__ == "__main__":
    # --- USAGE EXAMPLE ---
    matcher = SemanticMatcher()

    # The target we are looking for (e.g., a job requirement)
    target_query = "Looking for a frontend developer skilled in React and modern CSS."

    # The data we are searching through (e.g., candidate profiles or resume bullets)
    candidate_pool = [
        "I build scalable backend APIs using Python, Django, and PostgreSQL.",
        "Experienced web developer specializing in React.js, Next.js, and Tailwind CSS.",
        "Data scientist with a focus on machine learning, NLP, and computer vision.",
        "UI/UX designer who creates wireframes using Figma and Adobe XD.",
        "Full-stack engineer proficient in Vue.js and Node.js for scalable web apps."
    ]

    print(f"QUERY: '{target_query}'\n")
    print("Top Matches:")
    print("-" * 50)
    
    results = matcher.find_best_matches(target_query, candidate_pool, top_k=3)
    
    for rank, (score, text) in enumerate(results, 1):
        # Convert the float score to a clean percentage
        match_percentage = round(score * 100, 2)
        print(f"{rank}. [Match: {match_percentage}%] - {text}")