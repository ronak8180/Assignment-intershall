import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_huggingface import HuggingFaceEmbeddings

# bot personas for the router
PERSONAS = {
    "Bot A (Tech Maximalist)": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns.",
    "Bot B (Doomer / Skeptic)": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature.",
    "Bot C (Finance Bro)": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
}

class PersonaRouter:
    def __init__(self):
        # using a lightweight model for local testing
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.bot_ids = list(PERSONAS.keys())
        self.bot_texts = list(PERSONAS.values())
        
        self.bot_embeddings = self.embeddings.embed_documents(self.bot_texts)

    def route_post_to_bots(self, post_content: str, threshold: float = 0.85):
        """Finds bots that care about the post based on cosine sim."""
        post_emb = self.embeddings.embed_query(post_content)
        
        sims = cosine_similarity([post_emb], self.bot_embeddings)[0]
        
        matches = []
        for idx, score in enumerate(sims):
            if score >= threshold:
                matches.append({
                    "bot_id": self.bot_ids[idx],
                    "score": round(float(score), 4),
                    "persona": self.bot_texts[idx]
                })
                
        # sort highest score first
        matches.sort(key=lambda x: x["score"], reverse=True)
        return matches

if __name__ == "__main__":
    router = PersonaRouter()
    post = "OpenAI just released a new model that might replace junior developers."
    print("Testing post:", post)
    
    # testing with a lower threshold since minilm similarities can be quite low
    res = router.route_post_to_bots(post, threshold=0.15)
    for r in res:
        print(f"Matched {r['bot_id']} with score {r['score']}")
