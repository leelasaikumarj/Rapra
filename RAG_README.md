# RAG Mini-System

## Retrieval Choice
I used **TF-IDF (scikit-learn)** for retrieval because:
- It is lightweight and CPU-friendly.
- Works well on small corpora.
- Requires no GPU or external API keys.

## Model Choice
No large language model (LLM) is used here.  
Instead, the system extracts the **first sentence** from the most relevant document (highest cosine similarity).  
This keeps the approach simple and avoids hallucinations.

## Anti-Hallucination
- Answers are always grounded in the retrieved documents.
- Only the top result’s text is returned (not free-form generation).
- The system avoids fabricating answers when no match exists.

## Small Experiment
I tested different chunk retrieval:
- **Top-1 vs Top-3**:  
  - Top-1 gave short, precise answers.  
  - Top-3 sometimes included more context but could introduce noise.  
So I kept **Top-1** for clarity.

## Failure Case
When a question requires combining facts across multiple documents, the system fails because it only returns from one top document.  
**Next Step:** Extend the pipeline to combine top-3 results and rank sentences.
