# import json
# import os
# from sentence_transformers import SentenceTransformer
# from sklearn.metrics.pairwise import cosine_similarity
# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch

# DOCS_PATH = "data/corpus/docs.jsonl"
# QUESTIONS_PATH = "data/corpus/questions.json"
# OUTPUT_PATH = "submissions/rag_answers.json"
# embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# llm_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
# tokenizer = AutoTokenizer.from_pretrained(llm_name)
# model = AutoModelForCausalLM.from_pretrained(llm_name)

# def load_docs():
#     docs = []
#     with open(DOCS_PATH, "r", encoding="utf-8") as f:
#         for line in f:
#             docs.append(json.loads(line))
#     return docs

# def load_questions():
#     with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
#         return json.load(f)

# def build_index(docs):
#     corpus = [doc["text"] for doc in docs]
#     embeddings = embedder.encode(corpus, convert_to_tensor=True)
#     return embeddings, corpus

# def retrieve_passages(question, corpus_embeddings, corpus, top_k=3):
#     q_emb = embedder.encode([question], convert_to_tensor=True)
#     sims = cosine_similarity(q_emb.cpu().numpy(), corpus_embeddings.cpu().numpy())[0]
#     top_idx = sims.argsort()[-top_k:][::-1]
#     return [corpus[i] for i in top_idx]

# def generate_answer(question, passages):
#     context = "\n".join(passages)
#     prompt = f"Answer the question using only the context below. Be concise and factual.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
#     inputs = tokenizer(prompt, return_tensors="pt")
#     with torch.no_grad():
#         outputs = model.generate(**inputs, max_new_tokens=50)
#     answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     if "Answer:" in answer:
#         answer = answer.split("Answer:")[-1].strip()
#     return answer

# def main():
#     docs = load_docs()
#     questions = load_questions()
#     corpus_embeddings, corpus = build_index(docs)

#     answers = {}
#     for q in questions:
#         qid = q["id"]
#         question_text = q["question"]
#         passages = retrieve_passages(question_text, corpus_embeddings, corpus)
#         answers[qid] = generate_answer(question_text, passages)

#     os.makedirs("submissions", exist_ok=True)
#     with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
#         json.dump(answers, f, indent=2)

# if __name__ == "__main__":
#     main()


import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_PATH = "data/corpus/docs.jsonl"
QUESTIONS_PATH = "data/corpus/questions.json"
OUTPUT_PATH = "submissions/rag_answers.json"

def load_docs():
    docs = []
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    return docs

def load_questions():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def build_index(docs):
    corpus = [doc["text"] for doc in docs]
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(corpus)
    return vectorizer, X, corpus

def retrieve_answers(questions, vectorizer, X, corpus):
    answers = {}
    for q in questions:
        qid = q.get("id") or q.get("qid")  
        question_text = q.get("question") or q.get("text")
        if not qid or not question_text:
            continue
        q_vec = vectorizer.transform([question_text])
        sims = cosine_similarity(q_vec, X)[0]
        top_idx = sims.argmax()
        answers[qid] = corpus[top_idx].split(".")[0]  
    return answers


def main():
    docs = load_docs()
    questions = load_questions()
    vectorizer, X, corpus = build_index(docs)
    answers = retrieve_answers(questions, vectorizer, X, corpus)

    os.makedirs("submissions", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2)

if __name__ == "__main__":
    main()
