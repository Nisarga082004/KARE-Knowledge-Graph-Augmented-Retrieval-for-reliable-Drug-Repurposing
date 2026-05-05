from neo4j import GraphDatabase
import faiss
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import os


# ---------- Neo4j connection ----------
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "Ruby@123"

driver = None
try:
    driver = GraphDatabase.driver(
        NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
    )
    print("✅ Neo4j connected")
except Exception as e:
    print(f"⚠️ Neo4j connection failed: {e}")

# ---------- Paths FIX (IMPORTANT) ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

index = None
df = None
texts = None

try:
    index = faiss.read_index(os.path.join(BASE_DIR, "../rag/literature.index"))
    df = pd.read_csv(os.path.join(BASE_DIR, "../data/literature/papers.csv"))
    texts = df["text"].tolist()
    print("✅ FAISS index loaded")
except Exception as e:
    print(f"⚠️ FAISS/CSV loading failed: {e}")

# ---------- Embeddings ----------
model = None
try:
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("✅ SentenceTransformer loaded")
except Exception as e:
    print(f"⚠️ SentenceTransformer loading failed: {e}")

# ---------- LLM Pipeline ----------
llm = None
try:
    llm = pipeline("text-generation", model="gpt2")
    print("✅ LLM pipeline loaded")
except Exception as e:
    print(f"⚠️ LLM pipeline loading failed: {e}")

# ---------- KG Query ----------
def query_kg(drug_name):
    query = """
    MATCH (d:Drug)-[:TARGETS]->(g:Gene)-[:ASSOCIATED_WITH]->(ds:Disease)
    WHERE d.name = $drug
    RETURN DISTINCT d.name AS Drug, g.name AS Gene, ds.name AS Disease
    """

    with driver.session() as session:
        result = session.run(query, drug=drug_name)
        return [record.data() for record in result]

# ---------- RAG Retrieval ----------
def retrieve_evidence(question, k=2):
    q_emb = model.encode([question])
    D, I = index.search(np.array(q_emb), k)
    return [texts[i] for i in I[0]]

# ---------- FINAL FUNCTION (THIS IS USED BY API) ----------
def analyze_drug(drug, disease=None):
    try:
        kg_results = []
        if driver:
            kg_results = query_kg(drug)
        
        genes = list(set([r.get("Gene") for r in kg_results if r.get("Gene")]))
        diseases = list(set([r.get("Disease") for r in kg_results if r.get("Disease")]))

        # RAG query
        evidence_text = ""
        if index and model and texts:
            if disease:
                question = f"Can {drug} be used for {disease}?"
            else:
                question = f"What are the effects of {drug}?"

            evidence_list = retrieve_evidence(question)
            evidence_text = " ".join(evidence_list)

        # LLM reasoning
        response = f"Analysis of {drug}: Found {len(genes)} genes and {len(diseases)} diseases"
        if llm and evidence_text:
            prompt = f"""
    Drug: {drug}
    Genes: {genes}
    Diseases: {diseases}
    Evidence: {evidence_text}

    Give a short biomedical insight.
    """
            try:
                response = llm(prompt, max_new_tokens=100)[0]["generated_text"]
            except Exception as e:
                response = f"LLM analysis failed: {str(e)}"

        return {
            "drug": drug,
            "genes": genes,
            "diseases": diseases,
            "insights": response,
            "evidence": evidence_text,
            "final_answer": response
        }
    except Exception as e:
        return {
            "drug": drug,
            "error": str(e),
            "genes": [],
            "diseases": [],
            "insights": "Error processing drug",
            "evidence": "",
            "final_answer": f"Error: {str(e)}"
        }