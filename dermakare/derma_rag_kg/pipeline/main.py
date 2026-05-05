from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from run_kare import analyze_drug

app = FastAPI()   # ✅ MUST come BEFORE middleware

# ✅ CORS (AFTER app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    drug: str
    disease: str = None

@app.get("/health")
def health():
    return {"status": "✅ Backend is running"}

@app.post("/analyze")
def analyze(query: Query):
    return analyze_drug(query.drug, query.disease)