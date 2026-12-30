from contextlib import asynccontextmanager
from typing import List, Optional
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

API_KEY = "my-secret-key"
store = {"model": None, "docs": [], "vecs": None}


def check_key(x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store["model"] = SentenceTransformer("all-MiniLM-L6-v2")
    yield


app = FastAPI(lifespan=lifespan)


class Doc(BaseModel):
    source: str
    page: int
    section: str
    text: str
    doc_type: str = "general"


class UploadReq(BaseModel):
    docs: List[Doc]
    chunk_size: int = 100


class SearchReq(BaseModel):
    query: str
    top_k: int = Field(5, ge=1, le=20)
    doc_type: Optional[str] = None
    min_score: Optional[float] = None


def index_docs(docs: List[Doc], chunk_size: int = 100, model=None):
    model = model or store["model"]
    chunks, meta = [], []
    for d in docs:
        words = d.text.split()
        for i in range(0, len(words), chunk_size):
            chunk_text = " ".join(words[i : i + chunk_size])
            chunks.append(chunk_text)
            meta.append({
                "source": d.source,
                "page": d.page,
                "section": d.section,
                "doc_type": d.doc_type,
                "text": chunk_text,
            })

    vecs = model.encode(chunks, normalize_embeddings=True)
    return meta, vecs


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": store["model"] is not None, "count": len(store["docs"])}


@app.post("/documents", dependencies=[Depends(check_key)])
def upload(req: UploadReq):
    meta, vecs = index_docs(req.docs, req.chunk_size)
    store["docs"].extend(meta)
    store["vecs"] = vecs if store["vecs"] is None else np.vstack([store["vecs"], vecs])
    return {"indexed": len(meta)}


@app.post("/search", dependencies=[Depends(check_key)])
def search(req: SearchReq):
    if store["vecs"] is None:
        return []

    q_vec = store["model"].encode([req.query], normalize_embeddings=True)[0]
    scores = np.dot(store["vecs"], q_vec)

    hits = []
    for doc, score in zip(store["docs"], scores):
        s = float(score)
        if req.doc_type and doc["doc_type"] != req.doc_type:
            continue
        if req.min_score is not None and s < req.min_score:
            continue
        hits.append({
            "source": doc["source"],
            "page": doc["page"],
            "section": doc["section"],
            "score": round(s, 4),
            "text": doc["text"],
        })

    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[: req.top_k]
