import os, re, uuid, hashlib
from datetime import datetime
import fitz
from docx import Document
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# 1. AUTO-CREATE 6 SAMPLE FILES (2 PDF, 2 DOCX, 2 TXT)
def setup_docs(folder="my_docs"):
    os.makedirs(folder, exist_ok=True)
    samples = {
        "leave.pdf": [
            ("Annual leave is 20 paid days per year. Apply 7 days early on the HR portal. Unused leave up to 5 days carries forward to next year. " * 25 + "\n\n") * 5,
            ("Sick leave allows 10 paid days annually. Doctor certificate is mandatory if absent over 2 consecutive days. Upload medical note within 48 hours. " * 25 + "\n\n") * 5,
        ],
        "security.pdf": [
            ("Office passwords need 14 characters with numbers and symbols. Two-factor login is compulsory for VPN, email, and cloud dashboards. " * 25 + "\n\n") * 5,
            ("Rotate production API keys every 90 days. Store all secret tokens in HashiCorp Vault and never push keys to GitHub repositories. " * 25 + "\n\n") * 5,
        ],
        "hr.docx": [
            ("Work from home is allowed 3 days a week with manager approval. Core team hours are 10 AM to 4 PM so calls happen smoothly. " * 20 + "\n\n") * 4,
            ("New joiners have a 6 month probation period with reviews at month 3 and 6. Notice period is 60 days for developers and 30 days for support. " * 20 + "\n\n") * 4,
        ],
        "travel.docx": [
            ("Book domestic economy flights 10 days early. Airport cab bills are reimbursed up to 1500 rupees per trip with valid GST receipt. " * 20 + "\n\n") * 4,
            ("Hotel room limit is 6000 rupees per night in metro cities and 4000 in small towns. Daily food allowance is 1200 rupees without alcohol. " * 20 + "\n\n") * 4,
        ],
        "benefits.txt": "Health insurance covers employee, spouse, two kids, and dependent parents up to 5 lakh rupees cashless.\n\nAnnual learning stipend is 25000 rupees for cloud, AI, or technical certification courses after passing.",
        "notes.txt": "Release v2.4 adds semantic vector search, metadata filters, batch queries, and fast document indexing.",
    }
    for name, content in samples.items():
        path = os.path.join(folder, name)
        if name.endswith(".pdf"):
            doc = fitz.open()
            for page_txt in content:
                doc.new_page().insert_text((50, 60), page_txt, fontsize=10)
            doc.save(path)
            doc.close()
        elif name.endswith(".docx"):
            doc = Document()
            for idx, sec_txt in enumerate(content, 1):
                doc.add_heading(f"Section {idx}", level=1)
                doc.add_paragraph(sec_txt)
            doc.save(path)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)

# 2. EXTRACT TEXT WITH PyMuPDF, python-docx & PLAIN READING
def extract_all(folder="my_docs"):
    today, units = datetime.now().strftime("%Y-%m-%d"), []
    for fname in sorted(os.listdir(folder)):
        path, ext = os.path.join(folder, fname), os.path.splitext(fname)[1].lower()
        if ext == ".pdf":
            doc = fitz.open(path)
            for i, p in enumerate(doc):
                units.append({"source": fname, "page": i + 1, "section": f"Page {i+1}", "date": today, "type": "PDF", "text": p.get_text().strip()})
            doc.close()
        elif ext == ".docx":
            doc = Document(path)
            paras = [p.text.strip() for p in doc.paragraphs if p.text.strip() and not p.style.name.startswith("Heading")]
            for i, t in enumerate(paras, 1):
                units.append({"source": fname, "page": i, "section": f"Section {i}", "date": today, "type": "DOCX", "text": t})
        elif ext == ".txt":
            with open(path, encoding="utf-8") as f:
                parts = [b.strip() for b in f.read().split("\n\n") if b.strip()]
            for i, t in enumerate(parts, 1):
                units.append({"source": fname, "page": i, "section": f"Part {i}", "date": today, "type": "TXT", "text": t})
    return units

# 3. CHUNKING FUNCTIONS & CITATION HELPER
enc = tiktoken.get_encoding("cl100k_base")
tlen = lambda s: len(enc.encode(s))

def fixed_chunks(text, size=512, overlap=50):
    toks = enc.encode(text)
    return [enc.decode(toks[i : i + size]).strip() for i in range(0, len(toks), max(1, size - overlap))]

def sentence_chunks(text, max_tok=150):
    sents, out, cur = re.split(r"(?<=[.!?])\s+", text.strip()), [], ""
    for s in sents:
        if cur and tlen(cur + " " + s) > max_tok:
            out.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    return out + ([cur] if cur else [])

def recursive_chunks(text, size=512, overlap=50):
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, length_function=tlen, separators=["\n\n", "\n", ". ", " "]).split_text(text)

def describe_chunk(m):
    return f"[{m['source']} | p.{m['page']} | {m['section']} | chunk #{m['chunk_index']} | {m['type']} | {m['date']}]"

# 4. MAIN PIPELINE
if __name__ == "__main__":
    setup_docs()
    units = extract_all()
    full_text = "\n\n".join(u["text"] for u in units)

    f512, sent, r512 = fixed_chunks(full_text, 512, 50), sentence_chunks(full_text, 150), recursive_chunks(full_text, 512, 50)
    print(f"Fixed 512/50: {len(f512)} chunks | Sentence: {len(sent)} chunks | Recursive 512/50: {len(r512)} chunks")
    cut = fixed_chunks(units[-2]["text"], size=10, overlap=0)
    print(f"Sentence Cut Demo -> Chunk 1: '{cut[0]}' | Chunk 2: '{cut[1]}'\n")

    model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    queries = [
        ("annual leave days", "leave.pdf", 1), ("sick leave doctor note", "leave.pdf", 2),
        ("password length and mfa", "security.pdf", 1), ("rotate api keys", "security.pdf", 2),
        ("wfh days per week", "hr.docx", 1), ("probation and notice period", "hr.docx", 2),
        ("airport cab limit", "travel.docx", 1), ("hotel room rate metro", "travel.docx", 2),
        ("parents health insurance", "benefits.txt", 1), ("learning course stipend", "benefits.txt", 2),
    ]
    print(f"{'Size':<6} | {'Chunks':<7} | {'Hit@1':<6} | {'Hit@3':<6}\n" + "-" * 34)
    best_size, best_h1 = 256, -1
    for sz in[128, 256, 512, 1024]:
        col = chromadb.Client().create_collection(f"c_{sz}", metadata={"hnsw:space": "cosine"})
        docs, metas = [], []
        for u in units:
            for ch in fixed_chunks(u["text"], sz, min(32, sz // 4)):
                docs.append(ch)
                metas.append({"source": u["source"], "page": u["page"]})
        col.add(ids=[f"{sz}_{i}" for i in range(len(docs))], embeddings=model.encode(docs, normalize_embeddings=True).tolist(), documents=docs, metadatas=metas)
        res = col.query(query_embeddings=model.encode([q[0] for q in queries], normalize_embeddings=True).tolist(), n_results=3)
        h1 = sum((res["metadatas"][i][0]["source"], res["metadatas"][i][0]["page"]) == (q[1], q[2]) for i, q in enumerate(queries)) / 10
        h3 = sum((q[1], q[2]) in [(m["source"], m["page"]) for m in res["metadatas"][i]] for i, q in enumerate(queries)) / 10
        print(f"{sz:<6} | {len(docs):<7} | {h1:<6.2f} | {h3:<6.2f}")
        if h1 > best_h1:
            best_h1, best_size = h1, sz

    def build_records(u_list):
        recs = []
        for u in u_list:
            for idx, ch in enumerate(fixed_chunks(u["text"], best_size, 32)):
                sid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{u['source']}_{u['page']}_{idx}"))
                h = hashlib.md5(ch.encode()).hexdigest()[:10]
                meta = {"source": u["source"], "page": u["page"], "section": u["section"], "date": u["date"], "chunk_index": idx, "type": u["type"], "hash": h}
                recs.append((sid, ch, meta))
        return recs

    def sync_db(col, recs):
        old = dict(zip(col.get()["ids"], [m["hash"] for m in col.get(include=["metadatas"])["metadatas"]]))
        changed = [r for r in recs if old.get(r[0]) != r[2]["hash"]]
        if changed:
            col.upsert(
                ids=[r[0] for r in changed],
                embeddings=model.encode([r[1] for r in changed], normalize_embeddings=True).tolist(),
                documents=[r[1] for r in changed],
                metadatas=[r[2] for r in changed],
            )
        return len(changed)

    recs = build_records(units)
    print(f"\nSample Citation: {describe_chunk(recs[0][2])}")
    db = chromadb.Client().create_collection("final_idx", metadata={"hnsw:space": "cosine"})
    r1, c1 = sync_db(db, recs), db.count()
    r2, c2 = sync_db(db, recs), db.count()
    units[-2]["text"] = "UPDATED: Health insurance now covers up to 10 lakh rupees including dental."
    r3, c3 = sync_db(db, build_records(units)), db.count()
    print(f"Run 1: {c1} points | Run 2: {c2} | Run 3 (1 edit): {c3}, {r3} replaced")
