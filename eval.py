import numpy as np
from sentence_transformers import SentenceTransformer
from app import Doc, index_docs

# Sample knowledge base
docs = [
    Doc(source="hr.pdf", page=1, section="Leave", text="Employees get 24 paid leaves per year and can carry forward 10 days."),
    Doc(source="hr.pdf", page=2, section="WFH", text="Remote work is allowed 3 days a week. Core hours are 10 AM to 4 PM."),
    Doc(source="hr.pdf", page=3, section="Expenses", text="Submit travel and meal receipts within 15 days for reimbursement."),
    Doc(source="sec.pdf", page=1, section="Passwords", text="Passwords must be 14 characters long with symbols and rotate every 90 days."),
    Doc(source="sec.pdf", page=2, section="MFA", text="Use an authenticator app or hardware key for VPN. SMS OTP is banned."),
    Doc(source="sec.pdf", page=3, section="Phishing", text="Report suspicious phishing emails to security@company.com within 30 mins."),
    Doc(source="api.pdf", page=1, section="Auth", text="Pass your Bearer token in the Authorization header. Tokens expire in 24h."),
    Doc(source="api.pdf", page=2, section="Limits", text="Rate limit is 100 requests per minute. Exceeding it returns HTTP 429."),
    Doc(source="api.pdf", page=4, section="Webhooks", text="Verify incoming webhooks using the HMAC-SHA256 X-Signature header."),
    Doc(source="it.pdf", page=1, section="Laptop", text="New hires get a MacBook Pro or ThinkPad with Docker and Git pre-installed."),
    Doc(source="it.pdf", page=2, section="Slack", text="Join #general and #tech-support on Slack for daily updates and IT help."),
    Doc(source="it.pdf", page=3, section="WiFi", text="Connect to Corp-Secure WiFi using your single sign-on credentials."),
    Doc(source="arch.pdf", page=1, section="DB", text="We use PostgreSQL 16 for primary storage and Redis for session caching."),
    Doc(source="arch.pdf", page=2, section="Queue", text="Background tasks run via RabbitMQ with a 7-day dead-letter queue."),
    Doc(source="arch.pdf", page=5, section="Logs", text="Services send OpenTelemetry traces to Jaeger and alerts to PagerDuty."),
]

# 15 evaluation queries -> (query, expected_source, expected_page)
queries = [
    ("How many paid leaves do we get?", "hr.pdf", 1),
    ("What are the work from home rules?", "hr.pdf", 2),
    ("Deadline to submit travel expenses?", "hr.pdf", 3),
    ("Minimum password length and rotation?", "sec.pdf", 1),
    ("Is SMS OTP allowed for VPN?", "sec.pdf", 2),
    ("Where to report phishing emails?", "sec.pdf", 3),
    ("How long do API bearer tokens last?", "api.pdf", 1),
    ("Error code when API rate limit hits?", "api.pdf", 2),
    ("How are webhook signatures verified?", "api.pdf", 4),
    ("What laptop and tools do new hires get?", "it.pdf", 1),
    ("Which Slack channel for IT support?", "it.pdf", 2),
    ("How to log into office WiFi?", "it.pdf", 3),
    ("Which database and cache do we use?", "arch.pdf", 1),
    ("How long are failed RabbitMQ jobs kept?", "arch.pdf", 2),
    ("Where are traces and alerts sent?", "arch.pdf", 5),
]


def run_eval(model_name, chunk_size):
    model = SentenceTransformer(model_name)
    meta, vecs = index_docs(docs, chunk_size=chunk_size, model=model)

    h1 = h3 = h5 = mrr = 0.0
    for q, exp_src, exp_pg in queries:
        q_vec = model.encode([q], normalize_embeddings=True)[0]
        scores = np.dot(vecs, q_vec)
        ranked = [meta[i] for i in np.argsort(scores)[::-1][:5]]

        for rank, item in enumerate(ranked, 1):
            if item["source"] == exp_src and item["page"] == exp_pg:
                if rank == 1: h1 += 1
                if rank <= 3: h3 += 1
                if rank <= 5: h5 += 1
                mrr += 1 / rank
                break

    n = len(queries)
    return {"hit@1": round(h1/n, 2), "hit@3": round(h3/n, 2), "hit@5": round(h5/n, 2), "MRR": round(mrr/n, 2)}


res_a = run_eval("all-MiniLM-L6-v2", chunk_size=120)
res_b = run_eval("all-mpnet-base-v2", chunk_size=60)

print(f"Config A (MiniLM, chunk 120): {res_a}")
print(f"Config B (MPNet,  chunk 60) : {res_b}")

winner = "Config B" if res_b["MRR"] > res_a["MRR"] else "Config A"
print(f"Winner: {winner} (higher MRR and top-rank accuracy)")
