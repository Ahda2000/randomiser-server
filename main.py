import os, random, re, tldextract
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import requests

BACKEND_API_KEY = os.getenv("BACKEND_API_KEY")
SERPAPI_KEY     = os.getenv("SERPAPI_KEY")
TIMEOUT_S       = 12

class RandomizeIn(BaseModel):
    query: str
    top_n: int = 100
    sfw_only: bool = True
    weirdness: float = 0.3
    seed: Optional[int] = None
    language: Optional[str] = None

app = FastAPI(title="Random Search Sampler")

def web_search_serpapi(query: str, top_n: int, language: Optional[str]):
    if not SERPAPI_KEY:
        return []
    params = {
        "engine": "google", "q": query, "num": min(top_n, 100),
        "hl": (language or "en"), "api_key": SERPAPI_KEY
    }
    r = requests.get("https://serpapi.com/search", params=params, timeout=TIMEOUT_S)
    r.raise_for_status()
    data = r.json()
    out = []
    for item in (data.get("organic_results") or []):
        out.append({"title": item.get("title"),
                    "url": item.get("link"),
                    "snippet": item.get("snippet") or "",
                    "published": item.get("date") or None})
    for item in (data.get("news_results") or []):
        out.append({"title": item.get("title"),
                    "url": item.get("link"),
                    "snippet": item.get("snippet") or "",
                    "published": item.get("date") or None})
    return out[:top_n]

def norm_domain(url: str) -> str:
    try:
        ext = tldextract.extract(url)
        return ".".join([p for p in [ext.domain, ext.suffix] if p])
    except Exception:
        return "unknown"

def quick_score(title: str, snippet: str, query: str) -> float:
    text = f"{title} {snippet}".lower()
    q_toks = set(re.findall(r"[a-z0-9]+", query.lower()))
    t_toks = set(re.findall(r"[a-z0-9]+", text))
    overlap = len(q_toks & t_toks) / (len(q_toks) + 1e-6)
    title_hit = sum(tok in (title or "").lower() for tok in q_toks) / (len(q_toks) + 1e-6)
    return 0.7*overlap + 0.3*title_hit

def diversify(items: List[Dict[str,Any]], max_per_domain=2):
    seen, out = {}, []
    for c in items:
        url = c.get("url") or ""
        dom = norm_domain(url)
        if not url or dom == "unknown": continue
        if seen.get(dom,0) >= max_per_domain: continue
        c["source_domain"] = dom
        out.append(c)
        seen[dom] = seen.get(dom,0)+1
    return out

def weighted_pick(pool: List[Dict[str,Any]], query: str, weirdness: float, seed: Optional[int]):
    scores = [max(1e-6, quick_score(c.get("title",""), c.get("snippet",""), query)) for c in pool]
    dom_counts = {}
    for c in pool: d=c["source_domain"]; dom_counts[d]=dom_counts.get(d,0)+1
    bonuses = [1.0/(1.0+dom_counts[c["source_domain"]]) for c in pool]
    weights = [(1-weirdness)*s + weirdness*b for s,b in zip(scores,bonuses)]
    if seed is not None: random.seed(seed)
    r,total,acc=random.random()*sum(weights),sum(weights),0.0
    for c,w in zip(pool,weights):
        acc+=w
        if r<=acc: return c,"weighted"
    return pool[-1],"weighted"

@app.post("/randomize")
def randomize(payload: RandomizeIn, Authorization: Optional[str]=Header(None)):
    if Authorization is None or not Authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization")
    token = Authorization.split(" ",1)[1]
    if token != (BACKEND_API_KEY or ""):
        raise HTTPException(status_code=403, detail="Bad API key")
    items = web_search_serpapi(payload.query, payload.top_n, payload.language)
    for c in items: c["_score"]=quick_score(c.get("title",""), c.get("snippet",""), payload.query)
    pool=diversify(items)
    if not pool:
        return {"pool_size":0,"sampling":"uniform","seed":payload.seed,"pick":None}
    pick,sampling=weighted_pick(pool,payload.query,payload.weirdness,payload.seed)
    peek=[{"title":c.get("title",""),"url":c.get("url","")} for c in pool[:5]]
    return {"pool_size":len(pool),"sampling":sampling,"seed":payload.seed,
            "pick":{"title":pick.get("title",""),"url":pick.get("url",""),
                    "snippet":pick.get("snippet",""),"source_domain":pick.get("source_domain",""),
                    "published":pick.get("published")},
            "candidates_sampled":peek}
