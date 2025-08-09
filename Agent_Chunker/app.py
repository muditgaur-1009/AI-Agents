"""
Document-Type-Aware Chunking & Retrieval Agent
File: document_type_aware_chunking_agent.py
Author: ChatGPT (for Mudit)
Purpose: A self-contained Python agent that:
 - ingests documents (PDF, DOCX, HTML, TXT)
 - classifies document format and semantic type
 - selects an adaptive chunking strategy based on type
 - chunks the text using multiple strategies (heading-based, fixed, semantic)
 - embeds chunks and stores them in a FAISS vectorstore
 - returns a retriever for downstream RAG use

Notes:
 - This script is intended as a runnable starting point. It uses standard
   libraries and optional dependencies. See REQUIREMENTS below.
 - For embedding generation it supports two backends:
    1) OpenAI embeddings (if OPENAI_API_KEY is set)
    2) SentenceTransformers local model (default fallback)
 - For classification it supports two modes:
    1) OpenAI zero-shot (if key present)
    2) Rule-based + keywords fallback

USAGE:
    python document_type_aware_chunking_agent.py --file your_doc.pdf

REQUIREMENTS:
    pip install python-magic pdfplumber python-docx beautifulsoup4
    pip install sentence-transformers faiss-cpu tiktoken openai regex
    (or) pip install faiss-cpu

"""

import os
import re
import sys
import json
import argparse
import tempfile
import math
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional, Callable

# Document processing libs
try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    import docx
except Exception:
    docx = None

try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None

# Embeddings & classification
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import openai
except Exception:
    openai = None

# Vector store
try:
    import faiss
    import numpy as np
except Exception:
    faiss = None
    np = None


# ----------------------------- Config / Utilities -----------------------------
DEFAULT_ST_MODEL = "all-MiniLM-L6-v2"  # small & fast
OPENAI_EMBED_MODEL = "text-embedding-3-small"  # example, change as needed

# Document semantic types we want to detect
SEMANTIC_TYPES = [
    "research_paper",
    "legal_contract",
    "financial_report",
    "technical_document",
    "blog_post",
    "email",
    "general"
]

# Mapping doc types -> chunking strategy
CHUNKING_STRATEGIES = {
    "legal_contract": {"method": "heading", "max_tokens": 700, "overlap": 100},
    "research_paper": {"method": "heading", "max_tokens": 900, "overlap": 150},
    "financial_report": {"method": "semantic", "max_tokens": 800, "overlap": 120},
    "technical_document": {"method": "semantic", "max_tokens": 700, "overlap": 100},
    "blog_post": {"method": "paragraph", "max_tokens": 400, "overlap": 50},
    "email": {"method": "paragraph", "max_tokens": 300, "overlap": 30},
    "general": {"method": "fixed", "max_tokens": 500, "overlap": 50},
}


# ----------------------------- Data Classes -----------------------------
@dataclass
class Chunk:
    id: str
    text: str
    start_char: int
    end_char: int
    metadata: Dict


# ----------------------------- Document Extraction -----------------------------

def extract_text_from_pdf(path: str) -> str:
    if pdfplumber is None:
        raise RuntimeError("pdfplumber not installed. Install with `pip install pdfplumber`")
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    return "\n\n".join(texts)


def extract_text_from_docx(path: str) -> str:
    if docx is None:
        raise RuntimeError("python-docx not installed. Install with `pip install python-docx`")
    doc = docx.Document(path)
    paragraphs = [p.text for p in doc.paragraphs]
    return "\n\n".join(paragraphs)


def extract_text_from_html(path_or_html: str, is_html_string: bool = False) -> str:
    if BeautifulSoup is None:
        raise RuntimeError("beautifulsoup4 not installed. Install with `pip install beautifulsoup4`")
    if is_html_string:
        html = path_or_html
    else:
        with open(path_or_html, "r", encoding="utf-8") as f:
            html = f.read()
    soup = BeautifulSoup(html, "html.parser")
    # Remove scripts/styles
    for s in soup(['script', 'style']):
        s.decompose()
    text = soup.get_text(separator='\n')
    # collapse multiple blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text


def extract_text_from_txt(path: str) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def extract_text_auto(path: str) -> Tuple[str, str]:
    """Extract text and return (text, format) where format is pdf/docx/html/txt/unknown"""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.pdf':
        return extract_text_from_pdf(path), 'pdf'
    if ext in ('.docx', '.doc'):
        return extract_text_from_docx(path), 'docx'
    if ext in ('.htm', '.html'):
        return extract_text_from_html(path), 'html'
    if ext in ('.txt', '.text'):
        return extract_text_from_txt(path), 'txt'
    # fallback: try reading as text
    try:
        return extract_text_from_txt(path), 'txt'
    except Exception:
        return "", 'unknown'


# ----------------------------- Classification -----------------------------
class DocumentClassifier:
    def __init__(self, openai_api_key: Optional[str] = None, hf_model_name: str = DEFAULT_ST_MODEL):
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        if self.openai_api_key and openai is not None:
            openai.api_key = self.openai_api_key
            self.remote = True
        else:
            self.remote = False

        # keyword-based prototypes for fallback
        self.keyword_map = {
            'research_paper': ['abstract', 'introduction', 'references', 'methodology', 'conclusion'],
            'legal_contract': ['whereas', 'party', 'witnesseth', 'agreement', 'clause', 'term'],
            'financial_report': ['balance sheet', 'income statement', 'cash flow', 'auditor', 'fiscal'],
            'technical_document': ['algorithm', 'implementation', 'architecture', 'api', 'sdk', 'install'],
            'blog_post': ['subscribe', 'comments', 'published', 'author', 'blog'],
            'email': ['from:', 'to:', 'subject:', 'regards', 'sincerely'],
        }

        if SentenceTransformer is not None:
            try:
                self.st_model = SentenceTransformer(hf_model_name)
            except Exception:
                self.st_model = None
        else:
            self.st_model = None

    def rule_based_guess(self, text: str) -> str:
        lower = text.lower()
        scores = {k: 0 for k in SEMANTIC_TYPES}
        for k, keywords in self.keyword_map.items():
            for kw in keywords:
                if kw in lower:
                    scores[k] += 1
        # choose highest non-zero score
        best = max(scores.items(), key=lambda t: t[1])
        if best[1] == 0:
            return 'general'
        return best[0]

    def openai_zero_shot(self, text: str) -> str:
        # send short prompt and ask for classification
        if not self.remote:
            return self.rule_based_guess(text)
        prompt = (
            "Classify the following document text into one of these types: " + ", ".join(SEMANTIC_TYPES) +
            ". Return only the type name.\n\nText:\n" + (text[:4000] if len(text) > 4000 else text)
        )
        try:
            resp = openai.ChatCompletion.create(
                model='gpt-4o-mini',
                messages=[{"role": "user", "content": prompt}],
                max_tokens=30,
                temperature=0
            )
            content = resp['choices'][0]['message']['content'].strip().lower()
            for t in SEMANTIC_TYPES:
                if t in content:
                    return t
        except Exception:
            pass
        return self.rule_based_guess(text)

    def classify(self, text: str) -> str:
        """Return one of SEMANTIC_TYPES"""
        # short-circuit: small docs -> blog/general heuristics
        if len(text) < 800:
            # if contains typical email headers
            if re.search(r'^(from|to|subject):', text.lower(), re.M):
                return 'email'
        if self.remote:
            return self.openai_zero_shot(text)
        else:
            return self.rule_based_guess(text)


# ----------------------------- Chunking Strategies -----------------------------

# utility: naive token approximator (words -> tokens rough)
def approx_tokens(text: str) -> int:
    # rough heuristic: 1 token ~= 0.75 words; we'll use words count
    words = text.split()
    return max(1, int(len(words) / 0.75))


def fixed_size_chunk(text: str, max_tokens: int, overlap: int) -> List[Chunk]:
    words = text.split()
    # approximate tokens->words mapping: words_per_chunk
    words_per_token = 0.75
    wpc = max(10, int(max_tokens * words_per_token))
    step = max(1, wpc - int(overlap * words_per_token))

    chunks = []
    idx = 0
    chunk_id = 0
    char_index = 0
    joined = " ".join(words)
    while idx < len(words):
        part_words = words[idx: idx + wpc]
        chunk_text = " ".join(part_words)
        start = joined.find(chunk_text, char_index)
        if start < 0:
            start = char_index
        end = start + len(chunk_text)
        chunks.append(Chunk(id=f"fixed_{chunk_id}", text=chunk_text, start_char=start, end_char=end, metadata={}))
        char_index = end
        idx += step
        chunk_id += 1
    return chunks


def heading_chunk(text: str, max_tokens: int, overlap: int) -> List[Chunk]:
    """Split by headings/section markers (common in papers/contracts).
    Heuristics: lines starting with '##', or uppercase line with few words, 'Section 1', 'Clause'
    """
    lines = text.splitlines()
    boundaries = [0]
    cumulative = 0
    for i, l in enumerate(lines):
        stripped = l.strip()
        cumulative += len(l) + 1
        # heuristic headings
        if re.match(r'^(section|clause|article)\s+\d+', stripped.lower()):
            boundaries.append(cumulative)
        elif re.match(r'^(\d+\.|\d+\.\d+)\s+', stripped):
            boundaries.append(cumulative)
        elif len(stripped.split()) <= 6 and stripped.isupper():
            boundaries.append(cumulative)
        elif stripped.startswith('#'):
            boundaries.append(cumulative)

    boundaries.append(len(text))
    # create chunks between boundaries but enforce max_tokens
    chunks = []
    for i in range(len(boundaries) - 1):
        s = boundaries[i]
        e = boundaries[i + 1]
        seg = text[s:e].strip()
        if not seg:
            continue
        # if segment too large, fall back to fixed-size within segment
        if approx_tokens(seg) > max_tokens:
            subchunks = fixed_size_chunk(seg, max_tokens, overlap)
            # adjust start/end positions for global indices
            for sc in subchunks:
                sc.start_char += s
                sc.end_char += s
                sc.id = f"heading_{i}_{sc.id}"
                chunks.append(sc)
        else:
            chunks.append(Chunk(id=f"heading_{i}", text=seg, start_char=s, end_char=e, metadata={}))
    # add overlap metadata trimming (not physically duplicating text here)
    return chunks


def paragraph_chunk(text: str, max_tokens: int, overlap: int) -> List[Chunk]:
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    char_cursor = 0
    for i, p in enumerate(paragraphs):
        start = text.find(p, char_cursor)
        end = start + len(p)
        char_cursor = end
        if approx_tokens(p) > max_tokens:
            # break paragraph
            sub = fixed_size_chunk(p, max_tokens, overlap)
            for sc in sub:
                sc.start_char += start
                sc.end_char += start
                sc.id = f"para_{i}_{sc.id}"
                chunks.append(sc)
        else:
            chunks.append(Chunk(id=f"para_{i}", text=p, start_char=start, end_char=end, metadata={}))
    return chunks


def semantic_chunk(text: str, max_tokens: int, overlap: int, st_model: Optional[SentenceTransformer] = None,
                   sim_threshold: float = 0.75) -> List[Chunk]:
    """Semantic chunking: split text into sentences and group consecutive sentences
    while maintainng cohesion using embedding similarity between adjacent sentences.

    Strategy:
      - sentence-split
      - compute embeddings
      - start new chunk when similarity between adjacent sentence embeddings < threshold OR chunk size > max
    """
    # naive sentence split
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # filter
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return []

    # embeddings
    if st_model is None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers not available for semantic chunking")
        st_model = SentenceTransformer(DEFAULT_ST_MODEL)

    embeddings = st_model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)

    chunks = []
    current_sentences = []
    current_embs = []
    char_cursor = 0
    char_positions = []
    # compute sentence char positions
    for s in sentences:
        pos = text.find(s, char_cursor)
        if pos < 0:
            pos = char_cursor
        char_positions.append((pos, pos + len(s)))
        char_cursor = pos + len(s)

    def flush_chunk(idx_start, idx_end):
        if idx_start >= idx_end:
            return None
        s_start = char_positions[idx_start][0]
        s_end = char_positions[idx_end - 1][1]
        chunk_text = text[s_start: s_end]
        return Chunk(id=f"sem_{idx_start}_{idx_end}", text=chunk_text, start_char=s_start, end_char=s_end, metadata={})

    idx_start = 0
    for i in range(1, len(sentences)):
        # similarity between sentence i-1 and i
        a = embeddings[i - 1]
        b = embeddings[i]
        # cosine:
        dot = float(np.dot(a, b))
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        sim = dot / (na * nb + 1e-9)

        # compute approx tokens in current candidate chunk
        candidate_chunk = text[char_positions[idx_start][0]: char_positions[i][1]]
        tok = approx_tokens(candidate_chunk)

        if sim < sim_threshold or tok > max_tokens:
            # flush
            c = flush_chunk(idx_start, i)
            if c:
                chunks.append(c)
            idx_start = i
    # flush tail
    tail = flush_chunk(idx_start, len(sentences))
    if tail:
        chunks.append(tail)

    return chunks


# ----------------------------- Embeddings & Vector Store -----------------------------
class Embedder:
    def __init__(self, openai_api_key: Optional[str] = None, st_model_name: str = DEFAULT_ST_MODEL):
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        if self.openai_api_key and openai is not None:
            openai.api_key = self.openai_api_key
            self.use_openai = True
        else:
            self.use_openai = False

        if SentenceTransformer is not None:
            try:
                self.st_model = SentenceTransformer(st_model_name)
            except Exception:
                self.st_model = None
        else:
            self.st_model = None

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self.use_openai:
            # batch in 2048 token-ish windows
            results = []
            for t in texts:
                try:
                    resp = openai.Embedding.create(model=OPENAI_EMBED_MODEL, input=t)
                    results.append(resp['data'][0]['embedding'])
                except Exception:
                    # fallback to st
                    if self.st_model is not None:
                        results = self.st_model.encode(texts, convert_to_numpy=False)
                        break
                    else:
                        raise
            return results
        else:
            if self.st_model is None:
                raise RuntimeError("No embeddings backend available. Install sentence-transformers or set OPENAI_API_KEY")
            return self.st_model.encode(texts, convert_to_numpy=False)


class FaissStore:
    def __init__(self, dim: int, index_path: Optional[str] = None):
        if faiss is None or np is None:
            raise RuntimeError("faiss and numpy required for FaissStore")
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # use inner product on normalized vectors
        self.metadata = []  # parallel list of metadata
        self.index_path = index_path

    def add(self, embeddings: List[List[float]], metadatas: List[Dict]):
        arr = np.array(embeddings).astype('float32')
        # normalize rows for cosine
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
        arr = arr / norms
        self.index.add(arr)
        self.metadata.extend(metadatas)

    def search(self, query_emb: List[float], k: int = 5) -> List[Tuple[float, Dict]]:
        q = np.array(query_emb, dtype=np.float32).reshape(1, -1)

        q = q / (np.linalg.norm(q) + 1e-9)
        D, I = self.index.search(q, k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append((float(score), self.metadata[idx]))
        return results

    def save(self, path: str):
        faiss.write_index(self.index, path)
        with open(path + '.meta.json', 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f)

    def load(self, path: str):
        self.index = faiss.read_index(path)
        with open(path + '.meta.json', 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)


# ----------------------------- Agent Core -----------------------------
class AdaptiveChunkingAgent:
    def __init__(self, openai_api_key: Optional[str] = None,
                 st_model_name: str = DEFAULT_ST_MODEL,
                 faiss_index_path: Optional[str] = None):
        self.classifier = DocumentClassifier(openai_api_key=openai_api_key, hf_model_name=st_model_name)
        self.embedder = Embedder(openai_api_key=openai_api_key, st_model_name=st_model_name)
        self.faiss_store = None
        self.faiss_index_path = faiss_index_path

    def choose_strategy(self, doc_type: str) -> Dict:
        return CHUNKING_STRATEGIES.get(doc_type, CHUNKING_STRATEGIES['general'])

    def chunk_with_strategy(self, text: str, strategy: Dict) -> List[Chunk]:
        method = strategy.get('method', 'fixed')
        max_tokens = strategy.get('max_tokens', 500)
        overlap = strategy.get('overlap', 50)
        if method == 'fixed':
            return fixed_size_chunk(text, max_tokens, overlap)
        elif method == 'heading':
            return heading_chunk(text, max_tokens, overlap)
        elif method == 'paragraph':
            return paragraph_chunk(text, max_tokens, overlap)
        elif method == 'semantic':
            return semantic_chunk(text, max_tokens, overlap, st_model=self.embedder.st_model)
        else:
            return fixed_size_chunk(text, max_tokens, overlap)

    def process_document(self, path: str) -> Dict:
        text, fmt = extract_text_auto(path)
        if not text:
            raise RuntimeError('Could not extract any text from document')
        # classify semantic type
        sem_type = self.classifier.classify(text)
        strategy = self.choose_strategy(sem_type)
        chunks = self.chunk_with_strategy(text, strategy)

        # prepare embeddings & metadata
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        # create faiss store if needed
        dim = len(embeddings[0]) if len(embeddings) > 0 else (self.embedder.st_model.get_sentence_embedding_dimension() if self.embedder.st_model is not None else 0)
        if self.faiss_store is None:
            self.faiss_store = FaissStore(dim=dim, index_path=self.faiss_index_path)

        metadatas = []
        for i, c in enumerate(chunks):
            md = {
                'id': c.id,
                'doc_path': path,
                'doc_format': fmt,
                'doc_type': sem_type,
                'start_char': c.start_char,
                'end_char': c.end_char,
                'text_snippet': c.text[:300]
            }
            metadatas.append(md)

        self.faiss_store.add(embeddings, metadatas)

        return {
            'doc_type': sem_type,
            'format': fmt,
            'n_chunks': len(chunks),
            'chunks_metadata': metadatas
        }

    def semantic_search(self, query: str, k: int = 5) -> List[Dict]:
        q_emb = self.embedder.embed_texts([query])[0]
        if self.faiss_store is None:
            raise RuntimeError('No index built yet')
        results = self.faiss_store.search(q_emb, k=k)
        # results are (score, metadata)
        return [{'score': s, 'metadata': md} for s, md in results]


# ----------------------------- CLI / Example ----------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True, help='Input document path')
    parser.add_argument('--openai', type=str, default=None, help='OpenAI API key (optional)')
    parser.add_argument('--save-index', type=str, default=None, help='Path to save faiss index (optional)')
    args = parser.parse_args()

    agent = AdaptiveChunkingAgent(openai_api_key=args.openai, faiss_index_path=args.save_index)
    print('Processing', args.file)
    res = agent.process_document(args.file)
    print('Document type:', res['doc_type'])
    print('Format:', res['format'])
    print('Number of chunks:', res['n_chunks'])

    # sample query
    q = input('Enter a test query (or blank to exit): ').strip()
    if q:
        out = agent.semantic_search(q, k=5)
        print('Search results:')
        for r in out:
            print(f"score={r['score']:.4f} doc={r['metadata']['doc_path']} id={r['metadata']['id']} snippet={r['metadata']['text_snippet'][:200]}...")


if __name__ == '__main__':
    main()
