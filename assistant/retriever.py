"""Hybrid retrieval engine combining BM25 lexical search and TF-IDF/LSA semantic search."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from .chunker import SectionChunk

TOKEN_RE = re.compile(r"[a-z]+&[a-z]+|[a-z0-9]+(?:\.[a-z0-9]+)?")
SECTION_ID_RE = re.compile(r"\b([A-Z]\.\d+|\d+\.\d+)\b", re.IGNORECASE)
NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")

STOPWORDS = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "during", "each", "for", "from", "get", "gets",
    "give", "given", "had", "has", "have", "here", "how", "i", "if", "in", "into", "is",
    "it", "its", "many", "may", "me", "more", "much", "must", "my", "need", "no", "not",
    "of", "on", "or", "our", "out", "per", "please", "should", "so", "some", "such",
    "take", "tell", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "under", "up", "us", "was", "we", "were",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "will", "with",
    "would", "you", "your", "company", "employee", "employees", "policy", "policies",
    "handbook", "tarangini", "softworks", "rule", "rules", "allow", "allowed", "provide",
    "provided", "receive", "receives", "entitled", "entitlement", "happen", "happens",
    "want", "able", "tell", "know", "kind", "type", "thing", "things", "way",
})

# General English HR vocabulary synonyms (contains no handbook-specific numbers or answers).
HR_SYNONYMS: dict[str, str] = {
    "time off": "leave",
    "paid time off": "earned leave",
    "pto": "leave",
    "vacation": "earned leave",
    "remotely": "work from home",
    "remote": "work from home",
    "telecommute": "work from home",
    "quit": "resign notice period",
    "quitting": "resign notice period",
    "resign": "resignation notice period",
    "resigning": "resignation notice period",
    "wedding": "marriage",
    "kid": "child",
    "kids": "children",
    "baby": "child maternity paternity",
    "newborn": "child maternity paternity",
    "computer": "laptop",
    "notebook": "laptop",
    "appraisal": "performance review",
    "evaluation": "performance review",
    "annual": "year yearly",
    "yearly": "year annual",
    "compensation": "salary",
    "wage": "salary",
    "wages": "salary",
    "paycheck": "salary",
    "payslip": "salary",
    "reimburse": "claim allowance reimbursed",
    "reimbursed": "claim allowance",
    "reimbursement": "claim allowance",
    "cab": "taxi",
    "uber": "taxi",
    "ola": "taxi",
    "plane": "flight",
    "airfare": "flight",
    "lodging": "hotel",
    "accommodation": "hotel",
    "stay": "hotel",
    "dinner": "meal",
    "lunch": "meal",
    "breakfast": "meal",
    "food": "meal",
    "ill": "sick illness",
    "illness": "sick",
    "doctor": "medical",
    "clinic": "medical",
    "hospital": "health insurance medical",
    "funeral": "bereavement",
    "death": "bereavement",
    "cellphone": "mobile phone",
    "cell": "mobile phone",
    "smartphone": "mobile phone",
    "certification": "learning certification",
    "certifications": "learning certification",
    "course": "learning",
    "courses": "learning",
    "training": "learning",
    "fired": "dismissal notice period",
    "terminated": "dismissal notice period",
    "tardy": "late",
    "stipend": "allowance",
    "counselling": "employee assistance programme counselling",
    "counseling": "employee assistance programme counselling",
    "mental health": "employee assistance programme counselling",
    "therapy": "employee assistance programme counselling",
    "memory": "ram memory",
    "ram": "memory ram",
}


def stem_token(token: str) -> str:
    """Apply lightweight, reversible-friendly English suffix normalization."""
    if len(token) <= 3 or "." in token or "&" in token or token.isdigit():
        return token
    irregular = {
        "leaves": "leave",
        "children": "child",
        "wives": "wife",
        "cities": "city",
        "policies": "policy",
        "holidays": "holiday",
        "travelling": "travel",
        "traveling": "travel",
        "cancelled": "cancel",
        "cancelling": "cancel",
        "applying": "apply",
        "applied": "apply",
        "carrying": "carry",
        "carried": "carry",
        "married": "marriage",
        "resigning": "resign",
        "claiming": "claim",
        "claimed": "claim",
        "working": "work",
        "worked": "work",
        "damaged": "damage",
        "stolen": "steal",
        "lost": "lose",
    }
    if token in irregular:
        return irregular[token]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4 and not token.endswith(("ses", "xes", "ches", "shes")):
        return token[:-1]
    if token.endswith("s") and len(token) > 3 and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    return token


def normalize_text(text: str) -> str:
    """Normalize currency formatting and whitespace for indexing and matching."""
    cleaned = NUMBER_COMMA_RE.sub("", text).replace("₹", " ")
    return " ".join(cleaned.lower().split())


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize and lightly stem text while preserving section IDs and numbers."""
    norm = normalize_text(text)
    raw_tokens = TOKEN_RE.findall(norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        stemmed = stem_token(tok)
        if remove_stopwords and stemmed in STOPWORDS:
            continue
        tokens.append(stemmed)
    return tokens


@dataclass
class RetrievalResult:
    """Scored section returned by the hybrid retriever."""

    chunk: SectionChunk
    hybrid_score: float
    bm25_raw: float
    semantic_raw: float
    term_coverage: float
    matched_content_terms: int
    total_content_terms: int
    unseen_content_terms: int = 0


class BM25Index:
    """Lightweight Okapi BM25 index over tokenized section chunks."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = tokenized_docs
        self.n_docs = len(tokenized_docs)
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = sum(self.doc_lens) / self.n_docs if self.n_docs else 1.0
        self.doc_freqs: list[dict[str, int]] = []
        df: dict[str, int] = {}

        for doc in tokenized_docs:
            counts: dict[str, int] = {}
            for tok in doc:
                counts[tok] = counts.get(tok, 0) + 1
            self.doc_freqs.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1

        self.idf: dict[str, float] = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_query(self, query_tokens: list[str], weights: list[float] | None = None) -> np.ndarray:
        """Compute BM25 scores for all documents given query tokens and optional weights."""
        scores = np.zeros(self.n_docs, dtype=float)
        if not query_tokens or not self.n_docs:
            return scores
        if weights is None:
            weights = [1.0] * len(query_tokens)

        for tok, w in zip(query_tokens, weights):
            idf = self.idf.get(tok, 0.0)
            if idf <= 0.0:
                continue
            for idx, counts in enumerate(self.doc_freqs):
                tf = counts.get(tok, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[idx] / self.avgdl))
                scores[idx] += w * idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class HybridRetriever:
    """Combines BM25 lexical search with TF-IDF + LSA semantic similarity."""

    def __init__(
        self,
        chunks: list[SectionChunk],
        abbreviations: dict[str, tuple[str, str | None]] | None = None,
    ) -> None:
        # Exclude superseded (Appendix A) sections from active policy retrieval.
        self.active_chunks = [c for c in chunks if not c.is_superseded]
        self.abbreviations = abbreviations or {}
        self._chunk_token_sets: list[set[str]] = []

        bm25_docs: list[list[str]] = []
        semantic_texts: list[str] = []

        for chunk in self.active_chunks:
            # Weight headings slightly higher in BM25 so title matches rank cleanly.
            heading_tokens = tokenize(chunk.heading)
            body_tokens = tokenize(chunk.searchable_text)
            doc_tokens = heading_tokens + heading_tokens + body_tokens
            bm25_docs.append(doc_tokens)
            self._chunk_token_sets.append(set(doc_tokens))
            semantic_texts.append(normalize_text(f"{chunk.heading}\n{chunk.heading}\n{chunk.searchable_text}"))

        self.bm25 = BM25Index(bm25_docs)

        # Build word + subword TF-IDF and dense LSA vectors (100% offline).
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=2 if len(semantic_texts) > 2 else 1,
        )

        if semantic_texts:
            w_mat = self.word_vec.fit_transform(semantic_texts)
            c_mat = self.char_vec.fit_transform(semantic_texts)
            self.tfidf_matrix = hstack([w_mat * 0.7, c_mat * 0.3]).tocsr()
            self.tfidf_norm = Normalizer(copy=False).fit_transform(self.tfidf_matrix)

            n_comp = min(64, max(2, len(semantic_texts) - 1))
            if self.tfidf_norm.shape[1] > n_comp and len(semantic_texts) > 3:
                self.svd: TruncatedSVD | None = TruncatedSVD(n_components=n_comp, random_state=42)
                self.lsa_norm = Normalizer(copy=False).fit_transform(self.svd.fit_transform(self.tfidf_norm))
            else:
                self.svd = None
                self.lsa_norm = None
        else:
            self.tfidf_matrix = None
            self.tfidf_norm = None
            self.svd = None
            self.lsa_norm = None

    def expand_query(self, query: str) -> tuple[str, list[str], list[str], list[float]]:
        """Expand abbreviations from Appendix B and general HR synonyms.

        Returns (expanded_text, weighted_tokens, original_content_tokens, token_weights).
        """
        norm_q = normalize_text(query)
        # Treat interrogative "how long" as duration and "time off" as leave.
        cleaned_q = re.sub(r"\bhow\s+long\b", "duration", norm_q)
        cleaned_q = re.sub(r"\btime\s+off\b", "leave", cleaned_q)
        cleaned_q = re.sub(r"\bwork(?:ing)?\s+remotely\b", "work from home", cleaned_q)
        orig_tokens = tokenize(cleaned_q, remove_stopwords=True)
        # Keep non-"duration" original tokens for strict answerability coverage when other tokens exist.
        coverage_tokens = [t for t in orig_tokens if t != "duration"] or orig_tokens
        expanded_parts = [cleaned_q]

        weighted_tokens = list(orig_tokens)
        weights = [1.0] * len(orig_tokens)

        # Expand Appendix B abbreviations dynamically (e.g. EL -> earned leave).
        raw_words = TOKEN_RE.findall(cleaned_q)
        for word in raw_words:
            if word in self.abbreviations:
                expansion, _ = self.abbreviations[word]
                expanded_parts.append(expansion)
                for etok in tokenize(expansion, remove_stopwords=True):
                    if etok not in weighted_tokens:
                        weighted_tokens.append(etok)
                        weights.append(0.85)

        # Expand general English HR synonyms with lower weight than exact user words.
        for phrase, syn in HR_SYNONYMS.items():
            if re.search(rf"\b{re.escape(phrase)}\b", cleaned_q):
                expanded_parts.append(syn)
                for stok in tokenize(syn, remove_stopwords=True):
                    if stok not in weighted_tokens:
                        weighted_tokens.append(stok)
                        weights.append(0.55)

        return " ".join(expanded_parts), weighted_tokens, coverage_tokens, weights

    def _compute_term_coverage(
        self, chunk_idx: int, orig_tokens: list[str], query_norm: str
    ) -> tuple[float, int, int, int]:
        """Measure how well the chunk covers user content terms and count handbook-unseen terms."""
        if not orig_tokens:
            return 0.0, 0, 0, 0
        chunk_tokens = self._chunk_token_sets[chunk_idx]
        matched = 0
        unseen = 0
        total_weight = 0.0
        matched_weight = 0.0

        for tok in orig_tokens:
            in_handbook = tok in self.bm25.idf
            idf = self.bm25.idf.get(tok, math.log(1.0 + self.bm25.n_docs + 0.5))
            total_weight += idf
            if tok in chunk_tokens:
                matched += 1
                matched_weight += idf
                continue
            syn_hit = False
            syn_in_handbook = False
            if tok in self.abbreviations:
                exp_tokens = tokenize(self.abbreviations[tok][0], remove_stopwords=True)
                syn_in_handbook = any(et in self.bm25.idf for et in exp_tokens)
                if any(et in chunk_tokens for et in exp_tokens):
                    syn_hit = True
            if not syn_hit:
                for phrase, syn in HR_SYNONYMS.items():
                    if tok in tokenize(phrase, remove_stopwords=True) and re.search(rf"\b{re.escape(phrase)}\b", query_norm):
                        syn_tokens = tokenize(syn, remove_stopwords=True)
                        if any(st in self.bm25.idf for st in syn_tokens):
                            syn_in_handbook = True
                        if any(st in chunk_tokens for st in syn_tokens):
                            syn_hit = True
                            break
            if syn_hit:
                matched += 1
                matched_weight += idf * 0.85
            elif not in_handbook and not syn_in_handbook:
                unseen += 1

        coverage = matched_weight / total_weight if total_weight > 0 else 0.0
        return coverage, matched, len(orig_tokens), unseen

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Retrieve top_k active sections ranked by hybrid BM25 + semantic score."""
        if not self.active_chunks:
            return []

        query_norm = normalize_text(query)
        expanded_text, weighted_tokens, orig_tokens, weights = self.expand_query(query)

        # 1. Sparse BM25 score
        bm25_raw = self.bm25.score_query(weighted_tokens, weights=weights)
        bm25_max = float(np.max(bm25_raw)) if len(bm25_raw) else 0.0
        bm25_norm = bm25_raw / bm25_max if bm25_max > 0 else np.zeros_like(bm25_raw)

        # 2. Dense semantic score (word+char TF-IDF + LSA)
        q_w = self.word_vec.transform([expanded_text])
        q_c = self.char_vec.transform([expanded_text])
        q_tfidf = Normalizer(copy=False).transform(hstack([q_w * 0.7, q_c * 0.3]))
        tfidf_cos = (self.tfidf_norm @ q_tfidf.T).toarray().ravel()

        if self.svd is not None and self.lsa_norm is not None:
            q_lsa = Normalizer(copy=False).transform(self.svd.transform(q_tfidf))
            lsa_cos = (self.lsa_norm @ q_lsa.T).ravel()
            semantic_raw = 0.65 * tfidf_cos + 0.35 * np.maximum(lsa_cos, 0.0)
        else:
            semantic_raw = tfidf_cos

        sem_max = float(np.max(semantic_raw)) if len(semantic_raw) else 0.0
        sem_norm = semantic_raw / sem_max if sem_max > 0 else np.zeros_like(semantic_raw)

        # 3. Direct section number boost (e.g. "What is section 7.3?")
        mentioned_sids = {m.upper() for m in SECTION_ID_RE.findall(query)}
        # Penalize pure B.1 abbreviations chunk for policy questions unless user asks what an acronym means.
        asks_definition = bool(re.search(r"\b(stand for|mean|abbreviation|full form)\b", query_norm))
        # Dynamic canonical section boost from Appendix B (e.g. "work from home" / "wfh" -> 5.1).
        cleaned_q_norm = re.sub(r"\bwork(?:ing)?\s+remotely\b", "work from home", query_norm)
        canonical_boost_sids: set[str] = set()
        raw_q_words = set(TOKEN_RE.findall(cleaned_q_norm))
        for abbr, (expansion, target_sid) in self.abbreviations.items():
            if target_sid and (
                abbr in raw_q_words or re.search(rf"\b{re.escape(expansion.lower())}\b", cleaned_q_norm)
            ):
                canonical_boost_sids.add(target_sid.upper())

        results: list[RetrievalResult] = []
        weighted_q_set = set(weighted_tokens)
        for idx, chunk in enumerate(self.active_chunks):
            hybrid = 0.58 * float(bm25_norm[idx]) + 0.42 * float(sem_norm[idx])
            title_tokens = tokenize(chunk.title, remove_stopwords=True)
            if title_tokens:
                title_hits = sum(1 for t in title_tokens if t in weighted_q_set)
                if title_hits > 0:
                    recall = title_hits / len(title_tokens)
                    hybrid += 0.22 * recall
                    if title_hits == len(title_tokens) and len(title_tokens) >= 2:
                        hybrid += 0.15
            if chunk.section_id.upper() in mentioned_sids:
                hybrid += 0.85
            if chunk.section_id.upper() in canonical_boost_sids and semantic_raw[idx] >= 0.15:
                hybrid += 0.25
            if chunk.is_reference_only and not asks_definition:
                hybrid *= 0.35

            cov, matched_cnt, total_cnt, unseen_cnt = self._compute_term_coverage(idx, orig_tokens, query_norm)
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    hybrid_score=hybrid,
                    bm25_raw=float(bm25_raw[idx]),
                    semantic_raw=float(semantic_raw[idx]),
                    term_coverage=cov,
                    matched_content_terms=matched_cnt,
                    total_content_terms=total_cnt,
                    unseen_content_terms=unseen_cnt,
                )
            )

        results.sort(key=lambda r: r.hybrid_score, reverse=True)
        return results[:top_k]
