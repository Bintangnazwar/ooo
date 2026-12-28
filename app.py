"""
Kompas News Retrieval System
=============================
Aplikasi Streamlit untuk temu kembali informasi (Information Retrieval) berita
Kompas TV dengan dukungan:
1. Dashboard ringkasan, klasifikasi kategori tematik otomatis, & distribusi dataset.
2. Pencarian berita (TF-IDF + Cosine Similarity, Okapi BM25, Hybrid, Semua Metode)
   dengan deteksi kecocokan identik/frasa serta highlight cuplikan.
3. Perbandingan metode (tabel ranking berdampingan, irisan dokumen, korelasi rank,
   waktu eksekusi, dan grafik skor).
4. Eksplorasi dataset, audit kualitas data (missing value, duplikasi), filter, dan ekspor CSV.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================================================================
# 1. KONFIGURASI APLIKASI & KONSTANTA
# ==============================================================================

st.set_page_config(
    page_title="Kompas News Retrieval",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset_crawling_ir.csv"
CSS_PATH = BASE_DIR / "assets" / "style.css"

TEXT_COLUMN_KEYWORDS = ("isi_berita", "isi berita", "content", "berita", "teks", "artikel")
TITLE_COLUMN_KEYWORDS = ("judul", "title", "headline")
URL_COLUMN_KEYWORDS = ("url", "link", "tautan")
DATE_COLUMN_KEYWORDS = ("tanggal", "date", "waktu", "published")
CATEGORY_COLUMN_KEYWORDS = ("kategori", "category", "kanal", "rubrik")
META_COLUMN_KEYWORDS = ("url", "tanggal", "kategori", "id", "link")

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "sebagai", "dalam", "atau", "juga", "tidak", "akan", "oleh", "karena",
    "telah", "dapat", "saat", "bagi", "bahwa", "ia", "mereka", "kita", "kami",
    "lebih", "sudah", "masih", "ada", "pun", "nya", "hal", "para", "secara",
}

CATEGORY_RULES: dict[str, tuple[str, ...]] = {
    "Ekonomi": (
        "ekonomi", "inflasi", "rupiah", "bank", "saham", "ihsg", "apbn",
        "pajak", "impor", "ekspor", "bisnis", "investasi", "harga", "bbm", "umkm",
    ),
    "Politik": (
        "politik", "pemilu", "pilkada", "dpr", "mpr", "partai", "presiden", "prabowo",
        "menteri", "kabinet", "koalisi", "kongres", "pemerintah", "parlemen", "gubernur",
    ),
    "Hukum & Kriminal": (
        "hukum", "polisi", "polda", "kpk", "kejaksaan", "pengadilan", "sidang",
        "tersangka", "korupsi", "kasus", "penjara", "vonis", "kecelakaan", "narkoba",
    ),
    "Internasional": (
        "internasional", "amerika", "china", "tiongkok", "gaza", "israel",
        "rusia", "ukraina", "pbb", "asean", "global", "luar negeri", "trump",
    ),
    "Teknologi": (
        "teknologi", "kecerdasan buatan", "digital", "siber", "aplikasi",
        "internet", "startup", "perangkat", "media sosial",
    ),
    "Olahraga": (
        "olahraga", "sepak bola", "timnas", "liga", "fifa", "bulu tangkis",
        "motogp", "atlet", "pertandingan", "juara", "piala",
    ),
    "Kesehatan": (
        "kesehatan", "rumah sakit", "dokter", "penyakit", "virus", "vaksin",
        "bpjs", "obat", "pasien", "stunting", "gizi",
    ),
    "Sosial & Lingkungan": (
        "banjir", "gempa", "cuaca", "bmkg", "lingkungan", "hutan", "pendidikan",
        "sekolah", "mahasiswa", "masyarakat", "budaya", "wisata",
    ),
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class CorpusSchema:
    """Menyimpan pemetaan nama kolom dataset yang terdeteksi otomatis."""

    title_col: str | None
    body_col: str | None
    url_col: str | None
    date_col: str | None
    category_col: str | None


@dataclass
class SearchHit:
    """Representasi satu hasil pencarian beserta skor dan metadata kecocokan."""

    doc_index: int
    score: float
    method: str
    exact_title_match: bool
    exact_phrase_match: bool
    matched_terms: list[str]


# ==============================================================================
# 2. UTILITAS PEMUATAN CSS, DATA & PREPROCESSING TEKS
# ==============================================================================

def load_css(css_path: Path) -> None:
    """Memuat file CSS eksternal jika tersedia."""
    if css_path.exists():
        css_content = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def compute_file_fingerprint(path: Path) -> tuple[str, int, int]:
    """Membuat sidik jari file untuk invalidasi cache otomatis saat CSV berubah."""
    if not path.exists():
        return ("missing", 0, 0)
    stat = path.stat()
    return (str(path), int(stat.st_size), int(stat.st_mtime_ns))


@st.cache_data(show_spinner="Memuat dataset berita...")
def load_data(csv_path: Path, fingerprint: tuple[str, int, int]) -> pd.DataFrame:
    """Membaca dataset CSV dengan penanganan encoding yang aman."""
    _ = fingerprint
    if not csv_path.exists():
        return pd.DataFrame()

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    return pd.read_csv(csv_path, encoding="utf-8", errors="replace")


def find_column(dataframe: pd.DataFrame, keywords: str | tuple[str, ...]) -> str | None:
    """Mencari nama kolom pertama yang cocok dengan salah satu kata kunci."""
    if dataframe.empty:
        return None
    keys = (keywords,) if isinstance(keywords, str) else keywords
    normalized_keys = tuple(k.lower() for k in keys)
    for col in dataframe.columns:
        col_lower = str(col).lower()
        if any(key in col_lower for key in normalized_keys):
            return col
    return None


def detect_corpus_schema(dataframe: pd.DataFrame) -> CorpusSchema:
    """Mendeteksi kolom judul, isi berita, URL, tanggal, dan kategori."""
    return CorpusSchema(
        title_col=find_column(dataframe, TITLE_COLUMN_KEYWORDS),
        body_col=find_column(dataframe, TEXT_COLUMN_KEYWORDS),
        url_col=find_column(dataframe, URL_COLUMN_KEYWORDS),
        date_col=find_column(dataframe, DATE_COLUMN_KEYWORDS),
        category_col=find_column(dataframe, CATEGORY_COLUMN_KEYWORDS),
    )


def normalize_text(text: Any) -> str:
    """Normalisasi teks ke lowercase dan rapikan spasi berlebih."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def tokenize(text: Any, remove_stopwords: bool = False) -> list[str]:
    """Tokenisasi alfanumerik sederhana dengan opsi penghapusan stopword."""
    tokens = TOKEN_PATTERN.findall(normalize_text(text))
    if remove_stopwords:
        filtered = [t for t in tokens if t not in STOPWORDS_ID and len(t) > 1]
        return filtered if filtered else tokens
    return tokens


def classify_news_category(row: pd.Series, schema: CorpusSchema) -> str:
    """Mengklasifikasikan berita ke kategori tematik (Ekonomi, Politik, dll.)."""
    title_text = str(row[schema.title_col]) if schema.title_col and pd.notna(row[schema.title_col]) else ""
    body_text = str(row[schema.body_col]) if schema.body_col and pd.notna(row[schema.body_col]) else ""
    combined = normalize_text(f"{title_text} {title_text} {body_text[:1200]}")

    scores: dict[str, int] = {}
    for category, keywords in CATEGORY_RULES.items():
        score = sum(len(re.findall(rf"\b{re.escape(kw)}\b", combined)) for kw in keywords)
        if score > 0:
            scores[category] = score

    if scores:
        return max(scores, key=lambda k: scores[k])

    if schema.category_col and pd.notna(row[schema.category_col]):
        raw_cat = str(row[schema.category_col]).strip()
        if raw_cat and raw_cat.lower() not in {"nan", "none", "tidak diketahui"}:
            return raw_cat.title()

    return "Umum"


@st.cache_data(show_spinner="Mengelompokkan kategori berita...")
def build_category_series(dataframe: pd.DataFrame, fingerprint: tuple[str, int, int]) -> pd.Series:
    """Menghasilkan Series kategori tematik untuk seluruh baris dataset."""
    _ = fingerprint
    if dataframe.empty:
        return pd.Series(dtype=str)
    local_schema = detect_corpus_schema(dataframe)
    return dataframe.apply(lambda r: classify_news_category(r, local_schema), axis=1)


def count_total_words(dataframe: pd.DataFrame, schema: CorpusSchema) -> int:
    """Menghitung total kata pada kolom teks berita."""
    if dataframe.empty:
        return 0

    text_cols: list[str] = []
    if schema.title_col:
        text_cols.append(schema.title_col)
    if schema.body_col and schema.body_col not in text_cols:
        text_cols.append(schema.body_col)

    if not text_cols:
        text_cols = [
            col for col in dataframe.select_dtypes(include="object").columns
            if not any(word in str(col).lower() for word in META_COLUMN_KEYWORDS)
        ]

    total = 0
    for col in text_cols:
        total += dataframe[col].fillna("").astype(str).str.split().str.len().sum()
    return int(total)


def highlight_query(text: str, query: str, max_len: int = 340) -> str:
    """Membuat cuplikan teks aman HTML dan menyorot istilah query."""
    raw = str(text or "").strip()
    if not raw:
        return ""

    lower_raw = raw.lower()
    lower_q = normalize_text(query)

    start = 0
    if lower_q and lower_q in lower_raw:
        pos = lower_raw.find(lower_q)
        start = max(0, pos - 90)
    else:
        terms = [t for t in tokenize(query, remove_stopwords=True) if len(t) >= 3]
        for term in terms:
            pos = lower_raw.find(term)
            if pos != -1:
                start = max(0, pos - 90)
                break

    snippet = raw[start : start + max_len].strip()
    if start > 0:
        snippet = "..." + snippet
    if start + max_len < len(raw):
        snippet = snippet + "..."

    safe_snippet = (
        snippet.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )

    terms_to_highlight = sorted(
        {re.escape(t) for t in tokenize(query, remove_stopwords=False) if len(t) >= 2},
        key=len,
        reverse=True,
    )
    if terms_to_highlight:
        pattern = re.compile(r"\b(" + "|".join(terms_to_highlight) + r")\b", re.IGNORECASE)
        safe_snippet = pattern.sub(r"<mark class='hit-mark'>\1</mark>", safe_snippet)

    return safe_snippet


# ==============================================================================
# 3. MESIN PENCARIAN: TF-IDF + COSINE SIMILARITY & OKAPI BM25
# ==============================================================================

@st.cache_resource(show_spinner="Membangun indeks TF-IDF & BM25...")
def build_search_index(
    dataframe: pd.DataFrame,
    fingerprint: tuple[str, int, int],
    use_stopwords: bool = False,
) -> dict[str, Any] | None:
    """Membangun indeks TF-IDF unigram+bigram dan statistik Okapi BM25."""
    _ = fingerprint
    if dataframe.empty:
        return None

    schema = detect_corpus_schema(dataframe)
    n_docs = len(dataframe)

    titles = (
        dataframe[schema.title_col].fillna("").astype(str)
        if schema.title_col
        else pd.Series([""] * n_docs, index=dataframe.index)
    )
    bodies = (
        dataframe[schema.body_col].fillna("").astype(str)
        if schema.body_col
        else pd.Series([""] * n_docs, index=dataframe.index)
    )

    titles_norm = [normalize_text(t) for t in titles]
    bodies_norm = [normalize_text(b) for b in bodies]
    weighted_corpus = [f"{t} {t} {t} {b}".strip() for t, b in zip(titles_norm, bodies_norm)]

    stop_words_arg = list(STOPWORDS_ID) if use_stopwords else None
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words=stop_words_arg,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(weighted_corpus)

    tokenized_docs = [tokenize(doc, remove_stopwords=use_stopwords) for doc in weighted_corpus]
    doc_lens = np.array([len(tokens) for tokens in tokenized_docs], dtype=np.float64)
    avgdl = float(doc_lens.mean()) if n_docs > 0 and doc_lens.mean() > 0 else 1.0

    df_counts: dict[str, int] = {}
    doc_term_freqs: list[dict[str, int]] = []
    for tokens in tokenized_docs:
        tf_map: dict[str, int] = {}
        for tok in tokens:
            tf_map[tok] = tf_map.get(tok, 0) + 1
        doc_term_freqs.append(tf_map)
        for tok in tf_map:
            df_counts[tok] = df_counts.get(tok, 0) + 1

    return {
        "schema": schema,
        "n_docs": n_docs,
        "titles_norm": titles_norm,
        "bodies_norm": bodies_norm,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "doc_term_freqs": doc_term_freqs,
        "doc_lens": doc_lens,
        "avgdl": avgdl,
        "df_counts": df_counts,
        "use_stopwords": use_stopwords,
    }


def _compute_exact_boosts(
    index: dict[str, Any],
    query: str,
    boost_exact: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Menghitung flag kecocokan identik judul, frasa, dan array bonus skor."""
    n_docs = index["n_docs"]
    q_norm = normalize_text(query)
    titles_norm = index["titles_norm"]
    bodies_norm = index["bodies_norm"]

    exact_title = np.zeros(n_docs, dtype=bool)
    exact_phrase = np.zeros(n_docs, dtype=bool)
    bonus = np.zeros(n_docs, dtype=np.float64)

    if not q_norm or not boost_exact:
        return exact_title, exact_phrase, bonus

    for i in range(n_docs):
        t = titles_norm[i]
        b = bodies_norm[i]
        if t == q_norm:
            exact_title[i] = True
            exact_phrase[i] = True
            bonus[i] += 0.50
        elif q_norm in t:
            exact_phrase[i] = True
            bonus[i] += 0.25
        elif q_norm in b:
            exact_phrase[i] = True
            bonus[i] += 0.10

    return exact_title, exact_phrase, bonus


def search_tfidf(
    index: dict[str, Any],
    query: str,
    top_k: int = 10,
    boost_exact: bool = True,
    category_filter: str | None = None,
    df_categories: pd.Series | None = None,
) -> tuple[list[SearchHit], float]:
    """Pencarian berbasis TF-IDF + Cosine Similarity."""
    t0 = time.perf_counter()
    q_terms = set(tokenize(query, remove_stopwords=index["use_stopwords"]))

    q_vec = index["vectorizer"].transform([query])
    base_scores = cosine_similarity(q_vec, index["tfidf_matrix"]).ravel()

    exact_title, exact_phrase, bonus = _compute_exact_boosts(index, query, boost_exact=boost_exact)
    final_scores = base_scores + bonus

    hits = _rank_hits(
        index=index,
        scores=final_scores,
        q_terms=q_terms,
        exact_title=exact_title,
        exact_phrase=exact_phrase,
        method_name="TF-IDF + Cosine",
        top_k=top_k,
        category_filter=category_filter,
        df_categories=df_categories,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return hits, elapsed_ms


def search_bm25(
    index: dict[str, Any],
    query: str,
    top_k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
    boost_exact: bool = True,
    category_filter: str | None = None,
    df_categories: pd.Series | None = None,
) -> tuple[list[SearchHit], float]:
    """Pencarian berbasis Okapi BM25."""
    t0 = time.perf_counter()
    q_tokens = tokenize(query, remove_stopwords=index["use_stopwords"])
    q_terms = set(q_tokens)

    n_docs = index["n_docs"]
    avgdl = index["avgdl"]
    doc_lens = index["doc_lens"]
    df_counts = index["df_counts"]
    doc_term_freqs = index["doc_term_freqs"]

    scores = np.zeros(n_docs, dtype=np.float64)
    for term in q_terms:
        df_t = df_counts.get(term, 0)
        if df_t == 0:
            continue
        idf = math.log((n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0)
        for i in range(n_docs):
            tf = doc_term_freqs[i].get(term, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc_lens[i] / max(avgdl, 1.0)))
            scores[i] += idf * ((tf * (k1 + 1.0)) / denom)

    exact_title, exact_phrase, bonus = _compute_exact_boosts(index, query, boost_exact=boost_exact)
    final_scores = scores + (bonus * 10.0)

    hits = _rank_hits(
        index=index,
        scores=final_scores,
        q_terms=q_terms,
        exact_title=exact_title,
        exact_phrase=exact_phrase,
        method_name="BM25",
        top_k=top_k,
        category_filter=category_filter,
        df_categories=df_categories,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return hits, elapsed_ms


def search_hybrid(
    index: dict[str, Any],
    query: str,
    top_k: int = 10,
    alpha: float = 0.5,
    boost_exact: bool = True,
    category_filter: str | None = None,
    df_categories: pd.Series | None = None,
) -> tuple[list[SearchHit], float]:
    """Kombinasi normalisasi min-max antara TF-IDF Cosine dan BM25."""
    t0 = time.perf_counter()
    tfidf_hits, _ = search_tfidf(
        index, query, top_k=index["n_docs"], boost_exact=boost_exact,
        category_filter=category_filter, df_categories=df_categories,
    )
    bm25_hits, _ = search_bm25(
        index, query, top_k=index["n_docs"], boost_exact=boost_exact,
        category_filter=category_filter, df_categories=df_categories,
    )

    tfidf_map = {h.doc_index: h.score for h in tfidf_hits}
    bm25_map = {h.doc_index: h.score for h in bm25_hits}
    all_docs = set(tfidf_map) | set(bm25_map)

    if not all_docs:
        return [], (time.perf_counter() - t0) * 1000.0

    t_vals = np.array([tfidf_map.get(i, 0.0) for i in all_docs], dtype=np.float64)
    b_vals = np.array([bm25_map.get(i, 0.0) for i in all_docs], dtype=np.float64)

    t_norm = (t_vals - t_vals.min()) / (t_vals.max() - t_vals.min() + 1e-9)
    b_norm = (b_vals - b_vals.min()) / (b_vals.max() - b_vals.min() + 1e-9)

    combined_scores = np.zeros(index["n_docs"], dtype=np.float64)
    for idx_pos, doc_i in enumerate(all_docs):
        combined_scores[doc_i] = alpha * t_norm[idx_pos] + (1.0 - alpha) * b_norm[idx_pos]

    q_terms = set(tokenize(query, remove_stopwords=index["use_stopwords"]))
    exact_title, exact_phrase, _ = _compute_exact_boosts(index, query, boost_exact=boost_exact)

    hits = _rank_hits(
        index=index,
        scores=combined_scores,
        q_terms=q_terms,
        exact_title=exact_title,
        exact_phrase=exact_phrase,
        method_name="Hybrid (TF-IDF + BM25)",
        top_k=top_k,
        category_filter=category_filter,
        df_categories=df_categories,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return hits, elapsed_ms


def _rank_hits(
    index: dict[str, Any],
    scores: np.ndarray,
    q_terms: set[str],
    exact_title: np.ndarray,
    exact_phrase: np.ndarray,
    method_name: str,
    top_k: int,
    category_filter: str | None,
    df_categories: pd.Series | None,
) -> list[SearchHit]:
    """Mengurutkan indeks dokumen berdasarkan skor dan menyaring kategori jika dipilih."""
    order = np.argsort(scores)[::-1]
    hits: list[SearchHit] = []
    doc_term_freqs = index["doc_term_freqs"]

    for doc_i in order:
        score = float(scores[doc_i])
        if score <= 0.0:
            break

        if category_filter and category_filter != "Semua" and df_categories is not None:
            if str(df_categories.iloc[doc_i]) != category_filter:
                continue

        doc_terms = set(doc_term_freqs[doc_i].keys())
        matched = sorted(q_terms & doc_terms)

        hits.append(
            SearchHit(
                doc_index=int(doc_i),
                score=score,
                method=method_name,
                exact_title_match=bool(exact_title[doc_i]),
                exact_phrase_match=bool(exact_phrase[doc_i]),
                matched_terms=matched,
            )
        )
        if len(hits) >= top_k:
            break

    return hits


def compute_rank_correlation(hits_a: list[SearchHit], hits_b: list[SearchHit]) -> tuple[int, float, float]:
    """Menghitung irisan dokumen, Jaccard similarity, dan Spearman rank correlation."""
    map_a = {h.doc_index: rank for rank, h in enumerate(hits_a, start=1)}
    map_b = {h.doc_index: rank for rank, h in enumerate(hits_b, start=1)}

    common = sorted(set(map_a) & set(map_b))
    overlap = len(common)
    union = len(set(map_a) | set(map_b))
    jaccard = (overlap / union) if union > 0 else 0.0

    if overlap < 2:
        return overlap, jaccard, 0.0

    ranks_a = np.array([map_a[d] for d in common], dtype=np.float64)
    ranks_b = np.array([map_b[d] for d in common], dtype=np.float64)

    d_sq = np.sum((ranks_a - ranks_b) ** 2)
    n = float(overlap)
    spearman = 1.0 - (6.0 * d_sq) / (n * (n**2 - 1.0))
    return overlap, jaccard, float(spearman)


# ==============================================================================
# 4. KOMPONEN UI & RENDERING
# ==============================================================================

def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    status: str = "LOCAL SYSTEM"
) -> None:
    """Merender header halaman menggunakan komponen bawaan Streamlit."""

    st.caption(f"{eyebrow} | {status}")
    st.title(title)
    st.write(subtitle)
    st.divider()


def render_metric_card(title: str, value: str, icon: str, description: str) -> None:
    """Merender kartu metrik ringkasan."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">
                <span class="metric-icon">{icon}</span>
                <span class="metric-label">{title}</span>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Merender footer aplikasi."""
    st.markdown(
        """
        <div class="footer">
            KOMPAS NEWS RETRIEVAL · Information Retrieval Research Project
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_search_hits(
    dataframe: pd.DataFrame,
    schema: CorpusSchema,
    hits: list[SearchHit],
    query: str,
    score_label: str,
    cats_series: pd.Series | None = None,
) -> None:
    """Merender daftar kartu hasil pencarian beserta badge kecocokan identik."""
    if not hits:
        st.info(
            "Tidak ada artikel yang cocok dengan query tersebut. "
            "Coba kurangi kata kunci atau ubah filter kategori."
        )
        return

    for rank, hit in enumerate(hits, start=1):
        row = dataframe.iloc[hit.doc_index]
        title = (
            str(row[schema.title_col])
            if schema.title_col and pd.notna(row[schema.title_col])
            else f"Dokumen #{hit.doc_index}"
        )
        body = str(row[schema.body_col]) if schema.body_col and pd.notna(row[schema.body_col]) else ""
        if cats_series is not None and not cats_series.empty:
            category = str(cats_series.iloc[hit.doc_index])
        else:
            category = (
                str(row[schema.category_col])
                if schema.category_col and pd.notna(row[schema.category_col])
                else "-"
            )
        date_val = str(row[schema.date_col]) if schema.date_col and pd.notna(row[schema.date_col]) else "-"
        url_val = str(row[schema.url_col]) if schema.url_col and pd.notna(row[schema.url_col]) else ""

        badges: list[str] = []
        if hit.exact_title_match:
            badges.append("IDENTIK JUDUL")
        elif hit.exact_phrase_match:
            badges.append("COCOK FRASA")
        badge_text = " · ".join(f"[{b}]" for b in badges)

        with st.container(border=True):
            top_left, top_right = st.columns([5, 1.5])
            with top_left:
                st.markdown(f"**#{rank} · {title}** {badge_text}")
                st.caption(
                    f"{score_label}: `{hit.score:.4f}` · Kategori: `{category}` · "
                    f"Tanggal: `{date_val}` · Doc ID: `#{hit.doc_index}`"
                )
            with top_right:
                if url_val.startswith(("http://", "https://")):
                    st.link_button("Buka Artikel", url_val, use_container_width=True)

            if hit.matched_terms:
                st.caption("Term cocok: " + ", ".join(f"`{t}`" for t in hit.matched_terms[:10]))

            snippet_html = highlight_query(body, query)
            if snippet_html:
                st.markdown(f"<div class='result-snippet'>{snippet_html}</div>", unsafe_allow_html=True)


# ==============================================================================
# 5. INISIALISASI STATE & DATA
# ==============================================================================

load_css(CSS_PATH)
file_fingerprint = compute_file_fingerprint(DATA_PATH)
df = load_data(DATA_PATH, file_fingerprint)
schema = detect_corpus_schema(df)
cats_series = build_category_series(df, file_fingerprint)

st.session_state.setdefault("total_search", 0)
st.session_state.setdefault("search_history", [])
st.session_state.setdefault("last_query", "")
st.session_state.setdefault("last_method", "TF-IDF + Cosine Similarity")
st.session_state.setdefault("last_top_k", 10)
st.session_state.setdefault("last_category", "Semua")
st.session_state.setdefault("last_stopwords", False)
st.session_state.setdefault("last_boost_exact", True)


# ==============================================================================
# 6. SIDEBAR NAVIGASI
# ==============================================================================

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">K</div>
            <div>
                <div class="brand-name">KOMPAS NEWS</div>
                <div class="brand-subtitle">Retrieval System</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-line"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-heading">MENU UTAMA</div>', unsafe_allow_html=True)

    menu = st.radio(
        "Navigasi",
        ["Dashboard", "Pencarian Berita", "Perbandingan Metode", "Dataset"],
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-line"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-method">
            <div class="sidebar-heading">METODE SISTEM</div>
            <p>TF-IDF + Cosine Similarity</p>
            <p>Okapi BM25</p>
            <p>Hybrid Ranking</p>
        </div>
        <div class="sidebar-footer">
            Information Retrieval<br>
            Research Project
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 7. HALAMAN: DASHBOARD
# ==============================================================================

if menu == "Dashboard":
    render_page_header(
        eyebrow="INFORMATION RETRIEVAL SYSTEM",
        title="KOMPAS NEWS RETRIEVAL",
        subtitle="Dashboard pencarian dan analisis berita nasional Kompas TV.",
        status="INDEX READY" if not df.empty else "NO DATASET",
    )

    st.markdown(
        """
        <div class="hero">
            <div class="hero-content">
                <div class="hero-tag">NEWS INTELLIGENCE PLATFORM</div>
                <h2>Temukan Informasi Berita<br>Lebih Cepat dan Relevan.</h2>
                <p>
                    Sistem temu kembali informasi untuk mencari,
                    mengukur relevansi, dan membandingkan artikel
                    berita menggunakan algoritma Information Retrieval.
                </p>
            </div>
            <div class="hero-symbol">NEWS<br>SEARCH</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Ringkasan Dataset</div>', unsafe_allow_html=True)

    article_count = len(df)
    total_words = count_total_words(df, schema)
    unique_categories = int(cats_series.nunique(dropna=True)) if not cats_series.empty else 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Total Artikel", f"{article_count:,}", "▤", "Jumlah dokumen berita")
    with col2:
        render_metric_card("Total Kata", f"{total_words:,}", "Aa", "Kata dalam judul & isi")
    with col3:
        render_metric_card("Kategori Tematik", f"{unique_categories:,}", "⌕", "Ekonomi, Politik, dll.")
    with col4:
        render_metric_card("Total Pencarian", f"{st.session_state.total_search:,}", "↗", "Pencarian selama sesi")

    st.markdown('<div class="section-heading">Analisis Dataset</div>', unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.markdown("#### Distribusi Artikel per Bulan")
            if schema.date_col and not df.empty:
                dates = pd.to_datetime(df[schema.date_col], errors="coerce")
                monthly = dates.dropna().dt.to_period("M").astype(str).value_counts().sort_index()
                if not monthly.empty:
                    st.bar_chart(monthly)
                else:
                    st.info("Format tanggal belum dapat dibaca.")
            else:
                st.info("Kolom tanggal belum tersedia pada dataset.")

    with right:
        with st.container(border=True):
            st.markdown("#### Kategori Berita")
            if not df.empty and not cats_series.empty:
                st.bar_chart(cats_series.value_counts())
            else:
                st.info("Kolom kategori belum tersedia pada dataset.")

    st.markdown('<div class="section-heading">Metode Information Retrieval</div>', unsafe_allow_html=True)

    method_data = [
        (
            "01",
            "TF-IDF",
            "Term Frequency - Inverse Document Frequency",
            "Membobotkan unigram & bigram berdasarkan frekuensi lokal dan keunikan global, lalu diukur dengan Cosine Similarity.",
        ),
        (
            "02",
            "Cosine Similarity",
            "Vector Space Model",
            "Mengukur sudut kemiripan antara vektor query dan vektor dokumen berita, diperkuat oleh deteksi judul/frasa identik.",
        ),
        (
            "03",
            "BM25",
            "Best Matching 25 (Okapi)",
            "Menghitung relevansi probabilistik dengan saturasi TF dan normalisasi panjang dokumen (k1=1.5, b=0.75).",
        ),
    ]

    cols = st.columns(3)
    for col, (number, title, subtitle, description) in zip(cols, method_data):
        with col:
            st.markdown(
                f"""
                <div class="method-card">
                    <div class="method-number">{number}</div>
                    <h3>{title}</h3>
                    <div class="method-subtitle">{subtitle}</div>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.search_history:
        st.markdown('<div class="section-heading">Riwayat Pencarian Terakhir</div>', unsafe_allow_html=True)
        hist_df = pd.DataFrame(st.session_state.search_history[-10:][::-1])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

    render_footer()


# ==============================================================================
# 8. HALAMAN: PENCARIAN BERITA
# ==============================================================================

elif menu == "Pencarian Berita":
    render_page_header(
        eyebrow="NEWS DISCOVERY",
        title="Pencarian Berita",
        subtitle="Cari artikel yang identik, mirip judul, atau relevan secara semantik/leksikal.",
        status="READY" if not df.empty else "NO DATA",
    )

    if df.empty:
        st.warning("Dataset belum ditemukan. Periksa file `data/dataset_crawling_ir.csv`.")
        render_footer()
        st.stop()

    category_options = ["Semua"]
    if not cats_series.empty:
        category_options += sorted(cats_series.dropna().astype(str).unique().tolist())

    method_options = ["TF-IDF + Cosine Similarity", "BM25", "Hybrid (TF-IDF + BM25)", "Semua Metode"]

    with st.form("search_form"):
        query = st.text_input(
            "Kata kunci atau judul berita",
            value=st.session_state.last_query,
            placeholder="Contoh: Prabowo Singgung Arti Politik dan Masa Depan Indonesia saat Hadiri Kongres",
        )

        c1, c2, c3 = st.columns([2, 1, 1.4])
        with c1:
            metode = st.selectbox(
                "Metode pencarian",
                method_options,
                index=method_options.index(st.session_state.last_method)
                if st.session_state.last_method in method_options
                else 0,
            )
        with c2:
            jumlah = st.selectbox(
                "Jumlah hasil",
                [5, 10, 20, 50],
                index=[5, 10, 20, 50].index(st.session_state.last_top_k)
                if st.session_state.last_top_k in [5, 10, 20, 50]
                else 1,
            )
        with c3:
            selected_cat = st.selectbox(
                "Filter kategori",
                category_options,
                index=category_options.index(st.session_state.last_category)
                if st.session_state.last_category in category_options
                else 0,
            )

        opt1, opt2, opt3 = st.columns([1.2, 1.2, 2.6])
        with opt1:
            boost_exact = st.checkbox("Boost judul/frasa identik", value=st.session_state.last_boost_exact)
        with opt2:
            use_stopwords = st.checkbox("Hapus stopword ID", value=st.session_state.last_stopwords)
        with opt3:
            alpha = st.slider("Bobot Hybrid (α TF-IDF)", min_value=0.1, max_value=0.9, value=0.5, step=0.1)

        submitted = st.form_submit_button("Cari Berita", type="primary")

    if submitted:
        q = query.strip()
        if not q:
            st.warning("Masukkan kata kunci atau judul berita terlebih dahulu.")
        else:
            st.session_state.total_search += 1
            st.session_state.last_query = q
            st.session_state.last_method = metode
            st.session_state.last_top_k = jumlah
            st.session_state.last_category = selected_cat
            st.session_state.last_boost_exact = boost_exact
            st.session_state.last_stopwords = use_stopwords

            st.session_state.search_history.append(
                {
                    "query": q,
                    "metode": metode,
                    "top_k": jumlah,
                    "kategori": selected_cat,
                }
            )

            index = build_search_index(df, file_fingerprint, use_stopwords=use_stopwords)
            active_cats = cats_series if not cats_series.empty else None

            if metode == "TF-IDF + Cosine Similarity":
                hits, elapsed = search_tfidf(
                    index, q, top_k=jumlah, boost_exact=boost_exact,
                    category_filter=selected_cat, df_categories=active_cats,
                )
                st.caption(f"Ditemukan **{len(hits)}** artikel dalam **{elapsed:.2f} ms**.")
                render_search_hits(df, schema, hits, q, "Cosine Score", active_cats)

            elif metode == "BM25":
                hits, elapsed = search_bm25(
                    index, q, top_k=jumlah, boost_exact=boost_exact,
                    category_filter=selected_cat, df_categories=active_cats,
                )
                st.caption(f"Ditemukan **{len(hits)}** artikel dalam **{elapsed:.2f} ms**.")
                render_search_hits(df, schema, hits, q, "BM25 Score", active_cats)

            elif metode == "Hybrid (TF-IDF + BM25)":
                hits, elapsed = search_hybrid(
                    index, q, top_k=jumlah, alpha=alpha, boost_exact=boost_exact,
                    category_filter=selected_cat, df_categories=active_cats,
                )
                st.caption(f"Ditemukan **{len(hits)}** artikel dalam **{elapsed:.2f} ms**.")
                render_search_hits(df, schema, hits, q, "Hybrid Score", active_cats)

            else:
                tfidf_hits, t_ms = search_tfidf(
                    index, q, top_k=jumlah, boost_exact=boost_exact,
                    category_filter=selected_cat, df_categories=active_cats,
                )
                bm25_hits, b_ms = search_bm25(
                    index, q, top_k=jumlah, boost_exact=boost_exact,
                    category_filter=selected_cat, df_categories=active_cats,
                )
                col_a, col_b = st.columns(2)
                with col_a:
                    st.subheader(f"TF-IDF + Cosine ({t_ms:.1f} ms)")
                    render_search_hits(df, schema, tfidf_hits, q, "Cosine", active_cats)
                with col_b:
                    st.subheader(f"BM25 ({b_ms:.1f} ms)")
                    render_search_hits(df, schema, bm25_hits, q, "BM25", active_cats)

    render_footer()


# ==============================================================================
# 9. HALAMAN: PERBANDINGAN METODE
# ==============================================================================

elif menu == "Perbandingan Metode":
    render_page_header(
        eyebrow="ALGORITHM ANALYSIS",
        title="Perbandingan Metode",
        subtitle="Bandingkan ranking, irisan dokumen, korelasi Spearman, dan latensi TF-IDF vs BM25.",
        status="BENCHMARK",
    )

    if df.empty:
        st.warning("Dataset belum ditemukan. Periksa file `data/dataset_crawling_ir.csv`.")
        render_footer()
        st.stop()

    with st.form("compare_form"):
        c_query, c_k, c_sw = st.columns([3, 1, 1.2])
        with c_query:
            cmp_query = st.text_input(
                "Query evaluasi",
                value=st.session_state.last_query or "ekonomi nasional inflasi",
                placeholder="Masukkan query untuk membandingkan TF-IDF dan BM25",
            )
        with c_k:
            cmp_k = st.selectbox("Top-K", [5, 10, 20], index=1)
        with c_sw:
            cmp_sw = st.checkbox("Hapus stopword ID", value=False)
        cmp_submit = st.form_submit_button("Bandingkan Algoritma", type="primary")

    if cmp_submit and cmp_query.strip():
        q = cmp_query.strip()
        index = build_search_index(df, file_fingerprint, use_stopwords=cmp_sw)

        tfidf_hits, t_ms = search_tfidf(index, q, top_k=cmp_k, boost_exact=True)
        bm25_hits, b_ms = search_bm25(index, q, top_k=cmp_k, boost_exact=True)
        overlap, jaccard, spearman = compute_rank_correlation(tfidf_hits, bm25_hits)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Irisan Top-K", f"{overlap}/{cmp_k}", "∩", "Dokumen muncul di keduanya")
        with m2:
            render_metric_card("Jaccard Overlap", f"{jaccard:.2f}", "≈", "Rasio irisan terhadap gabungan")
        with m3:
            render_metric_card("Spearman ρ", f"{spearman:.3f}", "ρ", "Korelasi urutan ranking")
        with m4:
            render_metric_card("Latency (T / B)", f"{t_ms:.1f}/{b_ms:.1f}ms", "⏱", "Waktu eksekusi TF-IDF & BM25")

        rows_cmp: list[dict[str, Any]] = []
        for i in range(max(len(tfidf_hits), len(bm25_hits))):
            t_hit = tfidf_hits[i] if i < len(tfidf_hits) else None
            b_hit = bm25_hits[i] if i < len(bm25_hits) else None
            rows_cmp.append(
                {
                    "Rank": i + 1,
                    "TF-IDF Doc": t_hit.doc_index if t_hit else None,
                    "TF-IDF Judul": str(df.iloc[t_hit.doc_index][schema.title_col])[:65] if t_hit and schema.title_col else "-",
                    "TF-IDF Score": round(t_hit.score, 4) if t_hit else None,
                    "BM25 Doc": b_hit.doc_index if b_hit else None,
                    "BM25 Judul": str(df.iloc[b_hit.doc_index][schema.title_col])[:65] if b_hit and schema.title_col else "-",
                    "BM25 Score": round(b_hit.score, 4) if b_hit else None,
                }
            )

        cmp_df = pd.DataFrame(rows_cmp)
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

        if not cmp_df.empty:
            with st.container(border=True):
                st.markdown("#### Grafik Skor per Peringkat")
                st.bar_chart(cmp_df.set_index("Rank")[["TF-IDF Score", "BM25 Score"]].fillna(0))

    render_footer()


# ==============================================================================
# 10. HALAMAN: DATASET & AUDIT KUALITAS
# ==============================================================================

elif menu == "Dataset":
    render_page_header(
        eyebrow="DATA MANAGEMENT",
        title="Dataset Berita",
        subtitle="Eksplorasi data, audit kualitas, penyaringan, dan ekspor CSV.",
        status=f"{len(df):,} ROWS" if not df.empty else "EMPTY",
    )

    if df.empty:
        st.warning("Dataset belum ditemukan. Periksa folder `data/dataset_crawling_ir.csv`.")
    else:
        filtered_df = df.copy()
        if not cats_series.empty:
            filtered_df["Kategori Tematik"] = cats_series

        f1, f2, f3 = st.columns([2.2, 1.2, 1])
        with f1:
            keyword = st.text_input("Filter kata kunci", placeholder="Cari judul atau isi berita...")
        with f2:
            cat_col_active = "Kategori Tematik" if "Kategori Tematik" in filtered_df.columns else schema.category_col
            if cat_col_active:
                options = ["Semua"] + sorted(filtered_df[cat_col_active].dropna().astype(str).unique().tolist())
                selected_cat = st.selectbox("Kategori", options)
            else:
                selected_cat = "Semua"
        with f3:
            row_limit = st.selectbox("Tampilkan baris", [50, 100, 250, 500, 1000], index=2)

        if selected_cat != "Semua" and cat_col_active:
            filtered_df = filtered_df[filtered_df[cat_col_active].astype(str) == selected_cat]

        if keyword.strip():
            kw = keyword.strip().lower()
            target_cols = [c for c in (schema.title_col, schema.body_col) if c is not None] or list(filtered_df.columns)
            mask = pd.Series(False, index=filtered_df.index)
            for col in target_cols:
                mask = mask | filtered_df[col].fillna("").astype(str).str.lower().str.contains(kw, regex=False)
            filtered_df = filtered_df[mask]

        duplicate_titles = int(df[schema.title_col].duplicated().sum()) if schema.title_col else 0
        missing_cells = int(df.isna().sum().sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Dataset", f"{len(df):,}")
        m2.metric("Hasil Filter", f"{len(filtered_df):,}")
        m3.metric("Duplikat Judul", f"{duplicate_titles:,}")
        m4.metric("Missing Cells", f"{missing_cells:,}")

        tab_table, tab_audit = st.tabs(["Tabel Data", "Audit Kolom & Missing Value"])

        with tab_table:
            st.dataframe(filtered_df.head(row_limit), use_container_width=True, height=460)
            st.download_button(
                "Download Dataset Hasil Filter (CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="dataset_kompas_filtered.csv",
                mime="text/csv",
            )

        with tab_audit:
            audit_rows = []
            for col in df.columns:
                non_null = int(df[col].notna().sum())
                null_cnt = int(df[col].isna().sum())
                null_pct = (null_cnt / len(df) * 100.0) if len(df) else 0.0
                audit_rows.append(
                    {
                        "Kolom": col,
                        "Tipe Data": str(df[col].dtype),
                        "Non-Null": non_null,
                        "Missing": null_cnt,
                        "Missing (%)": round(null_pct, 2),
                        "Unique": int(df[col].nunique(dropna=True)),
                    }
                )
            st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

    render_footer()