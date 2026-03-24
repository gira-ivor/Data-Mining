"""
Data Processing Assignment – Full TF-IDF Pipeline
===================================================
Reads the normalised article .txt files from 'articles/', then:

  Step 1(ii) : Compute Document Frequency (DF) and rank terms descending
  Step 2     : Remove stop words (Lecture 2 list)
  Step 3(i)  : Compute IDF = log(N / df_count) and rank terms descending
  Step 3(ii) : Compute TF-IDF per (term, document) and rank descending

Output files (all in the same directory as this script):
  DF_Results.txt      – terms in descending DF order
  IDF_Results.txt     – terms in descending IDF order
  TF_IDF_Results.txt  – submission file: terms in descending TF-IDF order
"""

import os
import re
import math
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
ARTICLES_DIR = os.path.join(SCRIPT_DIR, "articles")

# ---------------------------------------------------------------------------
# Stop words – Lecture 2 list
# ---------------------------------------------------------------------------
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "arent", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "cant",
    "cannot", "could", "couldnt", "did", "didnt", "do", "does", "doesnt",
    "doing", "dont", "down", "during", "each", "few", "for", "from",
    "further", "had", "hadnt", "has", "hasnt", "have", "havent", "having",
    "he", "hed", "hell", "hes", "her", "here", "heres", "hers", "herself",
    "him", "himself", "his", "how", "hows", "i", "id", "ill", "im", "ive",
    "if", "in", "into", "is", "isnt", "it", "its", "itself", "lets", "me",
    "more", "most", "mustnt", "my", "myself", "no", "nor", "not", "of",
    "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shant", "she", "shed",
    "shell", "shes", "should", "shouldnt", "so", "some", "such", "than",
    "that", "thats", "the", "their", "theirs", "them", "themselves", "then",
    "there", "theres", "these", "they", "theyd", "theyll", "theyre",
    "theyve", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "wasnt", "we", "wed", "well", "were", "weve",
    "werent", "what", "whats", "when", "whens", "where", "wheres", "which",
    "while", "who", "whos", "whom", "why", "whys", "with", "wont", "would",
    "wouldnt", "you", "youd", "youll", "youre", "youve", "your", "yours",
    "yourself", "yourselves",
    # domain-specific high-frequency non-informative words from PDF header
    "university", "visegrad", "ukraine", "geographical", "regional", "policy",
    "summer",
}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def tokenise(text: str) -> list[str]:
    """
    Lower-case the text, strip punctuation, split into tokens, and filter
    out stop words, purely-numeric tokens, and single-character artifacts.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return [
        t for t in tokens
        if t not in STOP_WORDS
        and not t.isdigit()
        and len(t) >= 2          # Remove single-char PDF encoding artifacts
    ]


# ---------------------------------------------------------------------------
# Step 1(ii) – Build document collection and compute DF
# ---------------------------------------------------------------------------
def load_and_compute_df(articles_dir: str):
    """
    Returns:
        documents   : dict  { filename -> list of tokens (after stop removal) }
        df_counts   : Counter { term -> number of documents containing term }
        total_docs  : int
    """
    documents = {}

    filenames = sorted(
        f for f in os.listdir(articles_dir) if f.endswith(".txt")
    )
    if not filenames:
        raise FileNotFoundError(
            f"No .txt files found in '{articles_dir}'.\n"
            "Run write_articles_txt.py first to extract articles from the PDF."
        )

    for filename in filenames:
        filepath = os.path.join(articles_dir, filename)
        with open(filepath, "r", encoding="utf-8") as fh:
            text = fh.read()
        documents[filename] = tokenise(text)

    total_docs = len(documents)

    # DF count: how many documents contain each term
    df_counts: Counter = Counter()
    for doc_tokens in documents.values():
        for term in set(doc_tokens):          # set → count doc only once
            df_counts[term] += 1

    return documents, df_counts, total_docs


# ---------------------------------------------------------------------------
# Step 3(i) – IDF
# ---------------------------------------------------------------------------
def compute_idf(df_counts: Counter, total_docs: int) -> dict[str, float]:
    """
    IDF(t) = log( N / df(t) )   [natural log, same as many IR textbooks]
    Higher IDF → rarer / more informative term.
    """
    return {term: math.log(total_docs / count)
            for term, count in df_counts.items()}


# ---------------------------------------------------------------------------
# Step 3(ii) – TF-IDF
# ---------------------------------------------------------------------------
def compute_tf_idf(documents: dict, idf_values: dict) -> list[dict]:
    """
    TF(t, d)     = raw count of t in document d
    TF-IDF(t, d) = TF(t, d) * IDF(t)

    Returns a list of records sorted by descending TF-IDF.
    """
    records = []
    for doc_name, tokens in documents.items():
        tf: Counter = Counter(tokens)
        for term, count in tf.items():
            idf = idf_values.get(term, 0.0)
            records.append({
                "term":     term,
                "document": doc_name,
                "tf":       count,
                "idf":      idf,
                "tf_idf":   count * idf,
            })
    records.sort(key=lambda r: r["tf_idf"], reverse=True)
    return records


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def write_df_results(df_counts: Counter, total_docs: int, path: str) -> None:
    """Step 1(ii) output – terms in descending Document Frequency order."""
    sorted_df = sorted(df_counts.items(), key=lambda x: x[1], reverse=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("Rank\tTerm\t\tDF_Count\tDF_Proportion\n")
        fh.write("-" * 60 + "\n")
        for rank, (term, count) in enumerate(sorted_df, start=1):
            df_prop = count / total_docs
            fh.write(f"{rank}\t{term:<25s}\t{count}\t\t{df_prop:.6f}\n")
    print(f"  DF results  → '{path}'  ({len(sorted_df):,} terms)")


def write_idf_results(idf_values: dict, path: str) -> None:
    """Step 3(i) output – terms in descending IDF order."""
    sorted_idf = sorted(idf_values.items(), key=lambda x: x[1], reverse=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("Rank\tTerm\t\tIDF\n")
        fh.write("-" * 50 + "\n")
        for rank, (term, idf) in enumerate(sorted_idf, start=1):
            fh.write(f"{rank}\t{term:<25s}\t{idf:.6f}\n")
    print(f"  IDF results → '{path}'  ({len(sorted_idf):,} terms)")


def write_tfidf_results(records: list[dict], path: str) -> None:
    """Step 3(ii) / submission output – (term, doc) pairs in descending TF-IDF."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("Rank\tTerm\t\tDocument\t\t\t\tTF\tIDF\t\tTF-IDF\n")
        fh.write("-" * 100 + "\n")
        for rank, r in enumerate(records, start=1):
            fh.write(
                f"{rank}\t{r['term']:<25s}\t{r['document']:<45s}"
                f"\t{r['tf']}\t{r['idf']:.6f}\t{r['tf_idf']:.6f}\n"
            )
    print(f"  TF-IDF results → '{path}'  ({len(records):,} entries)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  Data Processing Assignment – TF-IDF Pipeline")
    print("=" * 70)

    # ---- Step 1(ii) & 2: Load, tokenise, remove stop words, compute DF ----
    print("\n[Step 1 & 2] Loading articles and computing Document Frequencies …")
    documents, df_counts, total_docs = load_and_compute_df(ARTICLES_DIR)
    print(f"  Documents processed : {total_docs}")
    print(f"  Unique terms (vocab): {len(df_counts):,}")

    df_path    = os.path.join(SCRIPT_DIR, "DF_Results.txt")
    write_df_results(df_counts, total_docs, df_path)

    # ---- Step 3(i): IDF ----
    print("\n[Step 3(i)] Computing IDF …")
    idf_values = compute_idf(df_counts, total_docs)
    idf_path = os.path.join(SCRIPT_DIR, "IDF_Results.txt")
    write_idf_results(idf_values, idf_path)

    # ---- Step 3(ii): TF-IDF ----
    print("\n[Step 3(ii)] Computing TF-IDF …")
    tf_idf_records = compute_tf_idf(documents, idf_values)
    tfidf_path = os.path.join(SCRIPT_DIR, "TF_IDF_Results.txt")
    write_tfidf_results(tf_idf_records, tfidf_path)

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("  TOP 20 TERMS BY TF-IDF")
    print("=" * 70)
    print(f"  {'Rank':<5}  {'Term':<25}  {'Document':<45}  {'TF-IDF':>10}")
    print("  " + "-" * 92)
    for rank, r in enumerate(tf_idf_records[:20], start=1):
        print(f"  {rank:<5}  {r['term']:<25}  {r['document']:<45}  {r['tf_idf']:>10.4f}")

    print("\nAll done. Output files are in:", SCRIPT_DIR)


if __name__ == "__main__":
    main()