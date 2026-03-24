"""
Step 1(i) – Article Extraction & Normalisation
================================================
Reads SummerUniversityAlmanac.pdf, splits it into 12 individual articles
using the page boundaries from the Table of Contents, normalises each
article's text (lowercase, remove punctuation, collapse whitespace) and
saves each to articles/article_XX.txt.
"""

import os
import re
from pypdf import PdfReader

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------
PDF_PATH = "/Users/applei7/Downloads/SummerUniversityAlmanac.pdf"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "articles")

# Page numbers are the printed page numbers visible in the PDF footer.
# The PDF has 4 front-matter pages, so:
#   PDF page index = printed_page_number + 3   (0-indexed)
# Each tuple: (article_title_short, printed_start_page, printed_end_page)
ARTICLES = [
    ("globalization_and_system_approach",                      4,  12),
    ("geopolitical_position_v4_ukraine",                      13,  22),
    ("development_regional_policy_eu",                        23,  35),
    ("revitalization_brownfields_v4_cities",                  36,  44),
    ("regional_development_agencies_poland",                  45,  54),
    ("investment_regimes_ukraine",                            55,  62),
    ("how_much_do_borders_matter",                            63,  68),
    ("challenges_opportunities_migration",                    69,  83),
    ("slovakia_ukrainian_schengen_area",                      84, 101),
    ("field_trips_eastern_slovakia",                         102, 113),
    ("fall_in_love_with_przemysl",                           114, 119),
    ("exploring_lviv",                                       120, 125),
]

# Ligature characters used in this PDF's encoding.
# Each tuple: (ligature_char, ascii_replacement)
# replace_ligatures() handles both bare and space-padded variants automatically
# e.g. "brown Į eld" → "brownfield",  "migra Ɵ on" → "migration"
_LIGATURES = [
    ("Ɵ",  "ti"),    # tion/ti ligature
    ("Į",  "fi"),    # fi ligature
    ("ĩ",  "fi"),
    ("Ň",  "fl"),    # fl ligature
    ("ň",  "fl"),
    ("ī",  "ff"),    # ff ligature
    ("ĭ",  "ffi"),   # ffi ligature
    ("ŋ",  "ng"),    # occasional ng ligature
    ("Ÿ",  ""),      # drop decorative chars
    ("ƅ",  "b"),
    ("Ƅ",  ""),
    # Private-use Unicode ligatures
    ("\ufb00", "ff"),
    ("\ufb01", "fi"),
    ("\ufb02", "fl"),
    ("\ufb03", "ffi"),
    ("\ufb04", "ffl"),
    ("\ufb05", "st"),
    ("\ufb06", "st"),
]


def replace_ligatures(text: str) -> str:
    """
    Replace PDF ligature characters with plain ASCII.
    Also handles the common pattern where pypdf inserts a space either side of
    the ligature (e.g. 'brown Į eld' → 'brownfield').
    """
    # Hyphen line-break joins first (before other replacements)
    text = text.replace("-\n", "").replace("- \n", "")
    for lig, asc in _LIGATURES:
        # 1. space on both sides → no space (e.g. "brown Į eld" → "brownfield")
        text = text.replace(f" {lig} ", asc)
        # 2. space only before  (e.g. " Į elds")
        text = text.replace(f" {lig}",  asc)
        # 3. space only after   (e.g. "brownĮ ")
        text = text.replace(f"{lig} ",  asc)
        # 4. bare ligature with no surrounding spaces
        text = text.replace(lig, asc)
    return text


# Running header pattern present on (almost) every page
HEADER_RE = re.compile(
    r"Visegrad\s*[&\u0026]\s*Ukraine\s+Geographical\s+and\s+Regional\s+Policy\s+Summer\s+University\s*\d*",
    re.IGNORECASE,
)


def printed_to_index(printed_page: int) -> int:
    """Convert printed page number (as in footer) to 0-based PDF page index."""
    return printed_page + 3  # 4 front-matter pages adds offset of 3 after page 0


def extract_article_text(reader: PdfReader, start_printed: int, end_printed: int) -> str:
    """Concatenate raw text from a range of printed pages."""
    parts = []
    for printed in range(start_printed, end_printed + 1):
        idx = printed_to_index(printed)
        if idx < len(reader.pages):
            parts.append(reader.pages[idx].extract_text() or "")
    return "\n".join(parts)


def normalise(text: str) -> str:
    """
    Normalisation pipeline (Step 1-i):
      1. Fix PDF ligature characters → plain ASCII
      2. Remove running page header
      3. Convert to lowercase
      4. Remove punctuation (keep only letters, digits, whitespace)
      5. Collapse all whitespace to single spaces and strip
    """
    # 1. Fix ligatures
    text = replace_ligatures(text)
    # 2. Strip running header
    text = HEADER_RE.sub(" ", text)
    # 3. Lowercase
    text = text.lower()
    # 4. Remove punctuation / special characters (keep alphanumerics + space)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # 5. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    reader = PdfReader(PDF_PATH)
    print(f"PDF loaded: {len(reader.pages)} pages total")
    print(f"Extracting {len(ARTICLES)} articles → '{OUTPUT_DIR}'\n")

    for i, (slug, start_p, end_p) in enumerate(ARTICLES, start=1):
        raw_text = extract_article_text(reader, start_p, end_p)
        clean_text = normalise(raw_text)

        filename = f"article_{i:02d}_{slug}.txt"
        filepath = os.path.join(OUTPUT_DIR, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(clean_text)

        word_count = len(clean_text.split())
        print(f"  [{i:02d}] {filename}  ({word_count:,} words, pages {start_p}–{end_p})")

    print(f"\nDone. {len(ARTICLES)} article files saved to '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    main()