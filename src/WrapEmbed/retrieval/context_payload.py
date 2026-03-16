# retrieval/context_payload.py

import re
from typing import Any
from collections import Counter

from WrapEmbed.utils.tokens import count_tokens


def _as_int(x: Any) -> int | None:
    if isinstance(x, int):
        return x
    if isinstance(x, str) and x.isdigit():
        return int(x)
    return None

def filter_hits_by_distance_band(
    grouped: dict[str, list[Any]],
    *,
    per_source_keep: int = 2,
    max_sources: int = 6,
    band: float = 0.10,   # <-- tune this
) -> dict[str, list[Any]]:
    """
    Keep hits close to the best overall match.
    Assumes lower distance == better.
    """
    if not grouped:
        return {}

    # Find best overall distance
    best_overall = min(
        getattr(h, "distance", 1e9)
        for hits in grouped.values()
        for h in hits
    )

    cutoff = best_overall + band

    # Keep only sources that have at least one hit inside the band
    candidates: dict[str, list[Any]] = {}
    for sid, hits in grouped.items():
        close = [h for h in hits if getattr(h, "distance", 1e9) <= cutoff]
        if not close:
            continue
        close = sorted(close, key=lambda h: getattr(h, "distance", 1e9))[:per_source_keep]
        candidates[sid] = close

    # Limit number of sources (best-first)
    ranked = sorted(
        candidates.items(),
        key=lambda kv: min(getattr(h, "distance", 1e9) for h in kv[1]),
    )[:max_sources]

    return {sid: hits for sid, hits in ranked}



def build_context_payload_from_grouped(
    grouped: dict[str, list[Any]],
    *,
    max_context_tokens: int,
    reserve_tokens: int = 250,
    include_distances: bool = True,
    sort_within_source_by_chunk_index: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Build an LLM-ready context string from grouped query hits.

    Input:
        grouped: {source_id: [QueryHit, ...]} from Embedder.query_grouped().
        Each hit is expected to have: .id, .text, .distance, .metadata (dict).

    Output:
        (context_text, citations)
    """
    budget = max(0, max_context_tokens - max(0, reserve_tokens))
    used = 0

    blocks: list[str] = []
    citations: list[dict[str, Any]] = []

    # Dict order matters: Embedder.query_grouped() already ranks sources.
    for source_id, hits in grouped.items():
        if not hits:
            continue

        if sort_within_source_by_chunk_index:
            hits = sorted(
                hits,
                key=lambda h: (
                    _as_int((getattr(h, "metadata", None) or {}).get("chunk_index")) is None,
                    _as_int((getattr(h, "metadata", None) or {}).get("chunk_index")) or 0,
                    getattr(h, "distance", 0.0),
                ),
            )

        for h in hits:
            md = getattr(h, "metadata", None) or {}
            source_title = md.get("source_title")
            chunk_index = md.get("chunk_index")

            header = (
                f'[SOURCE title="{source_title}" id="{source_id}" chunk={chunk_index} chunk_id="{h.id}"'
                + (f' dist={h.distance:.4f}' if include_distances else "")
                + "]"
            )
            piece = f"{header}\n{(h.text or '').strip()}\n"

            t = count_tokens(piece)
            if used + t > budget:
                return ("\n\n".join(blocks).strip(), citations)

            blocks.append(piece)
            used += t

            citations.append(
                {
                    "source_id": source_id,
                    "source_title": source_title,
                    "chunk_id": h.id,
                    "chunk_index": chunk_index,
                    "distance": getattr(h, "distance", None),
                }
            )

    return ("\n\n".join(blocks).strip(), citations)

_STOP = {
    "the","a","an","and","or","but","to","of","in","on","for","with","as","at","by",
    "he","him","his","she","her","they","their","was","were","is","are","be","been",
    "from","that","this","it","one","two","three","into","up","down","over","after",
}

_STOP |=  {
    # generic narrative verbs
    "had","got","made","did","went","came","worked","work","working",
    "remember","remembered","said","say","says","tell","told",
    "used","use","using","became","become",

    # generic nouns
    "time","times","thing","things","people","person",
    "place","places","town","city","area",
    "story","stories","joke","talk",

    # meta / connective words
    "included","including","include",
    "wanted","ordered","saved",
    "first","last","later","early",
}

_STOP |= {
    # generic biography glue / summarizer words
    "customer","customers","client","clients",
    "include","included","including",
    "minor","little","small","brief",
    "companion","friend",   # too generic unless you’re writing a scene about a specific friend
    "uneven",               # often descriptive noise; keep only if you find it helps
    "rancher","ranchers",   # too broad in your corpus
}

_STOP |= {
    "what","which","who","whom","whose","when","where","why","how",
    "once",  # optional; tends to be useless as a filter term
}


_WORD_RE = re.compile(r"[a-z0-9']+")

def derive_passage_terms(passage: str) -> list[str]:
    txt = passage.lower()

    # tokenize
    toks = _WORD_RE.findall(txt)

    # keep only substantive tokens
    words = [w for w in toks if w not in _STOP and len(w) >= 4]
    if not words:
        return []

    # build bigrams, but avoid garbage cross-joins:
    # - both tokens must be substantive (already >=4, not in _STOP)
    # - bigram must appear *verbatim* in the original passage
    #   (prevents "robinson yucca" when punctuation/clauses intervene)
    bigrams: list[str] = []
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        phrase = f"{a} {b}"
        if phrase in txt:
            bigrams.append(phrase)

    # score phrases and words by frequency
    top_phrases = [p for p, _ in Counter(bigrams).most_common(2)]
    top_words = [w for w, _ in Counter(words).most_common(5)]

    # de-dupe while preserving order
    out: list[str] = []
    for t in top_phrases + top_words:
        if t not in out:
            out.append(t)

    return out


def filter_hits_by_passage_terms(grouped, passage: str, *, debug: bool = False):
    terms = derive_passage_terms(passage)
    if debug:
        print("PASSAGE TERMS:", terms)

    if not terms:
        return grouped

    strong = [t for t in terms if " " in t]              # phrases
    weak = [t for t in terms if " " not in t and len(t) >= 5]  # longer single words

    out = {}
    for sid, hits in grouped.items():
        kept = []
        for h in hits:
            txt = (h.text or "").lower()

            strong_hits = sum(1 for t in strong if t in txt)
            weak_hits = sum(1 for t in weak if t in txt)

            # rule: keep if a phrase hits OR enough weak hits
            if strong_hits >= 1 or weak_hits >= 2:
                kept.append(h)

        if kept:
            out[sid] = kept

    return out


def derive_key_phrases(passage: str, *, ngrams=(2,3), max_phrases=8) -> list[str]:
    txt = passage.lower()
    txt = re.sub(r"[^a-z0-9\s]+", " ", txt)
    words = [w for w in txt.split() if w and w not in _STOP and len(w) > 2]

    phrases: list[str] = []
    for n in ngrams:
        for i in range(len(words) - n + 1):
            phrases.append(" ".join(words[i:i+n]))

    # Prefer longer phrases + phrases containing “rare-ish” words (length heuristic)
    phrases = sorted(set(phrases), key=lambda p: (len(p.split()), len(p)), reverse=True)

    # Cap
    return phrases[:max_phrases]


def filter_hits_by_key_phrases(grouped: dict[str, list[Any]], passage: str, *, min_phrase_hits=1) -> dict[str, list[Any]]:
    key_phrases = derive_key_phrases(passage)
    if not key_phrases:
        return grouped

    out: dict[str, list[Any]] = {}
    for sid, hits in grouped.items():
        kept = []
        for h in hits:
            txt = (h.text or "").lower()
            hit_count = sum(1 for p in key_phrases if p in txt)
            if hit_count >= min_phrase_hits:
                kept.append(h)
        if kept:
            out[sid] = kept
    return out
