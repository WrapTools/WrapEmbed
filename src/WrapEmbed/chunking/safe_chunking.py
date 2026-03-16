# chunking/safe_chunking.py
import re
from WrapEmbed.utils.tokens import count_tokens

def _tok(text: str) -> int:
    # Real token count via tiktoken (canonical model inside utils.tokens)
    return count_tokens(text)

def tokens_len(text: str) -> int:
    return count_tokens(text)

def normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse absurd whitespace without destroying paragraphs
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def hard_split(text: str, *, max_tokens: int, overlap_tokens: int) -> list[str]:
    """
    Last resort splitter when a single paragraph exceeds max_tokens.
    Uses char-based slicing derived from token estimate.
    """
    if not text:
        return []

    # Convert token caps into approximate chars for slicing. We still need chars for indexing.
    # Using a conservative 4 chars/token here is fine because we validate/repair with _tok later.
    max_chars = max_tokens * 4
    overlap_chars = max(0, overlap_tokens * 4)

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + max_chars)
        chunk = text[i:j].strip()
        if chunk:
            out.append(chunk)
        if j >= n:
            break
        i = max(0, j - overlap_chars)
    return out


def chunk_text_safe(
    text: str,
    *,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
    min_tokens: int,
    hard_max_tokens: int,
) -> list[str]:
    """
    Chunker with a HARD cap.
    - tries paragraph packing first
    - falls back to hard_split for oversized paragraphs
    - enforces hard_max_tokens on every output chunk
    """
    text = normalize_text(text)
    if not text:
        return []

    max_tokens = min(max_tokens, hard_max_tokens)

    paras = split_paragraphs(text)
    if not paras:
        paras = [text]

    chunks: list[str] = []
    cur: list[str] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur, cur_tokens
        if not cur:
            return
        s = "\n\n".join(cur).strip()
        if s:
            chunks.append(s)
        cur = []
        cur_tokens = 0

    for p in paras:
        pt = _tok(p)

        # If a single paragraph is too big, flush current and hard-split paragraph itself.
        if pt > max_tokens:
            flush()
            pieces = hard_split(p, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
            chunks.extend(pieces)
            continue

        # Otherwise pack paragraphs up to target/max.
        if cur_tokens + pt <= target_tokens:
            cur.append(p)
            cur_tokens += pt
            continue

        # If adding would exceed target, flush first.
        flush()

        # Start new chunk with this paragraph.
        cur.append(p)
        cur_tokens = pt

        # If it already exceeds max_tokens (shouldn't, due to pt > max_tokens handled),
        # still flush to isolate it.
        if cur_tokens >= max_tokens:
            flush()

    flush()

    # Drop tiny tail chunks by merging backward when possible.
    if min_tokens > 0 and len(chunks) >= 2:
        merged: list[str] = []
        for c in chunks:
            if merged and _tok(c) < min_tokens:
                candidate = merged[-1] + "\n\n" + c
                if _tok(candidate) <= max_tokens:
                    merged[-1] = candidate
                else:
                    merged.append(c)
            else:
                merged.append(c)
        chunks = merged

    # Final HARD enforcement (should be redundant, but don’t trust estimates/logic).
    out: list[str] = []
    for c in chunks:
        if _tok(c) <= hard_max_tokens:
            out.append(c)
        else:
            out.extend(hard_split(c, max_tokens=hard_max_tokens, overlap_tokens=overlap_tokens))

    # One last assert-like check: if we still exceed hard_max_tokens, abort loudly.
    for i, c in enumerate(out):
        if _tok(c) > hard_max_tokens:
            raise RuntimeError(
                f"chunk_text_safe produced oversized chunk idx={i} tokens={_tok(c)}"
            )

    return out

