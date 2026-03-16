# chunking/chunking.py

from dataclasses import dataclass
from typing import Any, Sequence

from WrapEmbed.core.types import Chunk
from WrapEmbed.utils.tokens import count_tokens, CANONICAL_TOKEN_MODEL


# def est_tokens(text: str) -> int:
#     """
#     No-dependency token estimate. Stable + good enough to set chunk sizes.
#     Rule of thumb: ~4 chars per token for English-ish text.
#     """
#     n = len(text)
#     return max(1, (n + 3) // 4)


@dataclass(frozen=True, slots=True)
class Segment:
    start: float | None
    end: float | None
    text: str


def _pick_cut_index_by_tokens(
    token_prefix_sums: Sequence[int],
    start_i: int,
    target_tokens: int,
    max_tokens: int,
) -> int:
    """
    Choose an end index (exclusive) for segments[start_i:cut_i] such that:
    - total_tokens <= max_tokens (hard cap)
    - total_tokens is as close as possible to target_tokens (prefers >= target if possible)
    """
    # Move forward until hitting target or max.
    best_i = start_i + 1
    best_dist = float("inf")

    for cut_i in range(start_i + 1, len(token_prefix_sums)):
        total = token_prefix_sums[cut_i] - token_prefix_sums[start_i]
        if total > max_tokens:
            break

        dist = abs(total - target_tokens)
        # Prefer closer to target; if tie, prefer larger (helps avoid tiny chunks).
        if dist < best_dist or (dist == best_dist and total > (token_prefix_sums[best_i] - token_prefix_sums[start_i])):
            best_dist = dist
            best_i = cut_i

        # Small optimization: once we pass target and distance starts increasing, we can stop.
        if total >= target_tokens and dist > best_dist:
            break

    return best_i


def chunk_segments(
    *,
    doc_id: str,
    segments: Sequence[Segment],
    base_metadata: dict[str, Any] | None = None,
    model: str = CANONICAL_TOKEN_MODEL,
    target_tokens: int = 900,
    max_tokens: int = 1100,
    overlap_tokens: int = 200,
    min_tokens: int = 250,
) -> list[Chunk]:
    """
    Chunk timestamped transcript segments. Cuts occur ONLY at segment boundaries.
    Overlap is applied by rewinding segments until overlap_tokens is reached.
    Timestamp metadata keys are included when present in segments.
    """
    base_metadata = dict(base_metadata or {})
    if not segments:
        return []

    # Precompute token counts per segment (includes a separator cost).
    # seg_tokens = []
    # for s in segments:
    #     # Add a small separator cost so boundaries aren’t “free”.
    #     seg_tokens.append(est_tokens(s.text) + 2)

    seg_tokens: list[int] = []
    for s in segments:
        # Add a small separator cost so boundaries aren’t “free”.
        seg_tokens.append(count_tokens(s.text, model=model) + 2)

    # Prefix sums for O(1) range token sums.
    prefix = [0]
    for t in seg_tokens:
        prefix.append(prefix[-1] + t)

    chunks: list[Chunk] = []
    i = 0
    chunk_index = 0

    while i < len(segments):
        cut_i = _pick_cut_index_by_tokens(prefix, i, target_tokens, max_tokens)
        # Enforce min_tokens when possible by extending cut if too small.
        total = prefix[cut_i] - prefix[i]
        if total < min_tokens and cut_i < len(segments):
            # Extend until min_tokens or max_tokens.
            j = cut_i
            while j < len(segments):
                nxt = prefix[j + 1] - prefix[i]
                if nxt > max_tokens:
                    break
                j += 1
                if nxt >= min_tokens:
                    cut_i = j
                    break

        seg_slice = segments[i:cut_i]
        text = "\n".join(s.text.strip() for s in seg_slice if s.text.strip()).strip()
        if not text:
            i = cut_i
            continue

        start_sec = seg_slice[0].start
        end_sec = seg_slice[-1].end

        # Human-readable IDs (timestamps included when available)
        if start_sec is not None and end_sec is not None:
            chunk_id = f"{doc_id}:chunk_{chunk_index}:t={start_sec:.2f}-{end_sec:.2f}"
        else:
            chunk_id = f"{doc_id}:chunk_{chunk_index}"

        md = dict(base_metadata)
        md.update(
            {
                "doc_id": doc_id,
                "chunk_index": chunk_index,
            }
        )
        if start_sec is not None:
            md["start_sec"] = float(start_sec)
        if end_sec is not None:
            md["end_sec"] = float(end_sec)

        chunks.append(Chunk(id=chunk_id, text=text, metadata=md))
        chunk_index += 1

        # Overlap: rewind by segments until overlap_tokens reached
        if overlap_tokens > 0 and cut_i < len(segments):
            back = cut_i
            acc = 0
            while back > i:
                back -= 1
                acc += seg_tokens[back]
                if acc >= overlap_tokens:
                    break
            i = max(back, i + 1)  # ensure progress
        else:
            i = cut_i

    return chunks




def chunk_text(
    *,
    doc_id: str,
    text: str,
    base_metadata: dict[str, Any] | None = None,
    model: str = CANONICAL_TOKEN_MODEL,
    target_tokens: int = 700,
    max_tokens: int = 900,
    overlap_tokens: int = 150,
    min_tokens: int = 250,
) -> list[Chunk]:
    """
    Chunk plain text (no timestamps).
    Uses a simple boundary preference: paragraph -> newline -> sentence-ish -> hard cut.
    """
    base_metadata = dict(base_metadata or {})
    src = (text or "").strip()
    if not src:
        return []

    chunks: list[Chunk] = []
    n = len(src)
    start = 0
    chunk_index = 0

    # Rough char budget derived from token budget (4 chars/token).
    target_chars = target_tokens * 4
    max_chars = max_tokens * 4
    overlap_chars = overlap_tokens * 4

    def find_boundary(s: str, lo: int, hi: int) -> int:
        """
        Find a nice cut point in [lo, hi]. Returns an index (absolute in s).
        Preference order: paragraph, newline, sentence-ish, space.
        """
        window = s[lo:hi]
        # Prefer \n\n
        p = window.rfind("\n\n")
        if p != -1:
            return lo + p + 2
        p = window.rfind("\n")
        if p != -1:
            return lo + p + 1
        # Sentence-ish (simple heuristic)
        for needle in [". ", "? ", "! "]:
            p = window.rfind(needle)
            if p != -1:
                return lo + p + len(needle)
        # Fallback: last space
        p = window.rfind(" ")
        if p != -1:
            return lo + p + 1
        return hi

    while start < n:
        approx_end = min(n, start + target_chars)
        hard_end = min(n, start + max_chars)

        if approx_end == n:
            end = n
        else:
            # Look for a boundary near the end, within last 20% of the target window.
            search_lo = max(start + int(target_chars * 0.8), start + 1)
            end = find_boundary(src, search_lo, hard_end)

        # chunk_text_ = src[start:end].strip()
        # if chunk_text_ and est_tokens(chunk_text_) < min_tokens and end < n:
        chunk_text_ = src[start:end].strip()
        if chunk_text_ and count_tokens(chunk_text_, model=model) < min_tokens and end < n:
            end = hard_end
            chunk_text_ = src[start:end].strip()
        if chunk_text_:
            chunk_id = f"{doc_id}:chunk_{chunk_index}"
            md = dict(base_metadata)
            md.update(
                {
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "start_char": start,
                    "end_char": end,
                }
            )
            chunks.append(Chunk(id=chunk_id, text=chunk_text_, metadata=md))
            chunk_index += 1

        if end >= n:
            break

        # overlap
        start = max(0, end - overlap_chars)

    return chunks
