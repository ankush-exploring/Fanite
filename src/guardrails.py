import re


def sanitize_query(query, max_len=500):
    """Strip, collapse whitespace, and bound query length to prevent token/input abuse."""
    if query is None:
        return ""
    cleaned = re.sub(r"\s+", " ", str(query)).strip()
    return cleaned[:max_len]


def clamp_k(k, min_k=1, max_k=20, default_k=5):
    """Clamp retrieval count k to safe bounds to prevent GPU OOM or empty FAISS calls."""
    try:
        value = int(k)
    except (TypeError, ValueError):
        value = default_k
    return max(min_k, min(value, max_k))


def format_user_prompt(query, max_len=500):
    """Wrap sanitized user input in XML delimiters to isolate untrusted prompt text."""
    cleaned = sanitize_query(query, max_len=max_len)
    # Neutralize attempts to close the delimiter tag prematurely
    safe_query = re.sub(r"</?user_query>", "", cleaned, flags=re.IGNORECASE).strip()
    return f"<user_query>\n{safe_query}\n</user_query>"


def check_retrieval_confidence(papers, threshold=0.45):
    """
    Return a low-confidence warning string if the strongest semantic cosine score
    falls below `threshold`, otherwise return an empty string.
    """
    if not papers:
        return ""
    dense_scores = [p["dense_score"] for p in papers if p.get("dense_score") is not None]
    if dense_scores and max(dense_scores) < threshold:
        return (
            f"[LOW CONFIDENCE WARNING]: Top semantic similarity is {max(dense_scores):.4f} "
            f"(< {threshold:.2f}). Corpus coverage for this query appears weak; "
            "explicitly inform the user of this limitation rather than overstating relevance.\n\n"
        )
    return ""


def extract_titles_from_messages(messages):
    """Extract retrieved paper titles from LangChain ToolMessage contents."""
    titles = []
    for msg in messages:
        if type(msg).__name__ == "ToolMessage" and getattr(msg, "content", None):
            for match in re.findall(r"^Title:\s*(.+)$", msg.content, flags=re.MULTILINE):
                title = match.strip()
                if title and title not in titles:
                    titles.append(title)
    return titles


def verify_grounded_citations(response_text, retrieved_titles):
    """
    Deterministically check that the LLM response cites at least one retrieved
    paper title and contains no hallucinated placeholder tags like [Author Name].
    """
    normalized_resp = re.sub(r"\s+", " ", str(response_text or "")).lower()
    cited = []
    for title in retrieved_titles:
        norm_title = re.sub(r"\s+", " ", str(title)).strip().lower()
        if norm_title and norm_title in normalized_resp:
            cited.append(title)

    has_placeholder = bool(
        re.search(r"\[(author name|authors?|citation|insert [^\]]+)\]", normalized_resp)
    )
    return {
        "is_grounded": bool(cited) and not has_placeholder,
        "cited_titles": cited,
        "has_placeholder": has_placeholder,
    }
