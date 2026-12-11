import os
from openai import OpenAI

def chunk_text(text, max_chars=3000, overlap=200):
    start = 0
    N = len(text)
    while start < N:
        end = start + max_chars
        if end >= N:
            yield text[start:N]
            break
        cut = text.rfind(".", start, end)
        if cut <= start:
            cut = end
        yield text[start:cut+1]
        start = max(cut + 1 - overlap, cut + 1)

def _client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=api_key)

def summarize_text_long(transcript_text):
    """
    Chunk transcript, summarize each chunk, then combine.
    Returns final summary string and saves to summary.txt
    """
    client = _client()
    chunk_summaries = []
    for i, chunk in enumerate(chunk_text(transcript_text)):
        prompt = (
            "Summarize the following transcript chunk in 4-6 concise bullet points:\n\n"
            f"{chunk}"
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            max_tokens=400,
            temperature=0.2
        )
        chunk_summary = resp.choices[0].message.content.strip()
        chunk_summaries.append(chunk_summary)

    combined_prompt = (
        "Combine the following chunk summaries into a single concise summary. "
        "First write a short paragraph (~4 lines) summarizing the video, "
        "then list 6 key takeaways as bullets.\n\n"
        "CHUNK SUMMARIES:\n\n" + "\n\n---\n\n".join(chunk_summaries)
    )
    resp2 = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":combined_prompt}],
        max_tokens=500,
        temperature=0.2
    )
    final_summary = resp2.choices[0].message.content.strip()
    with open("summary.txt", "w", encoding="utf-8") as f:
        f.write(final_summary)
    return final_summary
