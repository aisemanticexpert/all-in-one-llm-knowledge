# file: ch06_rag/chunking.py
def chunk_fixed(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into windows of `size` characters that overlap."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunks.append(text[start:start + size])
        if start + size >= len(text):  # last window reached the end
            break
    return chunks


def chunk_by_heading(markdown: str) -> list[str]:
    """Start a new chunk at every Markdown heading line ('# ...')."""
    sections, current = [], []
    for line in markdown.splitlines():
        if line.startswith("#") and current:
            sections.append("\n".join(current).strip())
            current = []
        current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return sections
