
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """将长文本切分为具有重叠区域的知识片段。"""

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("切分参数无效。")

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        piece = text[start:end]

        if piece.strip():
            yield start, end, piece

        # 到达文档末尾，结束切分
        if end == len(text):
            break

        # 保留重叠区域
        start = end - overlap


def build_chunks(documents):
    """将知识库中的全部文档转换为知识片段。"""

    chunks = []

    for document in documents:

        for section_index, section in enumerate(
            document["sections"]
        ):

            for start, end, text in split_text(
                section["text"]
            ):

                chunks.append({

                    "chunk_id": (
                        f"{document['id']}:"
                        f"{section_index}:{start}"
                    ),

                    "document_id": document["id"],

                    "filename": document["filename"],

                    "source_url": document["source_url"],

                    "published_date": document.get(
                        "published_date", ""
                    ),

                    "page": section["page"],

                    "section_index": section_index,

                    "start": start,

                    "end": end,

                    "text": text

                })

    return chunks
