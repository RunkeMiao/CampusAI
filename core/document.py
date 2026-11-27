
import hashlib
import json
import shutil

from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

from pypdf import PdfReader
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table


# ==========================
# 1. 知识库存储位置
# ==========================

BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = BASE_DIR / "data" / "documents"

DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_TYPES = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE = 10 * 1024 * 1024


# ==========================
# 2. 文本清洗
# ==========================

def clean_text(text):
    """清理多余空行，保留原有段落结构。"""

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    return "\n".join(lines)


# ==========================
# 3. PDF文档解析
# ==========================

def parse_pdf(content):

    reader = PdfReader(BytesIO(content))

    if reader.is_encrypted:
        raise ValueError("暂不支持加密PDF文件。")

    sections = []
    warnings = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = clean_text(page.extract_text() or "")

        if text:
            sections.append({
                "page": page_number,
                "text": text
            })
        else:
            warnings.append(
                f"第{page_number}页未提取到文本，可能是扫描页。"
            )

    return sections, warnings


# ==========================
# 4. Word文档解析
# ==========================

def parse_docx(content):

    document = Document(BytesIO(content))
    texts = []

    # 按文档中的顺序读取段落和表格
    for block in document.iter_inner_content():

        if isinstance(block, Paragraph):

            if block.text.strip():
                texts.append(block.text)

        elif isinstance(block, Table):

            for row in block.rows:

                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                texts.append(" | ".join(cells))

    text = clean_text("\n".join(texts))

    return [{"page": None, "text": text}], []


# ==========================
# 5. TXT文档解析
# ==========================

def parse_txt(content):

    try:
        text = content.decode("utf-8-sig")

    except UnicodeDecodeError:

        try:
            text = content.decode("gb18030")

        except UnicodeDecodeError:
            raise ValueError(
                "无法识别TXT文件编码，请另存为UTF-8。"
            ) from None

    return [{"page": None, "text": clean_text(text)}], []


# ==========================
# 6. 统一文档解析入口
# ==========================

def parse_document(filename, content):

    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_TYPES:
        raise ValueError("暂不支持该文件格式。")

    if not content:
        raise ValueError("文件内容为空。")

    if len(content) > MAX_FILE_SIZE:
        raise ValueError("单个文件不能超过10MB。")

    if suffix == ".pdf":
        sections, warnings = parse_pdf(content)

    elif suffix == ".docx":
        sections, warnings = parse_docx(content)

    else:
        sections, warnings = parse_txt(content)

    sections = [
        section for section in sections
        if section["text"].strip()
    ]

    if not sections:
        raise ValueError(
            "未提取到有效文本。"
            "如果是扫描版PDF，需要先进行OCR识别。"
        )

    return sections, warnings


# ==========================
# 7. 导入并保存文档
# ==========================

def import_document(
    filename,
    content,
    source_url,
    published_date=""
):

    filename = Path(filename).name
    source_url = source_url.strip()

    url = urlparse(source_url)

    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("请输入有效的官方资料来源网址。")

    # 根据文件内容生成唯一标识
    document_id = hashlib.sha256(content).hexdigest()

    save_dir = DOCUMENT_DIR / document_id

    if save_dir.exists():
        raise ValueError("该文件已经存在于知识库中。")

    # 先解析成功，再保存文件
    sections, warnings = parse_document(filename, content)

    suffix = Path(filename).suffix.lower()

    document_data = {
        "id": document_id,
        "filename": filename,
        "source_url": source_url,
        "published_date": published_date.strip(),
        "imported_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "file_type": suffix,
        "file_size": len(content),
        "char_count": sum(
            len(section["text"])
            for section in sections
        ),
        "sections": sections,
        "warnings": warnings
    }

    save_dir.mkdir()

    try:
        # 保存原始文件
        original_file = save_dir / f"original{suffix}"
        original_file.write_bytes(content)

        # 保存解析后的结构化数据
        json_file = save_dir / "document.json"

        json_file.write_text(
            json.dumps(
                document_data,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    except Exception:
        shutil.rmtree(save_dir, ignore_errors=True)
        raise

    return document_data


# ==========================
# 8. 读取知识库
# ==========================

def load_documents():

    documents = []

    for json_file in DOCUMENT_DIR.glob("*/document.json"):

        data = json.loads(
            json_file.read_text(encoding="utf-8")
        )

        documents.append(data)

    documents.sort(
        key=lambda item: item["imported_at"],
        reverse=True
    )

    return documents
