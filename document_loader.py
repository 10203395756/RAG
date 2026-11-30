"""
文档加载与切分模块
支持 .txt / .md 格式，自动加元数据（来源、时间、唯一 chunk_id）
chunk_id 是向量路与 BM25 路共用的主键，用于融合去重和溯源。
"""
from pathlib import Path
from datetime import datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def load_file(file_path: str | Path) -> list[Document]:
    """加载单个文件，自动识别编码（UTF-8/GBK），自动加元数据。"""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    suffix = file_path.suffix.lower()
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw_text = file_path.read_text(encoding="gbk")

    # 基础清洗：去空行、去页码类噪声
    cleaned_lines = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.isdigit() and len(line) <= 4:   # 纯数字短行多为页码
            continue
        cleaned_lines.append(line)
    text = "\n\n".join(cleaned_lines)

    metadata = {
        "source": file_path.name,
        "doc_id": file_path.stem,
        "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "file_type": suffix.replace(".", ""),
    }
    return [Document(page_content=text, metadata=metadata)]


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """递归字符切分，优先按段落、句子拆分，避免拦腰切断语义。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    # 为每个片段生成唯一 chunk_id
    for idx, chunk in enumerate(chunks):
        doc_id = chunk.metadata.get("doc_id", "doc")
        chunk.metadata["chunk_id"] = f"{doc_id}__{idx:03d}"
    return chunks


def load_and_split_dir(data_dir: Path, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """递归加载目录下所有支持的文件（含子目录分类），统一切分。"""
    all_docs: list[Document] = []
    supported_suffix = {".txt", ".md"}

    for file in sorted(data_dir.rglob("*")):
        if file.is_file() and file.suffix.lower() in supported_suffix:
            print(f"[加载] 正在处理: {file.relative_to(data_dir)}")
            docs = load_file(file)
            chunks = split_documents(docs, chunk_size, chunk_overlap)
            print(f"[切分] {file.name} → {len(chunks)} 个片段")
            all_docs.extend(chunks)

    return all_docs


if __name__ == "__main__":
    from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

    chunks = load_and_split_dir(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"\n总计加载: {len(chunks)} 个文档片段")
    if chunks:
        print("示例片段:", chunks[0].page_content[:120])
        print("元数据:", chunks[0].metadata)
