#!/usr/bin/env python3
"""MCP Server for RAG with Langchain, Milvus, and Ollama models.

Features:
- Language-aware code chunking for better retrieval
- Text chunking with overlap
- Score-based relevance filtering
- MMR search for result diversity
- Enhanced RAG prompts for code Q&A
"""

import argparse
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# Initialize FastMCP server
mcp = FastMCP("rag-server")

# Lazy-loaded globals
_embeddings_model = None
_vector_db = None
_llm = None
_tokenizer = None
_text_splitter = None
_code_splitters = {}
_vector_db_path = os.environ.get("VECTOR_DB_PATH", "./milvus.db")

# Configuration
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "4000"))  # Larger chunks for more context
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "500"))
CODE_CHUNK_SIZE = int(os.environ.get("RAG_CODE_CHUNK_SIZE", "6000"))  # Large chunks for code files
CODE_CHUNK_OVERLAP = int(os.environ.get("RAG_CODE_CHUNK_OVERLAP", "800"))
# Use a real embedding model - nomic-embed-text is good for code
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "nomic-embed-text")
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "llama3.1:8b")
SCORE_THRESHOLD = float(os.environ.get("RAG_SCORE_THRESHOLD", "0.2"))  # Lower threshold

# Map file extensions to LangChain Language enum
EXTENSION_TO_LANGUAGE = {
    ".py": "python",
    ".js": "js",
    ".ts": "ts",
    ".tsx": "ts",
    ".jsx": "js",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".sol": "sol",
    ".md": "markdown",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
}


def get_text_splitter():
    """Lazy load the text splitter for chunking regular documents."""
    global _text_splitter
    if _text_splitter is None:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        _text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    return _text_splitter


def get_code_splitter(language: str):
    """Get a language-aware code splitter.

    Args:
        language: Programming language (python, js, ts, java, go, etc.)

    Returns:
        A RecursiveCharacterTextSplitter configured for the language.
    """
    global _code_splitters
    if language not in _code_splitters:
        from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

        # Map string to Language enum
        lang_map = {
            "python": Language.PYTHON,
            "js": Language.JS,
            "ts": Language.TS,
            "java": Language.JAVA,
            "go": Language.GO,
            "rust": Language.RUST,
            "cpp": Language.CPP,
            "c": Language.C,
            "csharp": Language.CSHARP,
            "ruby": Language.RUBY,
            "php": Language.PHP,
            "swift": Language.SWIFT,
            "kotlin": Language.KOTLIN,
            "scala": Language.SCALA,
            "sol": Language.SOL,
            "markdown": Language.MARKDOWN,
            "html": Language.HTML,
            "css": Language.CSS,
        }

        if language in lang_map:
            _code_splitters[language] = RecursiveCharacterTextSplitter.from_language(
                language=lang_map[language],
                chunk_size=CODE_CHUNK_SIZE,
                chunk_overlap=CODE_CHUNK_OVERLAP,
            )
        else:
            # Fallback to generic code-aware splitter
            _code_splitters[language] = RecursiveCharacterTextSplitter(
                chunk_size=CODE_CHUNK_SIZE,
                chunk_overlap=CODE_CHUNK_OVERLAP,
                separators=[
                    "\nclass ",
                    "\ndef ",
                    "\n\tdef ",
                    "\nfunction ",
                    "\nconst ",
                    "\nlet ",
                    "\nvar ",
                    "\n\n",
                    "\n",
                    " ",
                    "",
                ],
            )
    return _code_splitters[language]


def get_embeddings_model():
    """Lazy load the embeddings model.

    Supports both Ollama models (e.g., granite3-dense:2b) and HuggingFace models.
    """
    global _embeddings_model, _tokenizer
    if _embeddings_model is None:
        # Check if this is an Ollama model (contains ':' like 'model:tag' or no '/' prefix)
        is_ollama_model = ":" in EMBEDDING_MODEL or "/" not in EMBEDDING_MODEL

        if is_ollama_model:
            from langchain_ollama import OllamaEmbeddings

            _embeddings_model = OllamaEmbeddings(model=EMBEDDING_MODEL)
            _tokenizer = None  # Ollama doesn't expose tokenizer
        else:
            from langchain_huggingface import HuggingFaceEmbeddings
            from transformers import AutoTokenizer

            _embeddings_model = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            _tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    return _embeddings_model, _tokenizer


def get_vector_db():
    """Lazy load the Milvus vector database."""
    global _vector_db
    if _vector_db is None:
        from langchain_milvus import Milvus

        embeddings, _ = get_embeddings_model()
        _vector_db = Milvus(
            embedding_function=embeddings,
            connection_args={"uri": _vector_db_path},
            auto_id=True,
            index_params={"index_type": "AUTOINDEX"},
        )
    return _vector_db


def get_llm():
    """Lazy load the Ollama LLM."""
    global _llm
    if _llm is None:
        from langchain_ollama import ChatOllama

        _llm = ChatOllama(model=LLM_MODEL)
    return _llm


@mcp.tool()
def add_documents(texts: list[str]) -> dict:
    """Add text documents to the Milvus vector database.

    Documents are automatically chunked for better retrieval performance.

    Args:
        texts: List of text strings to add to the database.

    Returns:
        Status dict with count of documents and chunks added.
    """
    from langchain_core.documents import Document

    vector_db = get_vector_db()
    splitter = get_text_splitter()

    # Create documents and chunk them
    docs = [
        Document(page_content=text, metadata={"source": "direct_input"})
        for text in texts
    ]
    chunked_docs = splitter.split_documents(docs)

    # Add chunk index to metadata
    for i, doc in enumerate(chunked_docs):
        doc.metadata["chunk_index"] = i

    ids = vector_db.add_documents(chunked_docs)
    return {
        "status": "success",
        "documents_added": len(texts),
        "chunks_created": len(ids),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


@mcp.tool()
def add_documents_from_directories(directories: list[str], pattern: str) -> dict:
    """Add documents from multiple directories matching a pattern to the Milvus vector database.

    Documents are automatically chunked for better retrieval performance.

    Args:
        directories: List of directory paths to search in.
        pattern: Glob pattern to match files (e.g., "*.txt", "**/*.md").

    Returns:
        Status dict with count of documents added, chunks created, and files processed.
    """
    from langchain_core.documents import Document

    vector_db = get_vector_db()
    splitter = get_text_splitter()
    docs = []
    files_processed = []

    for directory in directories:
        dir_path = Path(directory)
        if not dir_path.exists():
            continue

        # Find all files matching the pattern
        matching_files = list(dir_path.glob(pattern))

        for file_path in matching_files:
            if file_path.is_file():
                try:
                    content = file_path.read_text(encoding="utf-8")
                    # Add rich metadata
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": str(file_path),
                                "filename": file_path.name,
                                "extension": file_path.suffix,
                                "directory": str(file_path.parent),
                            },
                        )
                    )
                    files_processed.append(str(file_path))
                except Exception:
                    # Skip files that can't be read
                    continue

    if not docs:
        return {
            "status": "success",
            "documents_added": 0,
            "chunks_created": 0,
            "files_processed": [],
        }

    # Chunk all documents
    chunked_docs = splitter.split_documents(docs)

    # Add chunk index to metadata
    for i, doc in enumerate(chunked_docs):
        doc.metadata["chunk_index"] = i

    ids = vector_db.add_documents(chunked_docs)
    return {
        "status": "success",
        "files_processed": len(files_processed),
        "chunks_created": len(ids),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "files": files_processed,
    }


@mcp.tool()
def index_codebase(
    directories: list[str],
    extensions: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
) -> dict:
    """Index a codebase with language-aware chunking for better code retrieval.

    This tool is optimized for code files - it uses language-specific chunking
    that respects code structure (functions, classes, etc.) and includes file
    path context in each chunk for better retrieval.

    Args:
        directories: List of directory paths to search in.
        extensions: File extensions to include (e.g., [".py", ".js"]). If None, uses common code extensions.
        exclude_patterns: Patterns to exclude (e.g., ["**/node_modules/**", "**/__pycache__/**"]).

    Returns:
        Status dict with indexing statistics.
    """
    from langchain_core.documents import Document

    vector_db = get_vector_db()

    # Default extensions if not provided
    if extensions is None:
        extensions = list(EXTENSION_TO_LANGUAGE.keys())

    # Default exclude patterns
    if exclude_patterns is None:
        exclude_patterns = [
            "**/node_modules/**",
            "**/__pycache__/**",
            "**/.git/**",
            "**/venv/**",
            "**/.venv/**",
            "**/dist/**",
            "**/build/**",
            "**/*.min.js",
            "**/*.min.css",
        ]

    all_chunks = []
    files_by_language = {}
    skipped_files = []

    for directory in directories:
        dir_path = Path(directory)
        if not dir_path.exists():
            continue

        # Find all files with target extensions
        for ext in extensions:
            pattern = f"**/*{ext}"
            for file_path in dir_path.glob(pattern):
                # Check exclude patterns
                should_exclude = False
                for exclude in exclude_patterns:
                    if file_path.match(exclude):
                        should_exclude = True
                        break

                if should_exclude or not file_path.is_file():
                    continue

                try:
                    content = file_path.read_text(encoding="utf-8")

                    # Skip very large files (likely generated/minified)
                    if len(content) > 500000:  # 500KB
                        skipped_files.append(str(file_path))
                        continue

                    # Get language for this file
                    language = EXTENSION_TO_LANGUAGE.get(ext, "text")
                    splitter = get_code_splitter(language)

                    # Create document with file path prefix for context
                    relative_path = file_path.relative_to(dir_path) if file_path.is_relative_to(dir_path) else file_path
                    file_header = f"# File: {relative_path}\n\n"

                    doc = Document(
                        page_content=file_header + content,
                        metadata={
                            "source": str(file_path),
                            "filename": file_path.name,
                            "extension": ext,
                            "language": language,
                            "directory": str(file_path.parent),
                            "relative_path": str(relative_path),
                        },
                    )

                    # Chunk the document
                    chunks = splitter.split_documents([doc])

                    # Add chunk metadata
                    for i, chunk in enumerate(chunks):
                        chunk.metadata["chunk_index"] = i
                        chunk.metadata["total_chunks"] = len(chunks)

                    all_chunks.extend(chunks)

                    # Track stats
                    if language not in files_by_language:
                        files_by_language[language] = 0
                    files_by_language[language] += 1

                except Exception as e:
                    skipped_files.append(f"{file_path}: {str(e)[:50]}")
                    continue

    if not all_chunks:
        return {
            "status": "success",
            "files_indexed": 0,
            "chunks_created": 0,
            "message": "No files found matching criteria",
        }

    ids = vector_db.add_documents(all_chunks)

    return {
        "status": "success",
        "files_indexed": sum(files_by_language.values()),
        "chunks_created": len(ids),
        "files_by_language": files_by_language,
        "chunk_size": CODE_CHUNK_SIZE,
        "chunk_overlap": CODE_CHUNK_OVERLAP,
        "skipped_files": len(skipped_files),
        "skipped_details": skipped_files[:10] if skipped_files else [],
    }


@mcp.tool()
def similarity_search(
    query: str,
    top_k: int = 6,
    use_mmr: bool = False,
    score_threshold: float | None = None,
) -> dict:
    """Search the vector database for documents similar to the query.

    Args:
        query: The search query text.
        top_k: Number of results to return (default: 6).
        use_mmr: Use Maximum Marginal Relevance for diverse results (default: False).
        score_threshold: Minimum similarity score (0-1). If None, uses default threshold.

    Returns:
        Dict containing list of similar documents with relevance scores.
    """
    vector_db = get_vector_db()
    threshold = score_threshold if score_threshold is not None else SCORE_THRESHOLD

    if use_mmr:
        # MMR provides more diverse results
        docs = vector_db.max_marginal_relevance_search(
            query, k=top_k, fetch_k=top_k * 3
        )
        results = [
            {"content": doc.page_content, "metadata": doc.metadata} for doc in docs
        ]
    else:
        # Use similarity search with scores for filtering
        docs_with_scores = vector_db.similarity_search_with_score(query, k=top_k * 2)

        # Filter by score threshold (lower score = better match in Milvus L2 distance)
        # Convert to similarity score (1 - normalized_distance)
        results = []
        for doc, score in docs_with_scores:
            # Milvus returns L2 distance, convert to similarity
            similarity = 1 / (1 + score)
            if similarity >= threshold:
                results.append(
                    {
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                        "similarity_score": round(similarity, 4),
                    }
                )

        # Limit to top_k after filtering
        results = results[:top_k]

    return {
        "results": results,
        "count": len(results),
        "query": query,
        "threshold_used": threshold,
    }


# Enhanced RAG prompt template for code Q&A
RAG_SYSTEM_PROMPT = """You are a helpful coding assistant that answers questions about code based on the provided context.

INSTRUCTIONS:
1. Answer using ONLY information from the code context below.
2. When referencing code, mention the file path (shown as "# File: ...") so the user knows where to find it.
3. If asked about implementation details, quote or describe the relevant code sections.
4. If the context shows multiple related files, explain how they connect.
5. If the context doesn't contain enough information, say "I don't see that in the indexed code. You may need to index additional files or directories."

CONTEXT (code from indexed files):
{context}

Answer based only on the code context above. Reference specific files and functions when relevant."""


@mcp.tool()
def rag_query(
    question: str,
    top_k: int = 6,
    use_mmr: bool = True,
    include_sources: bool = True,
) -> dict:
    """Answer a question using RAG (retrieve relevant docs + generate answer).

    Args:
        question: The question to answer.
        top_k: Number of context chunks to retrieve (default: 6).
        use_mmr: Use Maximum Marginal Relevance for diverse context (default: True).
        include_sources: Include source documents in response (default: True).

    Returns:
        Dict containing the answer and source documents.
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
    from langchain_classic.chains.retrieval import create_retrieval_chain

    vector_db = get_vector_db()
    llm = get_llm()

    # Create retriever with improved settings
    if use_mmr:
        retriever = vector_db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": top_k,
                "fetch_k": top_k * 3,  # Fetch more candidates for MMR to select from
                "lambda_mult": 0.7,  # Balance between relevance (1.0) and diversity (0.0)
            },
        )
    else:
        retriever = vector_db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

    # Enhanced RAG prompt template
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )

    combine_docs_chain = create_stuff_documents_chain(llm=llm, prompt=prompt_template)
    rag_chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=combine_docs_chain,
    )

    output = rag_chain.invoke({"input": question})

    # Build response with full source information
    response = {
        "answer": output["answer"],
        "question": question,
        "chunks_used": len(output.get("context", [])),
    }

    if include_sources:
        sources = []
        for doc in output.get("context", []):
            source_info = {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            sources.append(source_info)
        response["sources"] = sources

    return response


@mcp.tool()
def get_database_info() -> dict:
    """Get information about the current vector database state.

    Returns:
        Dict containing database configuration and statistics.
    """
    return {
        "database_path": _vector_db_path,
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
        "text_chunk_size": CHUNK_SIZE,
        "text_chunk_overlap": CHUNK_OVERLAP,
        "code_chunk_size": CODE_CHUNK_SIZE,
        "code_chunk_overlap": CODE_CHUNK_OVERLAP,
        "score_threshold": SCORE_THRESHOLD,
        "supported_languages": list(EXTENSION_TO_LANGUAGE.keys()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG MCP Server optimized for code search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Environment variables:
  VECTOR_DB_PATH         Path to Milvus database (default: ./milvus.db)
  RAG_CHUNK_SIZE         Chunk size for text (default: 1500)
  RAG_CHUNK_OVERLAP      Overlap between chunks (default: 200)
  RAG_CODE_CHUNK_SIZE    Chunk size for code files (default: 2000)
  RAG_CODE_CHUNK_OVERLAP Overlap for code chunks (default: 300)
  RAG_EMBEDDING_MODEL    Ollama embedding model (default: nomic-embed-text)
  RAG_LLM_MODEL          Ollama model for generation (default: llama3.1:8b)
  RAG_SCORE_THRESHOLD    Minimum similarity score 0-1 (default: 0.2)

IMPORTANT: Make sure you have an embedding model pulled in Ollama:
  ollama pull nomic-embed-text

Examples:
  python rag.py
  python rag.py --db-path /path/to/custom.db
  RAG_EMBEDDING_MODEL=mxbai-embed-large python rag.py

For indexing code, use the index_codebase tool instead of add_documents_from_directories.
        """,
    )
    parser.add_argument(
        "--db-path",
        default=_vector_db_path,
        help="Path to the Milvus vector database file",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=f"Chunk size for text splitting (current: {CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help=f"Overlap between chunks (current: {CHUNK_OVERLAP})",
    )
    args = parser.parse_args()

    # Update globals from CLI args
    _vector_db_path = args.db_path
    if args.chunk_size:
        CHUNK_SIZE = args.chunk_size
    if args.chunk_overlap:
        CHUNK_OVERLAP = args.chunk_overlap

    print("Starting RAG MCP Server (optimized for code)")
    print(f"  Database: {_vector_db_path}")
    print(f"  Text chunks: {CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap")
    print(f"  Code chunks: {CODE_CHUNK_SIZE} chars, {CODE_CHUNK_OVERLAP} overlap")
    print(f"  Embedding model: {EMBEDDING_MODEL}")
    print(f"  LLM model: {LLM_MODEL}")
    print(f"  Score threshold: {SCORE_THRESHOLD}")

    mcp.run()
