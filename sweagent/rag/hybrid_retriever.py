from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi


DEFAULT_EXTENSIONS = {
    ".py", ".java", ".js", ".ts", ".tsx", ".jsx",
    ".c", ".cpp", ".h", ".hpp",
    ".go", ".rs", ".rb", ".php",
    ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".md", ".rst", ".txt",
}

IGNORE_DIRS = {
    ".git", ".hg", ".svn",
    "__pycache__", ".pytest_cache", ".mypy_cache",
    "node_modules", "dist", "build", ".venv", "venv",
    ".tox", ".nox", ".idea", ".vscode",
}


@dataclass
class CodeChunk:
    path: str
    start_line: int
    end_line: int
    text: str


@dataclass
class RetrievalResult:
    path: str
    start_line: int
    end_line: int
    bm25_score: float
    dense_score: float
    hybrid_score: float
    text: str


def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", text.lower())


def iter_code_files(repo_dir: str | Path, extensions: set[str] | None = None) -> Iterable[Path]:
    repo = Path(repo_dir)
    extensions = extensions or DEFAULT_EXTENSIONS

    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        for file in files:
            path = Path(root) / file

            if path.suffix not in extensions:
                continue

            if path.stat().st_size > 500_000:
                continue

            yield path


def chunk_file(path: Path, repo_dir: Path, chunk_lines: int = 80, overlap: int = 20) -> list[CodeChunk]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []

    lines = text.splitlines()
    chunks: list[CodeChunk] = []

    if not lines:
        return chunks

    step = max(1, chunk_lines - overlap)

    for start in range(0, len(lines), step):
        end = min(start + chunk_lines, len(lines))
        chunk_text = "\n".join(lines[start:end]).strip()

        if not chunk_text:
            continue

        chunks.append(
            CodeChunk(
                path=str(path.relative_to(repo_dir)),
                start_line=start + 1,
                end_line=end,
                text=chunk_text,
            )
        )

        if end == len(lines):
            break

    return chunks


class HybridRetriever:
    def __init__(
        self,
        repo_dir: str | Path,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_lines: int = 80,
        overlap: int = 20,
        bm25_weight: float = 0.60,
        dense_weight: float = 0.40,
    ):
        self.repo_dir = Path(repo_dir)
        self.embedding_model_name = embedding_model_name
        self.chunk_lines = chunk_lines
        self.overlap = overlap
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        self.chunks: list[CodeChunk] = []
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None
        self.index = None
        self.model = None

    def build(self) -> None:
        self.chunks.clear()

        for file_path in iter_code_files(self.repo_dir):
            self.chunks.extend(
                chunk_file(
                    file_path,
                    self.repo_dir,
                    chunk_lines=self.chunk_lines,
                    overlap=self.overlap,
                )
            )

        if not self.chunks:
            raise RuntimeError(f"No code chunks found in repo: {self.repo_dir}")

        tokenized_chunks = [
            simple_tokenize(chunk.path + "\n" + chunk.text)
            for chunk in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_chunks)

        self._build_dense_index()

    def build_from_documents(self, documents: list[tuple[str, str]]) -> None:
        """Build retriever from in-memory documents instead of reading from host filesystem."""
        self.chunks.clear()

        step = max(1, self.chunk_lines - self.overlap)

        for rel_path, text in documents:
            lines = text.splitlines()

            for start in range(0, len(lines), step):
                end = min(start + self.chunk_lines, len(lines))
                chunk_text = "\n".join(lines[start:end]).strip()

                if not chunk_text:
                    continue

                self.chunks.append(
                    CodeChunk(
                        path=rel_path,
                        start_line=start + 1,
                        end_line=end,
                        text=chunk_text,
                    )
                )

                if end == len(lines):
                    break

        if not self.chunks:
            raise RuntimeError("No code chunks found in in-memory documents")

        tokenized_chunks = [
            simple_tokenize(chunk.path + "\n" + chunk.text)
            for chunk in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_chunks)

        self._build_dense_index()



    def _build_dense_index(self) -> None:
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            print(f"[RAG] Dense retrieval disabled. Missing dependency: {exc}")
            self.embeddings = None
            self.index = None
            self.model = None
            return

        self.model = SentenceTransformer(self.embedding_model_name)

        texts = [chunk.path + "\n" + chunk.text for chunk in self.chunks]
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.embeddings = np.asarray(vectors, dtype="float32")

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    @staticmethod
    def _normalize_scores(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores

        min_score = float(scores.min())
        max_score = float(scores.max())

        if max_score - min_score < 1e-9:
            return np.zeros_like(scores, dtype="float32")

        return ((scores - min_score) / (max_score - min_score)).astype("float32")

    def search(self, query: str, top_k: int = 8) -> list[RetrievalResult]:
        if self.bm25 is None or not self.chunks:
            raise RuntimeError("Retriever is not built. Call build() first.")

        query_tokens = simple_tokenize(query)

        bm25_scores = np.asarray(self.bm25.get_scores(query_tokens), dtype="float32")
        bm25_norm = self._normalize_scores(bm25_scores)

        dense_scores = np.zeros(len(self.chunks), dtype="float32")

        if self.index is not None and self.model is not None:
            query_vector = self.model.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            query_vector = np.asarray(query_vector, dtype="float32")

            search_k = min(max(top_k * 5, 20), len(self.chunks))
            distances, indices = self.index.search(query_vector, search_k)

            for score, idx in zip(distances[0], indices[0]):
                if idx >= 0:
                    dense_scores[idx] = float(score)

        dense_norm = self._normalize_scores(dense_scores)

        boost_scores = np.zeros_like(bm25_norm)

        for i, chunk in enumerate(self.chunks):
          general_boost = _compute_general_boost(
            query,
            chunk.text,
            chunk.path
        )
        boost_scores[i] = min(general_boost / 2.5, 1.0)

        hybrid_scores = (
            self.bm25_weight * bm25_norm
            + self.dense_weight * dense_norm
            + 0.15 * boost_scores
        )
        
        best_indices = np.argsort(-hybrid_scores)[:top_k]

        results: list[RetrievalResult] = []

        for idx in best_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievalResult(
                    path=chunk.path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    bm25_score=float(bm25_scores[int(idx)]),
                    dense_score=float(dense_scores[int(idx)]),
                    hybrid_score=float(hybrid_scores[int(idx)]),
                    text=chunk.text,
                )
            )

        return results


def format_results_for_prompt(results: list[RetrievalResult], max_chars_per_chunk: int = 2200) -> str:
    parts: list[str] = []

    for i, result in enumerate(results, start=1):
        text = result.text[:max_chars_per_chunk]

        parts.append(
            f"[RAG_RESULT_{i}]\n"
            f"file: {result.path}\n"
            f"lines: {result.start_line}-{result.end_line}\n"
            f"hybrid_score: {result.hybrid_score:.4f}\n"
            f"bm25_score: {result.bm25_score:.4f}\n"
            f"dense_score: {result.dense_score:.4f}\n"
            f"content:\n{text}\n"
        )

    return "\n".join(parts)

def _extract_query_signals(query: str) -> dict:
    """
    Extract general-purpose signals from the issue/problem statement.
    Works across different repositories.
    """
    import re

    signals = {
        "file_names": set(),
        "function_names": set(),
        "class_names": set(),
        "error_terms": set(),
        "quoted_terms": set(),
        "path_terms": set(),
    }

    # File names: example.py, user_model.js, SomeClass.java
    file_pattern = r"\b[\w\-]+\.(py|js|ts|java|cpp|c|h|hpp|go|rs|rb|php|cs|scala|kt|swift|sql|yaml|yml|json|toml|ini|md)\b"
    for match in re.finditer(file_pattern, query):
        signals["file_names"].add(match.group(0))

    # Paths: package/module/file.py
    path_pattern = r"\b(?:[\w\-]+/)+[\w\-]+\.\w+\b"
    for match in re.finditer(path_pattern, query):
        signals["path_terms"].add(match.group(0))

    # Function-like names: snake_case, camelCase followed by () sometimes
    func_pattern = r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\s*\("
    for match in re.finditer(func_pattern, query):
        signals["function_names"].add(match.group(0).replace("(", "").strip())

    # Snake_case identifiers mentioned directly
    snake_pattern = r"\b[a-z_]+_[a-zA-Z0-9_]+\b"
    for match in re.finditer(snake_pattern, query):
        signals["function_names"].add(match.group(0))

    # Class names: PascalCase
    class_pattern = r"\b[A-Z][a-zA-Z0-9]+(?:[A-Z][a-zA-Z0-9]+)+\b"
    for match in re.finditer(class_pattern, query):
        signals["class_names"].add(match.group(0))

    # Quoted terms: "something", `something`
    quoted_pattern = r"[`'\"]([^`'\"]+)[`'\"]"
    for match in re.finditer(quoted_pattern, query):
        term = match.group(1).strip()
        if len(term) >= 3:
            signals["quoted_terms"].add(term)

    # Error-related lines
    error_keywords = ["error", "exception", "traceback", "failed", "failure", "bug", "crash"]
    for line in query.splitlines():
        lower = line.lower()
        if any(k in lower for k in error_keywords):
            clean = line.strip()
            if len(clean) >= 5:
                signals["error_terms"].add(clean)

    return signals

def _compute_general_boost(query: str, text: str, path: str) -> float:
    """
    General-purpose boost score.
    No project-specific hardcoding.
    """
    boost = 0.0

    signals = _extract_query_signals(query)

    text_lower = text.lower()
    path_lower = path.lower()

    # 1. Exact file name match
    for file_name in signals["file_names"]:
        file_lower = file_name.lower()

        if file_lower in path_lower:
            boost += 1.00

        if file_lower in text_lower:
            boost += 0.40

    # 2. Exact path match
    for path_term in signals["path_terms"]:
        path_term_lower = path_term.lower()

        if path_term_lower in path_lower:
            boost += 1.25

        elif path_term_lower.split("/")[-1] in path_lower:
            boost += 0.80

    # 3. Function / method name match
    for func in signals["function_names"]:
        func_lower = func.lower()

        if func_lower in text_lower:
            boost += 0.70

        if func_lower in path_lower:
            boost += 0.25

    # 4. Class name match
    for cls in signals["class_names"]:
        cls_lower = cls.lower()

        if cls_lower in text_lower:
            boost += 0.70

        if cls_lower in path_lower:
            boost += 0.25

    # 5. Quoted / backtick terms are usually important
    for term in signals["quoted_terms"]:
        term_lower = term.lower()

        if term_lower in text_lower:
            boost += 0.60

        if term_lower in path_lower:
            boost += 0.50

    # 6. Error message partial match
    for error_line in signals["error_terms"]:
        words = [
            w.lower()
            for w in error_line.replace(":", " ").replace(",", " ").split()
            if len(w) >= 4
        ]

        if not words:
            continue

        matched = sum(1 for w in words if w in text_lower)

        ratio = matched / len(words)

        if ratio >= 0.60:
            boost += 0.60
        elif ratio >= 0.35:
            boost += 0.30

    # Cap boost so it does not destroy BM25 + dense balance
    return min(boost, 2.50)