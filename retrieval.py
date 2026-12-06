"""Lexical retrieval around the local donor model.

Chunks are formed by grouping entropy-segmented patches up to a byte target,
so retrieval units follow the same segmentation as the rest of the project.
The donor is consumed through the local Ollama API; no network is needed
beyond loopback.
"""

import ast
import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

from segmenter import ByteEntropyPredictor, entropy_segment

ROOT = Path(__file__).resolve().parent
TOKEN_PATTERN = re.compile(r"[a-záéíóúñü0-9_]+")
HEADING_PATTERN = re.compile(rb"Cap\xc3\xadtulo\s+([IVXLCDM]+)\.")
ORDINALS = {
    1: "primero",
    2: "segundo",
    3: "tercero",
    4: "cuarto",
    5: "quinto",
    6: "sexto",
    7: "séptimo",
    8: "octavo",
    9: "noveno",
    10: "décimo",
    11: "undécimo",
    12: "duodécimo",
    13: "decimotercero",
    14: "decimocuarto",
    15: "decimoquinto",
    16: "decimosexto",
    17: "decimoséptimo",
    18: "decimoctavo",
    19: "decimonoveno",
    20: "vigésimo",
}
ABS_THRESHOLD = 3.8
REL_THRESHOLD = 2.5


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _terms(text: str) -> list[str]:
    tokens = tokenize(text)
    bigrams = [f"{left}_{right}" for left, right in zip(tokens, tokens[1:])]
    return tokens + bigrams


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.counters = [Counter(_terms(document)) for document in documents]
        self.lengths = [sum(counter.values()) for counter in self.counters]
        self.average_length = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        )
        document_frequency: Counter = Counter()
        for counter in self.counters:
            document_frequency.update(counter.keys())
        total = len(documents)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        terms = _terms(query)
        if not terms or not self.documents:
            return []
        scores: list[tuple[int, float]] = []
        for index, counter in enumerate(self.counters):
            if self.average_length == 0:
                continue
            score = 0.0
            for term in terms:
                frequency = counter.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self.lengths[index] / self.average_length
                )
                score += self.idf[term] * frequency * (self.k1 + 1) / denominator
            scores.append((index, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return [(index, score) for index, score in scores[:top_k] if score > 0]


def group_patches(patches: list[bytes], target_bytes: int = 1200) -> list[bytes]:
    chunks: list[bytes] = []
    current = bytearray()
    for patch in patches:
        if current and len(current) + len(patch) > target_bytes:
            chunks.append(bytes(current))
            current = bytearray()
        current.extend(patch)
    if current:
        chunks.append(bytes(current))
    return chunks


def build_chunks(data: bytes, target_bytes: int = 1200) -> list[str]:
    predictor = ByteEntropyPredictor.train(data)
    patches = entropy_segment(data, predictor, ABS_THRESHOLD, REL_THRESHOLD)
    return [
        chunk.decode("utf-8", errors="ignore")
        for chunk in group_patches(patches, target_bytes)
    ]


def _roman_to_int(numeral: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for symbol in reversed(numeral):
        value = values[symbol]
        total += -value if value < previous else value
        previous = max(previous, value)
    return total


def build_heading_chunks(data: bytes, target_bytes: int = 1200) -> list[str]:
    """Chunk by segments, prefixing each chunk with its normalized chapter."""
    matches = list(HEADING_PATTERN.finditer(data))
    if not matches:
        return build_chunks(data, target_bytes)

    chunks: list[str] = []
    starts = [0] + [match.start() for match in matches]
    headings = [""] + [match.group(1).decode("ascii") for match in matches]
    for position, (start, numeral) in enumerate(zip(starts, headings, strict=True)):
        end = starts[position + 1] if position + 1 < len(starts) else len(data)
        segment_chunks = build_chunks(data[start:end], target_bytes)
        if numeral:
            number = _roman_to_int(numeral)
            ordinal = ORDINALS.get(number, str(number))
            prefix = f"capítulo {ordinal} capítulo {numeral.lower()} capítulo {number}"
            segment_chunks = [f"{prefix}\n{chunk}" for chunk in segment_chunks]
        chunks.extend(segment_chunks)
    return chunks


def build_code_chunks(files: dict[str, str], target_bytes: int = 1200) -> list[str]:
    """Chunk Python files by top-level definition, keeping module constants."""

    def node_start(node: ast.AST) -> int:
        starts = [node.lineno]  # type: ignore[attr-defined]
        starts.extend(
            decorator.lineno for decorator in getattr(node, "decorator_list", [])
        )
        return min(starts)

    def split_lines(prefix: str, segment_lines: list[str]) -> list[str]:
        parts: list[str] = []
        current: list[str] = []
        current_len = len(prefix.encode("utf-8"))
        for line in segment_lines:
            line_len = len(line.encode("utf-8")) + 1
            if current and current_len + line_len > target_bytes:
                parts.append(prefix + "\n".join(current))
                current = []
                current_len = len(prefix.encode("utf-8"))
            current.append(line)
            current_len += line_len
        if current:
            parts.append(prefix + "\n".join(current))
        return parts

    chunks: list[str] = []
    for filename, text in files.items():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            chunks.extend(build_chunks(text.encode("utf-8"), target_bytes))
            continue
        lines = text.splitlines()
        definitions = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if not definitions:
            chunks.extend(build_chunks(text.encode("utf-8"), target_bytes))
            continue

        first_start = node_start(definitions[0])
        header = "\n".join(lines[: first_start - 1]).strip()
        header_prefix = ""
        if header:
            chunks.extend(split_lines(f"# {filename}\n", header.splitlines()))
            budget = max(0, target_bytes // 3)
            kept: list[str] = []
            used = 0
            for line in header.splitlines():
                size = len(line.encode("utf-8")) + 1
                if kept and used + size > budget:
                    break
                kept.append(line)
                used += size
            header_prefix = "\n".join(kept)

        for node in definitions:
            segment_lines = lines[node_start(node) - 1 : node.end_lineno]
            prefix = f"# {filename} {node.name}\n"
            if header_prefix:
                prefix += f"{header_prefix}\n\n"
            combined = prefix + "\n".join(segment_lines)
            if len(combined.encode("utf-8")) <= target_bytes:
                chunks.append(combined)
            else:
                chunks.extend(split_lines(prefix, segment_lines))

        definition_ids = {id(node) for node in definitions}
        for node in tree.body:
            if id(node) in definition_ids or node.lineno < first_start:
                continue
            segment = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            chunks.append(f"# {filename}\n{segment}")

        spans = sorted(
            (node_start(node) if id(node) in definition_ids else node.lineno, node.end_lineno)
            for node in tree.body
        )
        covered_end = first_start - 1
        gaps: list[list[str]] = []
        for start, end in spans:
            if start > covered_end + 1:
                gaps.append(lines[covered_end : start - 1])
            covered_end = max(covered_end, end)
        if covered_end < len(lines):
            gaps.append(lines[covered_end:])
        for gap_lines in gaps:
            if any(line.strip() for line in gap_lines):
                chunks.extend(split_lines(f"# {filename}\n", gap_lines))
    return chunks


def load_code_files() -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(ROOT.glob("*.py")):
        if path.name in {"retrieval.py", "real_corpus.py"}:
            continue
        files[path.name] = path.read_text(encoding="utf-8", errors="ignore")
    return files


def load_corpus_bytes(source: str) -> bytes:
    if source == "spanish":
        paths = sorted((ROOT / "data" / "raw" / "spanish").glob("*.txt"))
    elif source == "code":
        return b"\n\n".join(
            text.encode("utf-8") for text in load_code_files().values()
        )
    else:
        raise ValueError(f"unknown source: {source}")
    return b"".join(path.read_bytes() for path in paths)


def build_index(source: str, target_bytes: int = 1200) -> tuple[BM25Index, list[str]]:
    if source == "code":
        chunks = build_code_chunks(load_code_files(), target_bytes)
        return BM25Index(chunks), chunks
    data = load_corpus_bytes(source)
    if source == "spanish":
        chunks = build_heading_chunks(data, target_bytes)
    else:
        chunks = build_chunks(data, target_bytes)
    return BM25Index(chunks), chunks


def ask_donor(question: str, chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "Responde en español usando solo el contexto. Si el contexto no "
        "contiene la respuesta, dilo.\n\n"
        f"Contexto:\n{context}\n\nPregunta:\n{question}"
    )
    payload = json.dumps(
        {
            "model": "qwen2.5:3b",
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 192},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    return str(result["message"]["content"])


def main() -> None:
    cases = [
        (
            "spanish",
            "Según el capítulo tercero, ¿qué hace don Quijote en la venta antes de partir, en especial al velar las armas?",
        ),
        (
            "code",
            "¿Qué hace la función lr_at_step y qué curva de tasa sigue?",
        ),
    ]
    for source, question in cases:
        index, chunks = build_index(source)
        hits = index.search(question, top_k=5)
        retrieved = [chunks[index] for index, _score in hits]
        print(f"{source}: chunks={len(chunks)} hits={hits}", flush=True)
        answer = ask_donor(question, retrieved)
        print(f"{source} answer: {answer[:400]}", flush=True)


if __name__ == "__main__":
    main()
