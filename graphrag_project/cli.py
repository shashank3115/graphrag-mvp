from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphrag_project.config import GraphRAGConfig
from graphrag_project.llm import build_llm, get_openai_env_status
from graphrag_project.pipeline import GraphRAGPipeline
from graphrag_project.storage import load_index, save_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dependency-light GraphRAG project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index a corpus directory")
    index_parser.add_argument("--input", required=True, help="Folder containing .txt or .md files")
    index_parser.add_argument("--output", required=True, help="Path to save index JSON")
    index_parser.add_argument("--llm", default="none", choices=["none", "offline", "openai"])
    index_parser.add_argument("--chunk-size", type=int, default=600, help="Approximate chunk size in words")
    index_parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap in words")
    index_parser.add_argument("--strict-llm", action="store_true", help="Fail instead of falling back when the LLM errors")

    answer_parser = subparsers.add_parser("answer", help="Answer a query from an existing index")
    answer_parser.add_argument("--index", required=True, help="Path to index JSON")
    answer_parser.add_argument("--query", required=True, help="Question to answer")
    answer_parser.add_argument("--llm", default="none", choices=["none", "offline", "openai"])
    answer_parser.add_argument("--community-level", type=int, default=1, help="Hierarchy level to query")
    answer_parser.add_argument("--strict-llm", action="store_true", help="Fail instead of using heuristic fallback")

    sample_parser = subparsers.add_parser("init-sample", help="Create a small sample corpus")
    sample_parser.add_argument("--output", required=True, help="Directory to create sample files in")

    subparsers.add_parser("check-openai", help="Show whether OpenAI environment variables are configured")
    return parser


def write_sample_corpus(output_dir: str) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    samples = {
        "ai_policy.txt": (
            "OpenAI Research met with the European Commission to discuss AI governance. "
            "Several policymakers argued that transparency standards should grow alongside model capability. "
            "Industry labs and universities also debated evaluation benchmarks and public accountability."
        ),
        "healthcare_ai.txt": (
            "Mercy General Hospital launched a pilot with MedVision Analytics to support radiology workflows. "
            "Doctors emphasized that AI systems should assist diagnosis rather than replace physicians. "
            "Hospital leaders highlighted safety, auditability, and clinical oversight."
        ),
        "energy_transition.txt": (
            "GreenGrid Energy partnered with City Transit Authority on battery storage and grid modernization. "
            "Public officials described the effort as part of a broader climate resilience strategy. "
            "Researchers connected energy infrastructure investment with policy, jobs, and long-term planning."
        ),
    }
    for name, content in samples.items():
        (root / name).write_text(content, encoding="utf-8")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "init-sample":
        write_sample_corpus(args.output)
        print(f"Sample corpus written to {args.output}")
        return

    if args.command == "check-openai":
        print(json.dumps(get_openai_env_status(), indent=2))
        return

    config = GraphRAGConfig()
    if hasattr(args, "chunk_size"):
        config.chunking.chunk_size = args.chunk_size
    if hasattr(args, "chunk_overlap"):
        config.chunking.chunk_overlap = args.chunk_overlap
    if hasattr(args, "strict_llm") and args.strict_llm:
        config.query.strict_llm = True
    if hasattr(args, "community_level"):
        config.query.community_level = args.community_level
    llm_client = build_llm(args.llm)
    pipeline = GraphRAGPipeline(config=config, llm_client=llm_client)

    if args.command == "index":
        index = pipeline.index_directory(args.input)
        save_index(index, args.output)
        print(
            f"Indexed {len(index.documents)} documents, {len(index.chunks)} chunks, "
            f"{len(index.nodes)} nodes, {len(index.edges)} edges, {len(index.communities)} communities."
        )
        return

    if args.command == "answer":
        index = load_index(args.index)
        answer = pipeline.answer(index, args.query)
        print(answer)
        return


if __name__ == "__main__":
    main()
