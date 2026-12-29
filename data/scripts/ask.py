import argparse

from app.core.rag_pipeline import answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask LexRAG a question")
    parser.add_argument("question")
    parser.add_argument(
        "--llm", choices=["auto", "local", "openrouter"], default="auto"
    )
    args = parser.parse_args()

    reply, sources = answer(args.question, args.llm)
    print(reply)
    for i, chunk in enumerate(sources, start=1):
        print(f"[{i}] {chunk.chunk_id}  score={chunk.score:.4f}")
        print(chunk.text[:700], "\n")


if __name__ == "__main__":
    main()
