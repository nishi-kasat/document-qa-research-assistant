"""
Standalone sanity check for the agent (no Streamlit needed). Builds a small
vector index from sample_document.txt using the zero-dependency TF-IDF
embedding fallback, then runs a handful of messages through the agent and
prints the routing decision + answer for each. Not part of the app itself —
just for verifying the agent wiring end to end.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_chain import RAGChainManager
from src.agent.agent import ToolCallingAgent

ROOT = Path(__file__).resolve().parent.parent


def build_rag_chain():
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    raw_bytes = (ROOT / "sample_document.txt").read_bytes()
    docs = processor.load_text_bytes(raw_bytes, "sample_document.txt")
    chunks = processor.text_splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"chunk_{i+1}"

    vec_manager = VectorStoreManager(embedding_choice="Local: Scikit-Learn TF-IDF (Ultra Fast)")
    vec_manager.create_vector_store(chunks)

    rag_chain = RAGChainManager(
        vector_store_manager=vec_manager,
        provider="Offline / Mock Engine",
        strict_mode=False,
        score_threshold=0.05,
        top_k=4,
    )
    return rag_chain


def main():
    rag_chain = build_rag_chain()
    agent = ToolCallingAgent(rag_chain)
    print(f"Intent router backend: {agent.router.backend}\n")

    test_messages = [
        "What does the document say about the main topic?",
        "Summarize the document",
        "What is 128 times 37?",
        "Hello, how are you today?",
    ]
    for msg in test_messages:
        result = agent.run(msg)
        print(f"> {msg}")
        print(f"  tool={result['selected_tool']}  method={result['routing_method']}  "
              f"confidence={result.get('confidence')}")
        print(f"  answer: {result['final_answer'][:200]}")
        print()


if __name__ == "__main__":
    main()
