"""
Generates a synthetic, labeled dataset for the agent's intent-routing classifier.

The agent needs to decide, for each user message, which tool should handle it:
  - document_qa   -> ask the indexed documents a question (existing RAG pipeline)
  - calculator    -> evaluate an arithmetic expression
  - summarize     -> produce a summary of the indexed document(s)
  - out_of_scope  -> chit-chat / anything unrelated to the above

This script builds the dataset from templates (so it is fully reproducible and
requires no network access / no external data download) and writes it to
data/intent_training_data.json as a flat list of {"text": ..., "label": ...}.
"""
import json
import random
from pathlib import Path

random.seed(42)

TOPICS = [
    "the quarterly revenue", "the project timeline", "customer churn", "the main findings",
    "the methodology", "risk factors", "the budget breakdown", "key recommendations",
    "the hiring plan", "data privacy", "the experiment results", "market competitors",
    "supply chain delays", "the onboarding process", "security vulnerabilities",
    "the pricing model", "employee attrition", "the product roadmap", "compliance requirements",
    "the literature review",
]

DOC_QA_TEMPLATES = [
    "What does the document say about {topic}?",
    "According to the report, what is {topic}?",
    "Can you tell me what the text mentions regarding {topic}?",
    "What are the details on {topic} in the uploaded file?",
    "Does the paper discuss {topic}?",
    "Find information about {topic} in the document.",
    "What page talks about {topic}?",
    "Explain {topic} based on the source material.",
    "What did the author conclude about {topic}?",
    "Is there anything about {topic} in the PDF?",
    "What evidence supports {topic} in the report?",
    "Who is responsible for {topic} according to the document?",
]

SUMMARIZE_TEMPLATES = [
    "Summarize the document.",
    "Can you give me a summary of the uploaded file?",
    "TL;DR this document please.",
    "What are the main points of the report, in brief?",
    "Give me a short overview of everything in the text.",
    "Summarize the key takeaways from the paper.",
    "Condense this document into a few sentences.",
    "What's the gist of the uploaded material?",
    "Provide a high-level summary of all the content.",
    "Can you briefly recap what the document covers?",
]

CALC_OPS = [
    ("+", "plus", "the sum of"),
    ("-", "minus", "the difference between"),
    ("*", "times", "the product of"),
    ("/", "divided by", "the quotient of"),
]

CALC_TEMPLATES = [
    "What is {a} {opword} {b}?",
    "Calculate {a} {sym} {b}.",
    "{a} {opword} {b} equals what?",
    "Compute {phrase} {a} and {b}.",
    "How much is {a} {opword} {b}?",
    "Please work out {a} {sym} {b}.",
]

OUT_OF_SCOPE_EXAMPLES = [
    "Hello, how are you today?",
    "Good morning!",
    "What's the weather like right now?",
    "Tell me a joke.",
    "Who won the cricket match yesterday?",
    "Thanks for your help, that's all for now.",
    "What's your favorite movie?",
    "Can you recommend a good restaurant nearby?",
    "What time is it?",
    "Sing me a song.",
    "What is the capital of France?",
    "How do I cook pasta?",
    "Tell me about your day.",
    "Do you like music?",
    "What's 2 plus two, just kidding, how are you?",
    "Goodbye, see you later!",
    "Is it going to rain tomorrow?",
    "What's the meaning of life?",
    "Can you write me a poem about the ocean?",
    "Who is the president of the United States?",
]


def build_examples():
    examples = []

    doc_qa_rng = random.Random(3)
    for template in DOC_QA_TEMPLATES:
        sampled_topics = doc_qa_rng.sample(TOPICS, 10)
        for topic in sampled_topics:
            examples.append({"text": template.format(topic=topic), "label": "document_qa"})

    for template in SUMMARIZE_TEMPLATES:
        examples.append({"text": template, "label": "summarize"})
        # a few paraphrased variants per template to add volume without hand-writing each one
        examples.append({"text": template.replace("document", "report"), "label": "summarize"})
        examples.append({"text": template.replace("document", "file"), "label": "summarize"})
        examples.append({"text": template.replace("document", "paper"), "label": "summarize"})
        examples.append({"text": template.lower(), "label": "summarize"})

    rng = random.Random(7)
    for template in CALC_TEMPLATES:
        for _ in range(18):
            a, b = rng.randint(1, 500), rng.randint(1, 500)
            sym, opword, phrase = rng.choice(CALC_OPS)
            text = template.format(a=a, b=b, sym=sym, opword=opword, phrase=phrase)
            examples.append({"text": text, "label": "calculator"})

    for text in OUT_OF_SCOPE_EXAMPLES:
        examples.append({"text": text, "label": "out_of_scope"})
    # a few paraphrase repeats so out_of_scope isn't badly underrepresented
    for text in OUT_OF_SCOPE_EXAMPLES:
        examples.append({"text": text + " :)", "label": "out_of_scope"})
    for text in OUT_OF_SCOPE_EXAMPLES[:14]:
        examples.append({"text": text.lower(), "label": "out_of_scope"})

    rng.shuffle(examples)
    return examples


def main():
    examples = build_examples()
    out_path = Path(__file__).parent / "intent_training_data.json"
    out_path.write_text(json.dumps(examples, indent=2))

    by_label = {}
    for ex in examples:
        by_label[ex["label"]] = by_label.get(ex["label"], 0) + 1

    print(f"Wrote {len(examples)} examples to {out_path}")
    for label, count in sorted(by_label.items()):
        print(f"  {label:15s} {count}")


if __name__ == "__main__":
    main()
