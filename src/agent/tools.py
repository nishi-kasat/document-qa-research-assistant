"""
Tools the agent can call. Each tool is a plain Python callable with a name,
a short description (used both for the sidebar/UI and as the JSON-schema
"description" field when we hand these off to an LLM's native function-calling
API), and a `run(**kwargs)` method.
"""
import ast
import operator as op
import re
from typing import Any, Dict, Optional

from src.rag_chain import RAGChainManager


# --- Calculator -----------------------------------------------------------

_ALLOWED_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed.")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


_WORD_TO_OP = {
    "plus": "+", "added to": "+", "sum of": "+",
    "minus": "-", "difference between": "-",
    "times": "*", "multiplied by": "*", "product of": "*",
    "divided by": "/", "quotient of": "/",
}


def _normalize_expression(text: str) -> str:
    t = text.lower()
    for word, sym in _WORD_TO_OP.items():
        t = t.replace(word, f" {sym} ")
    # keep only characters that can legitimately appear in a numeric expression
    t = re.sub(r"[^0-9+\-*/().\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class CalculatorTool:
    name = "calculator"
    description = (
        "Evaluate a basic arithmetic expression (add, subtract, multiply, divide). "
        "Use this when the user asks a math question, e.g. 'what is 23 times 47?'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The arithmetic expression to evaluate, e.g. '23 * 47'.",
            }
        },
        "required": ["expression"],
    }

    def run(self, expression: Optional[str] = None, raw_text: str = "", **_) -> Dict[str, Any]:
        expr = expression if expression else _normalize_expression(raw_text)
        try:
            tree = ast.parse(expr, mode="eval")
            result = _safe_eval(tree)
            return {"tool": self.name, "output": f"{expr.strip()} = {result}", "expression": expr, "result": result}
        except Exception as e:
            return {
                "tool": self.name,
                "output": f"I couldn't evaluate that as a numeric expression ({e}). Could you rephrase it as plain arithmetic, e.g. '23 * 47'?",
                "expression": expr,
                "error": str(e),
            }


# --- Document Q&A (wraps the existing RAG pipeline) ------------------------

class DocumentQATool:
    name = "document_qa"
    description = (
        "Answer a question using the currently indexed document(s), with citations. "
        "Use this for any question about the content of the uploaded files."
    )
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The user's question about the document(s)."}
        },
        "required": ["question"],
    }

    def __init__(self, rag_chain_manager: Optional[RAGChainManager]):
        self.rag_chain_manager = rag_chain_manager

    def run(self, question: Optional[str] = None, raw_text: str = "", **_) -> Dict[str, Any]:
        q = question or raw_text
        if self.rag_chain_manager is None:
            return {
                "tool": self.name,
                "output": "No documents are indexed yet. Upload and process a document in the main tab first.",
            }
        result = self.rag_chain_manager.query(q)
        return {"tool": self.name, "output": result["answer"], "citations": result["citations"], "raw_result": result}


# --- Summarizer (reuses the RAG pipeline with a fixed meta-question) ------

class SummarizerTool:
    name = "summarize"
    description = "Summarize the currently indexed document(s) into a short overview."
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, rag_chain_manager: Optional[RAGChainManager]):
        self.rag_chain_manager = rag_chain_manager

    def run(self, raw_text: str = "", **_) -> Dict[str, Any]:
        if self.rag_chain_manager is None:
            return {
                "tool": self.name,
                "output": "No documents are indexed yet. Upload and process a document in the main tab first.",
            }
        prior_top_k = self.rag_chain_manager.top_k
        prior_strict = self.rag_chain_manager.strict_mode
        try:
            self.rag_chain_manager.top_k = max(prior_top_k, 8)
            self.rag_chain_manager.strict_mode = False
            result = self.rag_chain_manager.query(
                "Summarize the main points of this document in a short overview."
            )
        finally:
            self.rag_chain_manager.top_k = prior_top_k
            self.rag_chain_manager.strict_mode = prior_strict
        return {"tool": self.name, "output": result["answer"], "citations": result["citations"], "raw_result": result}


# --- Out of scope -----------------------------------------------------------

class OutOfScopeTool:
    name = "out_of_scope"
    description = "Use this when the message is chit-chat or unrelated to documents or arithmetic."
    parameters = {"type": "object", "properties": {}, "required": []}

    def run(self, raw_text: str = "", **_) -> Dict[str, Any]:
        return {
            "tool": self.name,
            "output": (
                "I'm a document research agent — I can answer questions about your uploaded documents, "
                "summarize them, or do basic arithmetic. That request is outside what I'm set up to do."
            ),
        }
