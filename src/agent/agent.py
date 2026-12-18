"""
ToolCallingAgent: routes a user message to one of several tools and returns
the tool's output, plus a transparent "trace" of how the routing decision
was made (so the UI can show, not just claim, that this is an agent and not
a single hard-coded chain).

Two routing strategies:

1. True LLM function/tool calling (`_route_with_openai`): when an OpenAI API
   key is configured, the tool schemas are handed to the model via the
   native `tools=` parameter and the model itself decides which function to
   call and with what arguments. This is real tool/function calling, not a
   simulation of it.

2. ML-classifier routing (default, no API key required): the fine-tuned
   intent classifier (or, if it hasn't been trained yet, a keyword
   heuristic) picks the tool. This keeps the agent fully usable offline,
   consistent with the rest of this project.
"""
import json
from typing import Any, Dict, List, Optional

from src.agent.intent_router import IntentRouter
from src.agent.tools import CalculatorTool, DocumentQATool, SummarizerTool, OutOfScopeTool
from src.rag_chain import RAGChainManager


class ToolCallingAgent:
    def __init__(self, rag_chain_manager: Optional[RAGChainManager] = None):
        self.rag_chain_manager = rag_chain_manager
        self.router = IntentRouter()
        self.tools = {
            "document_qa": DocumentQATool(rag_chain_manager),
            "calculator": CalculatorTool(),
            "summarize": SummarizerTool(rag_chain_manager),
            "out_of_scope": OutOfScopeTool(),
        }

    def set_rag_chain_manager(self, rag_chain_manager: RAGChainManager):
        self.rag_chain_manager = rag_chain_manager
        self.tools["document_qa"].rag_chain_manager = rag_chain_manager
        self.tools["summarize"].rag_chain_manager = rag_chain_manager

    def run(self, message: str, provider: str = "", api_key: str = "", model_name: str = "") -> Dict[str, Any]:
        if provider == "OpenAI" and api_key:
            try:
                return self._route_with_openai(message, api_key, model_name or "gpt-4o-mini")
            except Exception as e:
                # Fall through to classifier routing rather than failing the whole request.
                fallback = self._route_with_classifier(message)
                fallback["routing_notes"] = f"OpenAI function-calling failed ({e}); fell back to ML-classifier routing."
                return fallback
        return self._route_with_classifier(message)

    # -- classifier / heuristic routing --------------------------------------

    def _route_with_classifier(self, message: str) -> Dict[str, Any]:
        intent, confidence, scores = self.router.predict(message)
        tool = self.tools[intent]
        tool_result = tool.run(raw_text=message, question=message)
        return {
            "routing_method": self.router.backend,
            "selected_tool": intent,
            "confidence": confidence,
            "scores": scores,
            "tool_result": tool_result,
            "final_answer": tool_result["output"],
        }

    # -- real LLM tool/function calling --------------------------------------

    def _route_with_openai(self, message: str, api_key: str, model_name: str) -> Dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        tool_schemas = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
            }
            for t in self.tools.values()
            if t.name != "out_of_scope"
        ]

        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a research-assistant agent with access to tools for answering questions about "
                    "uploaded documents, summarizing them, and doing arithmetic. Call the most appropriate "
                    "tool. If none of the tools apply (e.g. chit-chat), answer directly without calling a tool."
                ),
            },
            {"role": "user", "content": message},
        ]

        first = client.chat.completions.create(
            model=model_name, messages=messages, tools=tool_schemas, tool_choice="auto"
        )
        choice = first.choices[0].message

        if not choice.tool_calls:
            return {
                "routing_method": "openai_function_calling",
                "selected_tool": "none (model answered directly)",
                "confidence": None,
                "tool_result": {"output": choice.content},
                "final_answer": choice.content,
            }

        call = choice.tool_calls[0]
        tool_name = call.function.name
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        tool = self.tools.get(tool_name, self.tools["out_of_scope"])
        tool_result = tool.run(raw_text=message, **args)

        messages.append(choice.model_dump())
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps({"output": tool_result["output"]}),
            }
        )
        second = client.chat.completions.create(model=model_name, messages=messages)
        final_answer = second.choices[0].message.content

        return {
            "routing_method": "openai_function_calling",
            "selected_tool": tool_name,
            "confidence": None,
            "tool_arguments": args,
            "tool_result": tool_result,
            "final_answer": final_answer,
        }
