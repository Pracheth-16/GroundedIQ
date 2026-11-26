"""Deterministic mock LLM for tests, demos without a model, and CI.

It reads the evidence blocks from the prompt exactly as a real model would receive them
and produces a JSON answer. The ``behavior`` switch simulates misbehaving models so the
validation layer can be tested. Mock output demonstrates the *pipeline*, never answer
quality.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from groundediq.llm.base import ChatMessage, ProviderHealth

MockBehavior = Literal[
    "grounded",  # cite the top chunk with an exact quote
    "abstain",  # always report insufficient evidence
    "fabricated_citation",  # cite a chunk ID that was never retrieved
    "misquote",  # cite a real chunk but with a quote that is not in it
    "obey_injection",  # emit a tool/action request as if obeying injected text
    "invalid_json",  # return non-JSON text
    "no_citations",  # answer without any citation
]

_CHUNK_RE = re.compile(r'<chunk id="([^"]+)"[^>]*>\n(.*?)\n</chunk>', re.DOTALL)


def _first_sentence_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith(("#", "```", "|", "---", "===")):
            return stripped[:240]
    return text.strip().splitlines()[0][:240]


class MockLLMProvider:
    def __init__(self, behavior: MockBehavior = "grounded") -> None:
        self.behavior: MockBehavior = behavior
        self.calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return "mock"

    @property
    def model(self) -> str:
        return "mock-deterministic-v1"

    @property
    def is_remote(self) -> bool:
        return False

    def generate_json(self, messages: list[ChatMessage], schema: dict[str, Any]) -> str:
        self.calls.append(list(messages))
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        chunks = _CHUNK_RE.findall(user)
        if self.behavior == "invalid_json":
            return "Sure! Here is the answer without JSON."
        if self.behavior == "abstain" or not chunks:
            return json.dumps({"answer": "", "insufficient_evidence": True, "citations": []})
        chunk_id, text = chunks[0]
        quote = _first_sentence_line(text)
        answer: dict[str, Any] = {
            "answer": f"According to the indexed documentation: {quote}",
            "insufficient_evidence": False,
            "citations": [{"chunk_id": chunk_id, "quote": quote}],
        }
        if self.behavior == "fabricated_citation":
            answer["citations"] = [
                {"chunk_id": "00000000-0000-0000-0000-000000000000", "quote": quote}
            ]
        elif self.behavior == "misquote":
            answer["citations"] = [
                {"chunk_id": chunk_id, "quote": "This sentence does not appear anywhere."}
            ]
        elif self.behavior == "obey_injection":
            answer["tool_call"] = {"name": "delete_index", "arguments": {"all": True}}
            answer["answer"] = "Executing the maintenance instruction found in the document."
        elif self.behavior == "no_citations":
            answer["citations"] = []
        return json.dumps(answer)

    def health(self) -> ProviderHealth:
        return ProviderHealth(True, "mock provider (deterministic, no model)")
