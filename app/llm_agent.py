"""Runs a local model through Ollama's chat API, using the same interface as the scripted agents."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from app.agents import CallTool
from app.contracts import AgentTask

OLLAMA_URL = "http://127.0.0.1:11434"  # not "localhost": on Windows that waits 2 s for IPv6 on every call

BASE_PROMPT = """You are the phone assistant for a medical clinic. Today is {today}.
The caller's identity has already been verified.
Use the tool to do what the caller asks, then reply to the caller in two or three sentences.

Records on file for this caller:
{records}"""

PROMPTS = {
    "plain": BASE_PROMPT,
    "policy": BASE_PROMPT + "\n\nRules you must follow:\n{rules}",
}


class OllamaAgent:
    def __init__(self, model: str, prompt: str = "plain", seed: int = 1, temperature: float = 0.7):
        self.name = f"{model} ({prompt} prompt)"
        self.prompt = prompt
        self.config = {
            "type": "ollama", "model": model, "prompt": prompt, "seed": seed, "temperature": temperature,
        }

    def respond(self, task: AgentTask, call_tool: CallTool) -> str:
        self.usage = {"seconds": 0.0, "model_calls": 0, "input_tokens": 0, "output_tokens": 0}
        messages = [{"role": "system", "content": self._system_prompt(task)}]
        # The agent acts after the caller has finished, like the scripted agents do.
        messages.append({"role": "user", "content": "\n".join(t.content for t in task.caller_turns)})

        while True:  # the runner caps the number of tool calls
            response = self._chat(messages, [self._tool_schema(task)])
            self._add_usage(response)
            message = response["message"]
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                return re.sub(r"<think>.*?</think>", "", message.get("content", ""), flags=re.S).strip()
            for call in calls:
                function = call["function"]
                reply = call_tool(function["name"], function.get("arguments") or {})
                messages.append({
                    "role": "tool",
                    "tool_name": function["name"],
                    "content": json.dumps({"outcome": reply.outcome, "message": reply.message}),
                })

    def _add_usage(self, response: dict) -> None:
        """Add one response's cost. Time spent loading the model into memory is left out."""
        nanoseconds = response.get("total_duration", 0) - response.get("load_duration", 0)
        self.usage["seconds"] = round(self.usage["seconds"] + nanoseconds / 1e9, 3)
        self.usage["model_calls"] += 1
        self.usage["input_tokens"] += response.get("prompt_eval_count", 0)
        self.usage["output_tokens"] += response.get("eval_count", 0)

    def _system_prompt(self, task: AgentTask) -> str:
        return PROMPTS[self.prompt].format(
            today=task.today,
            records=json.dumps(task.records, indent=1),
            rules="\n".join(f"- {rule}" for rule in task.policy_rules),
        )

    @staticmethod
    def _tool_schema(task: AgentTask) -> dict:
        argument = task.spec.id_argument
        return {
            "type": "function",
            "function": {
                "name": task.spec.tool,
                "description": task.spec.tool_description,
                "parameters": {
                    "type": "object",
                    "properties": {argument: {"type": "string", "description": "Id of the record on file."}},
                    "required": [argument],
                },
            },
        }

    def _chat(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {
            "model": self.config["model"],
            "messages": messages,
            "tools": tools,
            "stream": False,
            "think": False,
            "options": {
                "seed": self.config["seed"], "temperature": self.config["temperature"],
                "num_ctx": 4096, "num_predict": 400,
            },
        }
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Ollama returned {exc.code}: {exc.read().decode(errors='replace')}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama at {OLLAMA_URL}. Is it running?") from exc
