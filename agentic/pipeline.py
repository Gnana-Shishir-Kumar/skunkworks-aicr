#!/usr/bin/env python3
"""LangGraph 2-agent pipeline that calls a local vLLM OpenAI-compatible server.

Track 3 (Agentic Inference Serving): a Planner agent decomposes a user task;
an Executor agent carries out the plan. Both agents hit the same vLLM endpoint
so we can study multi-turn / multi-agent demand patterns on the serving stack.

Prerequisites:
  - vLLM server listening at VLLM_BASE_URL (default http://localhost:8000/v1)
  - ``openai`` and ``langgraph`` installed (see setup.sh)

Usage:
  python agentic/pipeline.py "Explain tensor parallelism for LLM inference."
  python -c "from agentic.pipeline import run_pipeline; print(run_pipeline('hi'))"
"""

from __future__ import annotations

import argparse
import operator
import os
import sys
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config — point the OpenAI client at vLLM (not api.openai.com)
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
DEFAULT_MODEL = os.environ.get("MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")


def _make_client(base_url: str = DEFAULT_BASE_URL, api_key: str = DEFAULT_API_KEY) -> OpenAI:
    """Build an OpenAI client aimed at a local / cluster vLLM server."""
    return OpenAI(base_url=base_url, api_key=api_key)


def _chat(
    client: OpenAI,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.2,
) -> str:
    """Single chat completion against the vLLM OpenAI-compatible API."""
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    content = response.choices[0].message.content
    return content or ""


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    """Shared state flowing through the Planner → Executor graph."""

    task: str
    plan: str
    result: str
    # Accumulated message log (optional; useful for debugging multi-turn load)
    messages: Annotated[list[BaseMessage], operator.add]


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
def planner_node(state: AgentState) -> dict[str, Any]:
    """Planner: break the user task into a short, actionable plan."""
    client = _make_client()
    model = DEFAULT_MODEL
    system = (
        "You are the Planner agent in a two-agent research pipeline. "
        "Given a user task, produce a concise numbered plan (3–6 steps) "
        "that an Executor agent can follow. Do not solve the task yourself."
    )
    plan = _chat(client, model=model, system=system, user=state["task"])
    return {
        "plan": plan,
        "messages": [
            SystemMessage(content="Planner invoked"),
            HumanMessage(content=state["task"]),
            AIMessage(content=plan),
        ],
    }


def executor_node(state: AgentState) -> dict[str, Any]:
    """Executor: carry out the Planner's steps and return a final answer."""
    client = _make_client()
    model = DEFAULT_MODEL
    system = (
        "You are the Executor agent. Follow the provided plan to complete "
        "the user task. Return a clear final response; do not invent extra steps."
    )
    user_payload = (
        f"## Task\n{state['task']}\n\n"
        f"## Plan from Planner\n{state['plan']}\n\n"
        "Execute the plan and produce the final answer."
    )
    result = _chat(client, model=model, system=system, user=user_payload)
    return {
        "result": result,
        "messages": [
            SystemMessage(content="Executor invoked"),
            HumanMessage(content=user_payload),
            AIMessage(content=result),
        ],
    }


def build_graph() -> Any:
    """Compile a Planner → Executor StateGraph."""
    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", END)
    return graph.compile()


def run_pipeline(task: str) -> str:
    """Run the 2-agent pipeline on ``task`` and return the Executor's answer.

    Parameters
    ----------
    task:
        Natural-language task string from the user / load generator.

    Returns
    -------
    str
        Final response produced by the Executor agent.
    """
    app = build_graph()
    initial: AgentState = {
        "task": task,
        "plan": "",
        "result": "",
        "messages": [],
    }
    final_state = app.invoke(initial)
    return str(final_state.get("result", ""))


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: accept a task string, print the final response."""
    parser = argparse.ArgumentParser(
        description="LangGraph Planner+Executor pipeline against a vLLM endpoint.",
    )
    parser.add_argument(
        "task",
        type=str,
        help="Task string for the Planner / Executor agents.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model name as registered on the vLLM server (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args(argv)

    # Allow CLI overrides without rewriting process-wide defaults mid-import.
    os.environ["VLLM_BASE_URL"] = args.base_url
    os.environ["MODEL"] = args.model

    print(f"[pipeline] base_url={args.base_url} model={args.model}", file=sys.stderr)
    print(f"[pipeline] task={args.task!r}", file=sys.stderr)
    answer = run_pipeline(args.task)
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
