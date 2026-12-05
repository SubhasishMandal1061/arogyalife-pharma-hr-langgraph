"""
Simple LangGraph Agent Demo

Demonstrates the core building blocks of LangGraph:
  - State: shared data passed between nodes
  - Nodes: Python functions (plain logic + one LLM node using Groq or DeepSeek)
  - Edges: directed connections defining execution order (START -> ... -> END)
  - Graph visualization: saves a PNG diagram of the compiled agent graph
"""

from pathlib import Path
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from models import get_model, which_provider


# 1. Define the shared State that flows along the edges between nodes.
class AgentState(TypedDict):
    topic: str
    prompt: str
    llm_response: str
    final_output: str


# Initialize the configured LLM (Groq if GROQ_API_KEY is set, otherwise DeepSeek).
llm = get_model(temperature=0.2, max_tokens=200)


# 2. Define the Nodes.
def prepare_prompt(state: AgentState) -> dict:
    """Plain Python node: normalizes the topic and builds a clear prompt."""
    clean_topic = state["topic"].strip()
    prompt = (
        f"Explain '{clean_topic}' in two concise sentences "
        "for someone learning AI agents."
    )
    print(f"[Node: prepare_prompt] Built prompt for topic: {clean_topic!r}")
    return {"topic": clean_topic, "prompt": prompt}


def call_llm(state: AgentState) -> dict:
    """LLM node: invokes Groq or DeepSeek to answer the prepared prompt."""
    provider = which_provider()
    print(f"[Node: call_llm] Invoking {provider} model...")
    response = llm.invoke(state["prompt"])
    return {"llm_response": response.content.strip()}


def format_output(state: AgentState) -> dict:
    """Plain Python node: packages the LLM response into a final formatted output."""
    print("[Node: format_output] Formatting final response...")
    formatted = (
        f"Topic: {state['topic']}\n"
        f"Provider: {which_provider()}\n"
        f"Answer: {state['llm_response']}"
    )
    return {"final_output": formatted}


def build_agent():
    """Assemble nodes and edges into a compiled LangGraph."""
    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("prepare_prompt", prepare_prompt)
    builder.add_node("call_llm", call_llm)
    builder.add_node("format_output", format_output)

    # Connect nodes with edges
    builder.add_edge(START, "prepare_prompt")
    builder.add_edge("prepare_prompt", "call_llm")
    builder.add_edge("call_llm", "format_output")
    builder.add_edge("format_output", END)

    return builder.compile()


def save_graph_image(graph, output_path: Path) -> None:
    """Render the compiled LangGraph as a PNG image (with ASCII fallback)."""
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        output_path.write_bytes(png_bytes)
        print(f"[Graph Image] Saved diagram to: {output_path}")
    except Exception as exc:
        print(f"[Graph Image] Could not render PNG ({exc}). ASCII diagram:")
        print(graph.get_graph().draw_ascii())


def main() -> None:
    provider = which_provider()
    if provider == "none":
        raise SystemExit("No API key found. Add GROQ_API_KEY or DEEPSEEK_API_KEY to .env.")

    print(f"=== Running Simple LangGraph Agent (LLM Provider: {provider}) ===")
    graph = build_agent()

    image_path = Path(__file__).resolve().parent / "simple_langgraph_agent.png"
    save_graph_image(graph, image_path)

    initial_state: AgentState = {
        "topic": "  LangGraph nodes and edges  ",
        "prompt": "",
        "llm_response": "",
        "final_output": "",
    }
    result = graph.invoke(initial_state)

    print("\n=== Final Result ===")
    print(result["final_output"])


if __name__ == "__main__":
    main()
