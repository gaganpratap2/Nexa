
from typing import Any


def inspect_ai_workflow_graph(graph) -> dict[str, Any]:
    """
    Return a safe structural inspection of a compiled
    LangGraph workflow.

    Does not expose workflow state, prompts, records,
    predictions, or document contents.
    """

    if not callable(getattr(graph, "get_graph", None)):
        raise ValueError("A compiled LangGraph workflow is required.")

    drawable_graph = graph.get_graph()

    nodes = sorted(drawable_graph.nodes.keys())

    edges = sorted(
        [
            {
                "source": edge.source,
                "target": edge.target,
            }
            for edge in drawable_graph.edges
        ],
        key=lambda edge: (edge["source"], edge["target"]),
    )

    mermaid_diagram = drawable_graph.draw_mermaid()

    return {
        "nodes": nodes,
        "edges": edges,
        "mermaid": mermaid_diagram,
    }
