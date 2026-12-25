
import pytest

from app.ai.orchestration.graph_inspector import (
    inspect_ai_workflow_graph,
)
from app.ai.orchestration.langgraph_workflow import (
    build_ai_workflow_graph,
)


def test_graph_inspection_returns_nodes_and_edges():
    graph = build_ai_workflow_graph()

    result = inspect_ai_workflow_graph(graph)

    assert "nodes" in result
    assert "edges" in result
    assert "mermaid" in result

    assert "rag" in result["nodes"]
    assert "ml" in result["nodes"]

    assert isinstance(result["edges"], list)
    assert isinstance(result["mermaid"], str)


def test_graph_inspection_does_not_expose_workflow_state():
    graph = build_ai_workflow_graph()

    result = inspect_ai_workflow_graph(graph)

    output = str(result)

    assert "answer_generator" not in output
    assert "prediction_result" not in output
    assert "organization_id" not in output


def test_graph_inspection_rejects_invalid_graph():
    with pytest.raises(ValueError):
        inspect_ai_workflow_graph(object())


def test_graph_contains_expected_execution_connections():
    graph = build_ai_workflow_graph()

    result = inspect_ai_workflow_graph(graph)

    edges = {
        (edge["source"], edge["target"])
        for edge in result["edges"]
    }

    assert ("__start__", "rag") in edges
    assert ("__start__", "ml") in edges
    assert ("rag", "ml") in edges
    assert ("ml", "__end__") in edges
