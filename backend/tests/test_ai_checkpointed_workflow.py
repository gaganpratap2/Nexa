
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.ai.orchestration.checkpointed_workflow import (
    build_checkpointed_ai_workflow,
    execute_checkpointed_workflow,
)
from app.ai.orchestration.state import AIWorkflowRequest
from app.ai.orchestration.checkpointed_workflow import (
    AIWorkflowRuntimeContext,
    resume_checkpointed_workflow,
)


class FakeInferenceService:
    def __init__(self, result):
        self.result = result
        self.called = False

    def predict(self, model_name, records, model_alias):
        self.called = True
        assert model_name == "test-model"
        assert records == [{"feature": "private-input"}]
        assert model_alias == "champion"
        return self.result


def fake_rag_runner(result):
    def run(**kwargs):
        assert kwargs["query"] == "private query"
        assert kwargs["top_k"] == 5
        return result

    return run


def assert_safe_checkpoint(snapshot, workflow_id):
    values = snapshot.values

    # Only the five approved fields may be checkpointed.
    assert set(values) == {
        "workflow_id",
        "status",
        "completed_nodes",
        "run_rag",
        "run_ml",
    }

    assert values["workflow_id"] == workflow_id
    assert values["status"] == "completed"

    # No request, database, organization, model input or output.
    forbidden_keys = {
        "db",
        "organization_id",
        "request",
        "answer_generator",
        "inference_service",
        "rag_result",
        "prediction_result",
        "records",
        "query",
        "predictions",
    }

    assert forbidden_keys.isdisjoint(values.keys())


def test_rag_workflow_checkpoints_only_safe_metadata():
    rag_output = object()
    checkpointer = MemorySaver()
    graph = build_checkpointed_ai_workflow(checkpointer)

    execution = execute_checkpointed_workflow(
        graph=graph,
        db=object(),
        organization_id=uuid4(),
        request=AIWorkflowRequest(
            query="private query",
            include_rag=True,
        ),
        answer_generator=lambda prompt, context: "private answer",
        rag_runner=fake_rag_runner(rag_output),
    )

    config = {
        "configurable": {
            "thread_id": execution.workflow_id,
        }
    }

    snapshot = graph.get_state(config)

    assert execution.result.rag_result is rag_output
    assert execution.result.prediction_result is None
    assert snapshot.values["completed_nodes"] == ["rag"]
    assert snapshot.values["run_rag"] is True
    assert snapshot.values["run_ml"] is False

    assert_safe_checkpoint(snapshot, execution.workflow_id)


def test_ml_workflow_checkpoints_only_safe_metadata():
    prediction_output = object()
    inference_service = FakeInferenceService(prediction_output)

    checkpointer = MemorySaver()
    graph = build_checkpointed_ai_workflow(checkpointer)

    execution = execute_checkpointed_workflow(
        graph=graph,
        db=object(),
        organization_id=uuid4(),
        request=AIWorkflowRequest(
            include_rag=False,
            model_name="test-model",
            records=[{"feature": "private-input"}],
        ),
        inference_service=inference_service,
    )

    config = {
        "configurable": {
            "thread_id": execution.workflow_id,
        }
    }

    snapshot = graph.get_state(config)

    assert inference_service.called is True
    assert execution.result.rag_result is None
    assert execution.result.prediction_result is prediction_output
    assert snapshot.values["completed_nodes"] == ["ml"]
    assert snapshot.values["run_rag"] is False
    assert snapshot.values["run_ml"] is True

    assert_safe_checkpoint(snapshot, execution.workflow_id)


def test_combined_workflow_keeps_results_out_of_checkpoint():
    rag_output = object()
    prediction_output = object()

    inference_service = FakeInferenceService(prediction_output)

    checkpointer = MemorySaver()
    graph = build_checkpointed_ai_workflow(checkpointer)

    execution = execute_checkpointed_workflow(
        graph=graph,
        db=object(),
        organization_id=uuid4(),
        request=AIWorkflowRequest(
            query="private query",
            include_rag=True,
            model_name="test-model",
            records=[{"feature": "private-input"}],
        ),
        answer_generator=lambda prompt, context: "private answer",
        inference_service=inference_service,
        rag_runner=fake_rag_runner(rag_output),
    )

    config = {
        "configurable": {
            "thread_id": execution.workflow_id,
        }
    }

    snapshot = graph.get_state(config)

    assert execution.result.rag_result is rag_output
    assert execution.result.prediction_result is prediction_output

    assert snapshot.values["completed_nodes"] == ["rag", "ml"]
    assert_safe_checkpoint(snapshot, execution.workflow_id)


def test_invalid_rag_runner_is_rejected():
    graph = build_checkpointed_ai_workflow(MemorySaver())

    with pytest.raises(ValueError, match="rag_runner"):
        execute_checkpointed_workflow(
            graph=graph,
            db=object(),
            organization_id=uuid4(),
            request=AIWorkflowRequest(query="test"),
            answer_generator=lambda prompt, context: "answer",
            rag_runner=None,
        )



def test_interrupted_workflow_resumes_from_last_checkpoint():
    workflow_id = str(uuid4())
    checkpointer = MemorySaver()
    graph = build_checkpointed_ai_workflow(checkpointer)

    rag_output = object()
    prediction_output = object()
    rag_calls = []

    def tracking_rag_runner(**kwargs):
        rag_calls.append(kwargs["query"])
        return rag_output

    class FailingInferenceService:
        def predict(self, model_name, records, model_alias):
            raise RuntimeError("Simulated temporary ML failure.")

    request = AIWorkflowRequest(
        query="private query",
        include_rag=True,
        model_name="test-model",
        records=[{"feature": "private-input"}],
    )

    config = {
        "configurable": {
            "thread_id": workflow_id,
        }
    }

    initial_state = {
        "workflow_id": workflow_id,
        "status": "started",
        "completed_nodes": [],
        "run_rag": True,
        "run_ml": True,
    }

    first_context = AIWorkflowRuntimeContext(
        db=object(),
        organization_id=uuid4(),
        request=request,
        answer_generator=lambda prompt, context: "private answer",
        inference_service=FailingInferenceService(),
        rag_runner=tracking_rag_runner,
    )

    # First execution: RAG succeeds, ML fails.
    with pytest.raises(RuntimeError, match="Simulated temporary ML failure"):
        graph.invoke(
            initial_state,
            config=config,
            context=first_context,
        )

    interrupted_snapshot = graph.get_state(config)

    assert interrupted_snapshot.values["completed_nodes"] == ["rag"]
    assert interrupted_snapshot.values["status"] == "running"
    assert "ml" in interrupted_snapshot.next
    assert rag_calls == ["private query"]

    # Second execution: supply fresh runtime dependencies.
    resumed = resume_checkpointed_workflow(
        graph=graph,
        workflow_id=workflow_id,
        db=object(),
        organization_id=first_context.organization_id,
        request=request,
        answer_generator=lambda prompt, context: "private answer",
        inference_service=FakeInferenceServiceForResume(prediction_output),
        rag_runner=tracking_rag_runner,
    )

    final_snapshot = graph.get_state(config)

    assert resumed.workflow_id == workflow_id
    assert resumed.result.rag_result is None
    assert resumed.result.prediction_result is prediction_output

    assert final_snapshot.values["status"] == "completed"
    assert final_snapshot.values["completed_nodes"] == ["rag", "ml"]

    # RAG was not repeated during resume.
    assert rag_calls == ["private query"]

    assert_safe_checkpoint(final_snapshot, workflow_id)


class FakeInferenceServiceForResume:
    def __init__(self, result):
        self.result = result

    def predict(self, model_name, records, model_alias):
        assert model_name == "test-model"
        assert records == [{"feature": "private-input"}]
        assert model_alias == "champion"
        return self.result



def test_workflow_checkpoints_are_isolated():
    checkpointer = MemorySaver()
    graph = build_checkpointed_ai_workflow(checkpointer)

    first_execution = execute_checkpointed_workflow(
        graph=graph,
        db=object(),
        organization_id=uuid4(),
        request=AIWorkflowRequest(
            query="private query",
            include_rag=True,
        ),
        answer_generator=lambda prompt, context: "first answer",
        rag_runner=fake_rag_runner(object()),
    )

    second_execution = execute_checkpointed_workflow(
        graph=graph,
        db=object(),
        organization_id=uuid4(),
        request=AIWorkflowRequest(
            query="private query",
            include_rag=True,
        ),
        answer_generator=lambda prompt, context: "second answer",
        rag_runner=fake_rag_runner(object()),
    )

    assert first_execution.workflow_id != second_execution.workflow_id

    first_snapshot = graph.get_state({
        "configurable": {"thread_id": first_execution.workflow_id}
    })
    second_snapshot = graph.get_state({
        "configurable": {"thread_id": second_execution.workflow_id}
    })

    assert first_snapshot.values["workflow_id"] == first_execution.workflow_id
    assert second_snapshot.values["workflow_id"] == second_execution.workflow_id

    assert first_snapshot.values["completed_nodes"] == ["rag"]
    assert second_snapshot.values["completed_nodes"] == ["rag"]

    assert_safe_checkpoint(first_snapshot, first_execution.workflow_id)
    assert_safe_checkpoint(second_snapshot, second_execution.workflow_id)


def test_unknown_workflow_cannot_be_resumed():
    graph = build_checkpointed_ai_workflow(MemorySaver())

    with pytest.raises(ValueError, match="No checkpoint exists"):
        resume_checkpointed_workflow(
            graph=graph,
            workflow_id=str(uuid4()),
            db=object(),
            organization_id=uuid4(),
            request=AIWorkflowRequest(
                query="private query",
                include_rag=True,
            ),
            answer_generator=lambda prompt, context: "answer",
            rag_runner=fake_rag_runner(object()),
        )


def test_completed_workflow_cannot_be_resumed():
    graph = build_checkpointed_ai_workflow(MemorySaver())

    execution = execute_checkpointed_workflow(
        graph=graph,
        db=object(),
        organization_id=uuid4(),
        request=AIWorkflowRequest(
            query="private query",
            include_rag=True,
        ),
        answer_generator=lambda prompt, context: "answer",
        rag_runner=fake_rag_runner(object()),
    )

    with pytest.raises(ValueError, match="already completed"):
        resume_checkpointed_workflow(
            graph=graph,
            workflow_id=execution.workflow_id,
            db=object(),
            organization_id=uuid4(),
            request=AIWorkflowRequest(
                query="private query",
                include_rag=True,
            ),
            answer_generator=lambda prompt, context: "answer",
            rag_runner=fake_rag_runner(object()),
        )


def test_resume_rejects_mismatched_rag_configuration():
    workflow_id = str(uuid4())
    graph = build_checkpointed_ai_workflow(MemorySaver())

    original_request = AIWorkflowRequest(
        query="private query",
        include_rag=True,
        model_name="test-model",
        records=[{"feature": "private-input"}],
    )

    class FailingInferenceService:
        def predict(self, model_name, records, model_alias):
            raise RuntimeError("Simulated temporary ML failure.")

    config = {
        "configurable": {
            "thread_id": workflow_id,
        }
    }

    initial_state = {
        "workflow_id": workflow_id,
        "status": "started",
        "completed_nodes": [],
        "run_rag": True,
        "run_ml": True,
    }

    context = AIWorkflowRuntimeContext(
        db=object(),
        organization_id=uuid4(),
        request=original_request,
        answer_generator=lambda prompt, context: "answer",
        inference_service=FailingInferenceService(),
        rag_runner=fake_rag_runner(object()),
    )

    with pytest.raises(RuntimeError, match="Simulated temporary ML failure"):
        graph.invoke(
            initial_state,
            config=config,
            context=context,
        )

    changed_request = AIWorkflowRequest(
        include_rag=False,
        model_name="test-model",
        records=[{"feature": "private-input"}],
    )

    with pytest.raises(ValueError, match="RAG configuration does not match"):
        resume_checkpointed_workflow(
            graph=graph,
            workflow_id=workflow_id,
            db=object(),
            organization_id=context.organization_id,
            request=changed_request,
            inference_service=object(),
        )



def test_resume_rejects_invalid_workflow_id():
    graph = build_checkpointed_ai_workflow(MemorySaver())

    with pytest.raises(ValueError, match="valid UUID"):
        resume_checkpointed_workflow(
            graph=graph,
            workflow_id="not-a-valid-uuid",
            db=object(),
            organization_id=uuid4(),
            request=AIWorkflowRequest(
                query="private query",
                include_rag=True,
            ),
            answer_generator=lambda prompt, context: "answer",
        )