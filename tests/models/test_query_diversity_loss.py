import ast
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def diversity_loss():
    # Execute the production loss block without importing LAVIS or loading the model.
    model_path = (
        Path(__file__).resolve().parents[2]
        / "lavis/models/blip2_models/blip2_t5_instruct.py"
    )
    module = ast.parse(model_path.read_text(encoding="utf-8"))
    model = next(
        node for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "Blip2T5Instruct"
    )
    forward = next(
        node for node in model.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    assignments = {
        target.id: index
        for index, node in enumerate(forward.body)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    start = assignments["query_normalized"]
    end = assignments["diversity_loss"]
    block = ast.Module(body=forward.body[start : end + 1], type_ignores=[])
    compiled = compile(block, str(model_path), "exec")

    def calculate(query_hidden):
        scope = {"torch": torch, "query_hidden": query_hidden}
        exec(compiled, scope)
        return scope["diversity_loss"]

    return calculate


def test_identical_queries_have_unit_loss(diversity_loss):
    queries = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], device="cpu")
    assert diversity_loss(queries).item() == pytest.approx(1.0)


def test_orthogonal_queries_have_zero_loss_despite_unit_diagonal(diversity_loss):
    queries = torch.eye(3, device="cpu").unsqueeze(0)
    assert diversity_loss(queries).item() == pytest.approx(0.0, abs=1e-7)


def test_loss_averages_only_off_diagonal_entries(diversity_loss):
    # Only the two ordered pairs between the repeated vectors contribute.
    queries = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], device="cpu")
    assert diversity_loss(queries).item() == pytest.approx(2 / 6)


def test_loss_backpropagates_through_query_normalization(diversity_loss):
    queries = torch.tensor(
        [[[1.0, 0.0], [1.0, 1.0]]], device="cpu", requires_grad=True
    )
    diversity_loss(queries).backward()
    expected_gradient = torch.tensor([[[0.0, 1.0], [0.5, -0.5]]], device="cpu")
    torch.testing.assert_close(queries.grad, expected_gradient, atol=1e-6, rtol=1e-6)


def test_zero_queries_have_finite_zero_loss(diversity_loss):
    queries = torch.zeros((1, 3, 2), device="cpu")
    loss = diversity_loss(queries)
    assert torch.isfinite(loss).item()
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
