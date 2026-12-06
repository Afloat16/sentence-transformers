from __future__ import annotations

import pytest
import torch

from sentence_transformers.sentence_transformer.modules import WeightedLayerPooling


@pytest.mark.parametrize("layer_start", [0, 4, 12])
@pytest.mark.parametrize("as_tuple", [False, True])
def test_weighted_layer_pooling_outputs_and_gradients(layer_start, as_tuple):
    torch.manual_seed(42)
    layers = [torch.randn(2, 3, 5, requires_grad=True) for _ in range(13)]
    reference_layers = [layer.detach().clone().requires_grad_() for layer in layers]
    weights = torch.arange(1, 14 - layer_start, dtype=torch.float32)
    pool = WeightedLayerPooling(5, layer_start=layer_start, layer_weights=torch.nn.Parameter(weights.clone()))
    reference_weights = weights.clone().requires_grad_()
    features = {"all_layer_embeddings": tuple(layers) if as_tuple else layers}

    actual = pool(features)["token_embeddings"]
    expected = (
        sum(weight * layer for weight, layer in zip(reference_weights, reference_layers[layer_start:]))
        / reference_weights.sum()
    )

    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(pool.layer_weights.grad, reference_weights.grad)
    for layer, reference in zip(layers[layer_start:], reference_layers[layer_start:]):
        torch.testing.assert_close(layer.grad, reference.grad)


def test_weighted_layer_pooling_without_hidden_states():
    features = {"token_embeddings": torch.randn(2, 3, 5)}
    assert WeightedLayerPooling(5)(features) is features
