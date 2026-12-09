from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch

from sentence_transformers.sentence_transformer.losses.contrastive import ContrastiveLoss
from sentence_transformers.sentence_transformer.losses.online_contrastive import OnlineContrastiveLoss

CONTRASTIVE_WARNING = "ContrastiveLoss expects binary labels.*"
ONLINE_WARNING = "OnlineContrastiveLoss expects binary labels.*"


class _EchoModel:
    def __call__(self, sentence_feature: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"sentence_embedding": sentence_feature["sentence_embedding"]}


def _features() -> list[dict[str, torch.Tensor]]:
    return [
        {"sentence_embedding": torch.tensor([[1.0, 0.0], [0.0, 1.0]])},
        {"sentence_embedding": torch.tensor([[0.9, 0.1], [1.0, 0.0]])},
    ]


def test_contrastive_loss_warns_once_for_non_binary_labels() -> None:
    loss = ContrastiveLoss(_EchoModel())
    labels = torch.tensor([1.0, 0.25])

    with pytest.warns(UserWarning, match="ContrastiveLoss expects binary labels"):
        first_value = loss(_features(), labels)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("always", message=CONTRASTIVE_WARNING, category=UserWarning)
        second_value = loss(_features(), labels)

    assert not caught
    assert torch.isfinite(first_value)
    assert torch.isfinite(second_value)


def test_contrastive_loss_does_not_warn_for_binary_labels() -> None:
    loss = ContrastiveLoss(_EchoModel())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("always", message=CONTRASTIVE_WARNING, category=UserWarning)
        value = loss(_features(), torch.tensor([1.0, 0.0]))

    assert not caught
    assert torch.isfinite(value)


@pytest.mark.parametrize("label_type", [int, float, bool])
@pytest.mark.parametrize("column_labels", [False, True])
def test_contrastive_trainer_accepts_binary_label_types(
    stsb_bert_tiny_model, label_type, column_labels, tmp_path: Path
):
    from datasets import Dataset

    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    labels = [label_type(1), label_type(0)]
    if column_labels:
        labels = [[label] for label in labels]
    dataset = Dataset.from_dict(
        {
            "sentence1": ["It's nice weather outside today.", "He drove to work."],
            "sentence2": ["It's so sunny.", "She walked to the store."],
            "label": labels,
        }
    )
    model = stsb_bert_tiny_model
    parameter = next(model.parameters())
    before = parameter.detach().clone()
    trainer = SentenceTransformerTrainer(
        model=model,
        train_dataset=dataset,
        loss=ContrastiveLoss(model),
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=2,
            use_cpu=True,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
    )
    result = trainer.train()

    assert torch.isfinite(torch.tensor(result.training_loss))
    assert not torch.equal(parameter.detach(), before)


def test_contrastive_loss_only_checks_the_first_batch() -> None:
    # The label check runs once, on the first forward, to avoid a per-step device sync. Non-binary
    # labels that first appear in a later batch are therefore not flagged (labels are fixed per run).
    loss = ContrastiveLoss(_EchoModel())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("always", message=CONTRASTIVE_WARNING, category=UserWarning)
        loss(_features(), torch.tensor([1.0, 0.0]))
        loss(_features(), torch.tensor([1.0, 0.25]))

    assert not caught


@pytest.mark.parametrize("size_average", [False, True])
def test_contrastive_boolean_labels_match_numeric_loss_and_gradients(size_average: bool) -> None:
    loss = ContrastiveLoss(_EchoModel(), size_average=size_average)
    boolean_features = _features()
    numeric_features = _features()
    for feature in boolean_features + numeric_features:
        feature["sentence_embedding"].requires_grad_()

    actual = loss(boolean_features, torch.tensor([True, False]))
    expected = loss(numeric_features, torch.tensor([1.0, 0.0]))
    actual.backward()
    expected.backward()

    torch.testing.assert_close(actual, expected)
    for actual_feature, expected_feature in zip(boolean_features, numeric_features):
        torch.testing.assert_close(
            actual_feature["sentence_embedding"].grad, expected_feature["sentence_embedding"].grad
        )


def test_online_contrastive_loss_warns_once_for_non_binary_labels() -> None:
    loss = OnlineContrastiveLoss(_EchoModel())
    labels = torch.tensor([1.0, 0.25])

    with pytest.warns(UserWarning, match="OnlineContrastiveLoss expects binary labels"):
        first_value = loss(_features(), labels)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("always", message=ONLINE_WARNING, category=UserWarning)
        second_value = loss(_features(), labels)

    assert not caught
    assert torch.isfinite(first_value)
    assert torch.isfinite(second_value)


def test_online_contrastive_loss_does_not_warn_for_binary_labels() -> None:
    loss = OnlineContrastiveLoss(_EchoModel())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("always", message=ONLINE_WARNING, category=UserWarning)
        value = loss(_features(), torch.tensor([1.0, 0.0]))

    assert not caught
    assert torch.isfinite(value)


@pytest.mark.parametrize(
    ("distances", "labels", "expected", "expected_gradient"),
    [
        ([0.7, 0.2], [1, 0], 1.13, [1.4, -1.6]),
        ([0.7, 0.2, 0.6, 0.8], [1, 0, 0, 0], 1.29, [1.4, -1.6, -0.8, 0.0]),
        ([0.7, 0.3, 0.1, 0.2], [1, 1, 1, 0], 1.22, [1.4, 0.6, 0.0, -1.6]),
    ],
)
def test_online_contrastive_keeps_single_hard_pairs(distances, labels, expected, expected_gradient):
    embeddings = torch.tensor(distances, dtype=torch.float64, requires_grad=True).unsqueeze(1)
    loss = OnlineContrastiveLoss(_EchoModel(), distance_metric=lambda a, b: (a - b).abs().flatten(), margin=1.0)
    value = loss(
        [
            {"sentence_embedding": embeddings},
            {"sentence_embedding": torch.zeros_like(embeddings)},
        ],
        torch.tensor(labels),
    )

    torch.testing.assert_close(value, torch.tensor(expected, dtype=torch.float64))
    gradient = torch.autograd.grad(value, embeddings)[0].flatten()
    torch.testing.assert_close(gradient, torch.tensor(expected_gradient, dtype=torch.float64))
