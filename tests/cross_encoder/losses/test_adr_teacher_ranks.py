from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from sentence_transformers import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import ADRMSELoss


class ScoreModel(CrossEncoder):
    def __init__(self, scores: torch.Tensor) -> None:
        torch.nn.Module.__init__(self)
        self.scores = torch.nn.Parameter(scores)

    @property
    def num_labels(self) -> int:
        return 1

    @property
    def device(self) -> torch.device:
        return self.scores.device

    def preprocess(self, pairs, **kwargs):
        return {"indices": torch.tensor([int(document) for _, document in pairs])}

    def forward(self, inputs):
        return {"scores": self.scores[inputs["indices"]].unsqueeze(-1)}


def reference_loss(scores: torch.Tensor, labels: list[torch.Tensor], alpha: float) -> torch.Tensor:
    lengths = [len(row) for row in labels]
    width = max(lengths)
    mask = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    padded_scores = torch.nn.utils.rnn.pad_sequence(
        scores.float().split(lengths), batch_first=True, padding_value=-1e16
    )
    padded_labels = torch.nn.utils.rnn.pad_sequence([row.float() for row in labels], batch_first=True)
    label_i, label_j = padded_labels[:, :, None], padded_labels[:, None, :]
    greater = ((label_j > label_i) & mask[:, None, :]).sum(-1).float()
    equal = ((label_j == label_i) & mask[:, None, :]).sum(-1).float()
    true_ranks = greater + (equal + 1) / 2
    pairwise = torch.sigmoid(alpha * (padded_scores[:, None, :] - padded_scores[:, :, None]))
    approximate_ranks = 1 + (pairwise * mask[:, None, :]).sum(-1) - 0.5 * mask.float()
    discount = 1.0 / torch.log2(true_ranks + 1.0)
    return (discount * (true_ranks - approximate_ranks).square() * mask.float()).sum() / mask.sum()


@pytest.mark.parametrize("alpha", [0.25, 1.0, 3.0])
@pytest.mark.parametrize(
    "label_rows",
    [
        [[2.0, -1.0, 1.0, 0.0]],
        [[1.0, 0.0, 1.0, 0.0], [0.0]],
        [[-2.0, -2.0, -3.0], [-1.0, -1.0], [0.0]],
        [[0.0, 0.0, 0.0, 0.0], [], [1.0]],
        [[float("inf"), 1.0, -float("inf"), -float("inf")], [0.0]],
        [[float("nan"), 1.0, 0.0], [float("nan"), float("nan")]],
    ],
)
def test_adr_teacher_ranks_preserve_loss_and_gradients(alpha, label_rows):
    labels = [torch.tensor(row) for row in label_rows]
    scores = torch.linspace(-2, 2, sum(map(len, label_rows)))
    model = ScoreModel(scores.clone())
    offset = 0
    documents = []
    for row in label_rows:
        documents.append([str(i) for i in range(offset, offset + len(row))])
        offset += len(row)
    expected_scores = scores.clone().requires_grad_()

    actual = ADRMSELoss(model, alpha=alpha, mini_batch_size=3)((["query"] * len(labels), documents), labels)
    expected = reference_loss(expected_scores, labels, alpha)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(model.scores.grad, expected_scores.grad, rtol=0, atol=0)


class ComparisonSizes(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.sizes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.gt.Tensor, torch.ops.aten.eq.Tensor):
            self.sizes.append(output.numel())
        return output


@pytest.mark.parametrize("num_documents", [64, 257])
def test_adr_teacher_ranks_do_not_build_pairwise_label_comparisons(num_documents):
    model = ScoreModel(torch.linspace(-1, 1, 2 * num_documents))
    documents = [[str(i) for i in range(num_documents)], [str(i) for i in range(num_documents, 2 * num_documents)]]
    labels = [(torch.arange(num_documents) % 5).float(), (torch.arange(num_documents) % 7).float()]
    with ComparisonSizes() as comparisons:
        value = ADRMSELoss(model, mini_batch_size=128)((["first", "second"], documents), labels)
        value.backward()

    assert torch.isfinite(value)
    assert max(comparisons.sizes, default=0) <= 2 * num_documents


@pytest.fixture(scope="module")
def bert_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("adr-teacher-rank-bert")
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3, "gamma": 4, "delta": 5}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=32
    )
    tokenizer.save_pretrained(path)
    config = BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        num_labels=1,
        pad_token_id=0,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    with torch.random.fork_rng():
        torch.manual_seed(37)
        BertForSequenceClassification(config).save_pretrained(path)
    return path


def test_native_bert_adr_training_matches_broadcast_reference(bert_checkpoint: Path) -> None:
    model = CrossEncoder(str(bert_checkpoint), device="cpu", activation_fn=torch.nn.Identity())
    reference = deepcopy(model)
    model.train()
    reference.train()
    queries = ["alpha", "beta gamma"]
    documents = [["gamma", "alpha beta", "delta", "beta"], ["alpha delta", "gamma"]]
    labels = [torch.tensor([1.0, -1.0, 1.0, 0.0]), torch.tensor([0.0, 0.0])]
    original_labels = [row.clone() for row in labels]
    actual = ADRMSELoss(model, mini_batch_size=3)((queries, documents), labels)
    pairs = [(query, doc) for query, docs in zip(queries, documents) for doc in docs]
    scores = torch.cat(
        [reference(reference.preprocess(pairs[i : i + 3]))["scores"].view(-1) for i in range(0, len(pairs), 3)]
    )
    expected = reference_loss(scores, labels, alpha=1.0)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    expected.backward()
    for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)
    for actual_labels, expected_labels in zip(labels, original_labels):
        torch.testing.assert_close(actual_labels, expected_labels, rtol=0, atol=0)


def test_native_cross_encoder_trainer_with_ragged_tied_teacher_scores(bert_checkpoint: Path, tmp_path: Path) -> None:
    model = CrossEncoder(str(bert_checkpoint), device="cpu", activation_fn=torch.nn.Identity())
    model.model_card_data.generate_widget_examples = False
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    dataset = Dataset.from_dict(
        {
            "query": ["alpha", "beta", "gamma", "delta"],
            "documents": [
                ["alpha beta", "gamma", "delta"],
                ["alpha", "delta"],
                ["beta", "gamma", "alpha", "delta"],
                ["beta"],
            ],
            "labels": [[1.0, 1.0, 0.0], [0.0, 1.0], [1.0, -1.0, 0.0, 1.0], [0.0]],
        }
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=CrossEncoderTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=2,
            per_device_train_batch_size=2,
            use_cpu=True,
            learning_rate=1e-2,
            save_strategy="no",
            logging_strategy="no",
            report_to=[],
            disable_tqdm=True,
        ),
        train_dataset=dataset,
        loss=ADRMSELoss(model, mini_batch_size=4),
    )
    trainer.train()
    assert trainer.state.global_step == 2
    assert any(not torch.equal(parameter, before[name]) for name, parameter in model.named_parameters())
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
