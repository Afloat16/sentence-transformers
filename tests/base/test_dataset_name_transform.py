from __future__ import annotations

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.base.trainer import BaseTrainer
from sentence_transformers.sentence_transformer.losses import CosineSimilarityLoss
from sentence_transformers.sentence_transformer.modules import Pooling, WordEmbeddings
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer


@pytest.mark.parametrize("array_type", [torch.tensor, np.asarray, list])
@pytest.mark.parametrize("values", [[], [0.0], [0.0, 1.0]])
def test_dataset_name_transform_checks_batch_length(array_type, values):
    labels = array_type(values)
    result = BaseTrainer.add_dataset_name_transform({"label": labels}, dataset_name="similarity")
    if values:
        assert result["dataset_name"] == ["similarity"] * len(values)
    else:
        assert "dataset_name" not in result
    assert result["label"] is labels


@pytest.mark.parametrize("array_type", [torch.tensor, np.asarray])
def test_trainer_keeps_dataset_names_after_tensor_transform(tmp_path, array_type):
    def transform(batch):
        return {"label": array_type(batch["label"]), "left": batch["left"], "right": batch["right"]}

    dataset = Dataset.from_dict(
        {"label": [0.0, 0.0], "left": ["red car", "blue boat"], "right": ["green boat", "fast car"]}
    ).with_transform(transform)
    vocab = ["[UNK]", "red", "car", "blue", "boat", "green", "fast"]
    torch.manual_seed(37)
    embeddings = WordEmbeddings(WhitespaceTokenizer(vocab=vocab), torch.randn(len(vocab), 8), update_embeddings=True)
    model = SentenceTransformer(modules=[embeddings, Pooling(8)])
    model.model_card_data.generate_widget_examples = False
    weights_before = embeddings.emb_layer.weight.detach().clone()
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=2,
            use_cpu=True,
            learning_rate=1e-2,
            save_strategy="no",
            logging_strategy="no",
            report_to=[],
            disable_tqdm=True,
        ),
        train_dataset=DatasetDict({"first": dataset, "second": dataset}),
        loss={"first": CosineSimilarityLoss(model), "second": CosineSimilarityLoss(model)},
    )

    # Access both a multi-row slice and single rows, as the model card and ConcatDataset do.
    assert trainer.train_dataset["first"][:2]["dataset_name"] == ["first", "first"]
    assert trainer.train_dataset["first"][0]["dataset_name"] == "first"
    for batch in trainer.get_train_dataloader():
        assert batch["dataset_name"] in ("first", "second")
        assert torch.equal(batch["label"], torch.zeros(2))
    trainer.train()
    assert trainer.state.global_step == 1
    assert not torch.equal(weights_before, embeddings.emb_layer.weight)
