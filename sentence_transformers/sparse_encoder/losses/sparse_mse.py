from __future__ import annotations

from torch import Tensor

from sentence_transformers.sentence_transformer.losses.mse import MSELoss
from sentence_transformers.sparse_encoder.model import SparseEncoder


class SparseMSELoss(MSELoss):
    def __init__(self, model: SparseEncoder) -> None:
        """
        Computes the MSE loss between the computed embedding and a target embedding. This loss
        is used when extending embeddings to new languages as described in our publication
        Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation.

        This loss can also be used inside :class:`SpladeLoss` or :class:`CachedSpladeLoss`.
        Teacher labels have shape ``(batch_size, teacher_dim)`` for a shared target across input
        columns, or ``(batch_size, num_columns, teacher_dim)`` for a target per input column.

        Args:
            model: SparseEncoder

        Requirements:
            1. Usually uses a finetuned teacher M in a knowledge distillation setup

        Inputs:
            +-----------------------------------------+-----------------------------+
            | Inputs                                  | Labels                      |
            +=========================================+=============================+
            | input                                   | model embeddings            |
            +-----------------------------------------+-----------------------------+
            | input_1, input_2, ..., input_N          | model embeddings            |
            +-----------------------------------------+-----------------------------+

        Relations:
            - :class:`SparseMarginMSELoss` is equivalent to this loss, but with a margin through a negative pair.

        Example:
            ::

                from datasets import Dataset
                from sentence_transformers.sparse_encoder import SparseEncoder, SparseEncoderTrainer
                from sentence_transformers.sparse_encoder.losses import SparseMSELoss

                student_model = SparseEncoder("prithivida/Splade_PP_en_v1")
                teacher_model = SparseEncoder("naver/splade-cocondenser-ensembledistil")
                train_dataset = Dataset.from_dict(
                    {
                        "english": ["The first sentence", "The second sentence", "The third sentence", "The fourth sentence"],
                        "french": ["La première phrase", "La deuxième phrase", "La troisième phrase", "La quatrième phrase"],
                    }
                )


                def compute_labels(batch):
                    return {"label": teacher_model.encode(batch["english"], convert_to_sparse_tensor=False)}


                train_dataset = train_dataset.map(compute_labels, batched=True)
                loss = SparseMSELoss(student_model)

                trainer = SparseEncoderTrainer(model=student_model, train_dataset=train_dataset, loss=loss)
                trainer.train()

        """
        super().__init__(model)

    def compute_loss_from_embeddings(
        self, embeddings: list[Tensor], teacher_embeddings: Tensor | list[Tensor]
    ) -> Tensor:
        if isinstance(teacher_embeddings, Tensor):
            teacher_embeddings = self._prepare_teacher_embeddings(teacher_embeddings, len(embeddings))
        return super().compute_loss_from_embeddings(embeddings, teacher_embeddings)
