from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import BoW
from sentence_transformers.util import mine_hard_negatives


def test_failed_embedding_cache_write_can_be_retried(tmp_path: Path, monkeypatch) -> None:
    model = SentenceTransformer(modules=[BoW(["cat", "dog", "bird", "animal"])], device="cpu")
    model.model_card_data.generate_widget_examples = False
    dataset = Dataset.from_dict({"query": ["cat", "dog"], "positive": ["cat animal", "dog animal"]})
    kwargs = dict(
        dataset=dataset,
        model=model,
        corpus=["bird animal"],
        num_negatives=1,
        cache_folder=str(tmp_path),
        verbose=False,
    )
    save = np.save

    def interrupted_save(file, array, *args, **kw):
        if isinstance(file, (str, os.PathLike)):
            Path(file).write_bytes(b"\x93NUMPY\x01\x00")
        else:
            file.write(b"\x93NUMPY\x01\x00")
        raise OSError("simulated interrupted embedding write")

    monkeypatch.setattr(np, "save", interrupted_save)
    with pytest.raises(OSError, match="interrupted embedding write"):
        mine_hard_negatives(**kwargs)

    assert not list(tmp_path.glob("*_embeddings_*.npy"))
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(np, "save", save)
    expected = mine_hard_negatives(**kwargs)
    assert len(expected) == 2
    assert len(list(tmp_path.glob("*_embeddings_*.npy"))) == 2
    assert mine_hard_negatives(**kwargs).to_dict() == expected.to_dict()


def test_embedding_cache_is_visible_only_when_complete(tmp_path: Path, monkeypatch) -> None:
    model = SentenceTransformer(modules=[BoW(["cat", "dog", "bird", "animal"])], device="cpu")
    model.model_card_data.generate_widget_examples = False
    dataset = Dataset.from_dict({"query": ["cat", "dog"], "positive": ["cat animal", "dog animal"]})
    save = np.save
    writes = []

    def checked_save(file, array, *args, **kw):
        # A concurrent miner must see either no cache or a complete NPY file.
        save(file, array, *args, **kw)
        if hasattr(file, "flush"):
            file.flush()
        visible = list(tmp_path.glob("*_embeddings_*.npy"))
        assert len(visible) == len(writes)
        for path in visible:
            assert np.load(path).ndim == 2
        writes.append(array.shape)

    monkeypatch.setattr(np, "save", checked_save)
    mine_hard_negatives(
        dataset, model, corpus=["bird animal"], num_negatives=1, cache_folder=str(tmp_path), verbose=False
    )
    assert len(writes) == 2
    assert len(list(tmp_path.iterdir())) == 2
