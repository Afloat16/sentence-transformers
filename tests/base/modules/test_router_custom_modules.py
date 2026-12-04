from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.base.modules import Router
from sentence_transformers.sentence_transformer.modules import StaticEmbedding


@pytest.fixture
def custom_embedding_model(tmp_path: Path):
    source = tmp_path / f"custom_{tmp_path.name}"
    source.mkdir()
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    StaticEmbedding(tokenizer, embedding_weights=torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])).save(str(source))
    (source / "modules.json").write_text(
        json.dumps([{"idx": 0, "name": "0", "path": "", "type": "custom.CustomEmbedding"}]), encoding="utf-8"
    )
    (source / "helper.py").write_text("SCALE = 2\n", encoding="utf-8")
    (source / "custom.py").write_text(
        """from sentence_transformers.sentence_transformer.modules import StaticEmbedding
from .helper import SCALE

class CustomEmbedding(StaticEmbedding):
    @classmethod
    def load(cls, *args, **kwargs):
        module = StaticEmbedding.load(*args, **kwargs)
        return cls(module.tokenizer, embedding_weights=module.embedding.weight.detach())

    def forward(self, features, **kwargs):
        features = super().forward(features, **kwargs)
        features["sentence_embedding"] = features["sentence_embedding"] * SCALE
        return features
""",
        encoding="utf-8",
    )
    model = SentenceTransformer(str(source), trust_remote_code=True, local_files_only=True, device="cpu")
    return model, source


@pytest.mark.parametrize("nested,shared", [(False, True), (False, False), (True, False)])
def test_router_custom_module_portability(custom_embedding_model, tmp_path: Path, nested: bool, shared: bool) -> None:
    original, source = custom_embedding_model
    document_model = original
    if not shared:
        document_source = tmp_path / f"document_{tmp_path.name}"
        shutil.copytree(source, document_source)
        (document_source / "helper.py").write_text("SCALE = 3\n", encoding="utf-8")
        document_model = SentenceTransformer(
            str(document_source), trust_remote_code=True, local_files_only=True, device="cpu"
        )
    router = Router.for_query_document(list(original.children()), list(document_model.children()))
    if nested:
        router = Router.for_query_document([router], [router])
    model = SentenceTransformer(modules=[router], device="cpu")
    expected = {
        "query": model.encode_query(["hello world"]).tolist(),
        "document": model.encode_document(["hello world"]).tolist(),
    }
    model.save_pretrained(str(tmp_path / "export"), create_model_card=False)
    saved = tmp_path / "relocated"
    shutil.move(tmp_path / "export", saved)
    shutil.rmtree(source)
    if not shared:
        shutil.rmtree(document_source)

    script = """import json, sys
import torch
from sentence_transformers import SentenceTransformer

try:
    SentenceTransformer(sys.argv[1], local_files_only=True, device="cpu")
except ValueError as exc:
    assert "trust_remote_code" in str(exc)
else:
    raise AssertionError("Custom code must still require trust_remote_code=True")

model = SentenceTransformer(sys.argv[1], trust_remote_code=True, local_files_only=True, device="cpu")
expected = json.loads(sys.argv[2])
for task, encode in (("query", model.encode_query), ("document", model.encode_document)):
    torch.testing.assert_close(encode(["hello world"], convert_to_tensor=True), torch.tensor(expected[task]))
model.save_pretrained(sys.argv[3], create_model_card=False)
reloaded = SentenceTransformer(sys.argv[3], trust_remote_code=True, local_files_only=True, device="cpu")
for task, encode in (("query", reloaded.encode_query), ("document", reloaded.encode_document)):
    torch.testing.assert_close(encode(["hello world"], convert_to_tensor=True), torch.tensor(expected[task]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(saved), json.dumps(expected), str(tmp_path / "resaved")],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_MODULES_CACHE": str(tmp_path / "fresh_cache")},
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list(saved.rglob("custom.py"))) == (1 if shared else 2)
    assert len(list(saved.rglob("helper.py"))) == (1 if shared else 2)


def test_router_custom_module_checkpoint_reload(custom_embedding_model, tmp_path: Path) -> None:
    original, _ = custom_embedding_model
    router = Router.for_query_document(list(original.children()), list(original.children()))
    model = SentenceTransformer(modules=[router], device="cpu")
    model.model_card_data.generate_widget_examples = False
    assert model.trust_remote_code is False
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path / "training"), report_to=[], router_mapping={"text": "query"}
        ),
    )
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(str(checkpoint), create_model_card=False)
    expected = original[0].embedding.weight.detach().clone()
    with torch.no_grad():
        original[0].embedding.weight.zero_()
    trainer._load_from_checkpoint(str(checkpoint))
    torch.testing.assert_close(original[0].embedding.weight, expected)
    assert model.trust_remote_code is False


def test_router_legacy_cached_custom_module(custom_embedding_model, tmp_path: Path) -> None:
    original, _ = custom_embedding_model
    model = SentenceTransformer(
        modules=[Router.for_query_document(list(original.children()), list(original.children()))], device="cpu"
    )
    saved = tmp_path / "legacy"
    model.save_pretrained(str(saved), create_model_card=False)
    for path in saved.rglob("*.py"):
        path.unlink()

    reloaded = SentenceTransformer(str(saved), trust_remote_code=True, local_files_only=True, device="cpu")
    assert type(reloaded[0].sub_modules["query"][0]) is type(original[0])
    assert reloaded[0].sub_modules["query"][0] is reloaded[0].sub_modules["document"][0]
    torch.testing.assert_close(
        reloaded.encode_query(["hello world"], convert_to_tensor=True),
        model.encode_query(["hello world"], convert_to_tensor=True),
    )
