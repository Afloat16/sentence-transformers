from __future__ import annotations

import gzip
import tracemalloc

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, WordEmbeddings


def test_text_embedding_load_limits_numpy_working_memory(tmp_path):
    count, dimension = 1024, 256
    path = tmp_path / "vectors.txt.gz"
    vector = " ".join(["0.123456789012345"] * dimension)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for index in range(count):
            f.write(f"token{index} {vector}\n")

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    tracemalloc.start()
    try:
        module = WordEmbeddings.from_text_file(str(path))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        torch.set_default_dtype(previous_dtype)

    assert module.emb_layer.weight.shape == (count + 1, dimension)
    assert module.emb_layer.weight.dtype == torch.float32
    # Allow three FP32 matrices, including parser/vocabulary overhead. FP64 rows plus
    # their assembled FP64 matrix already require four times the final weight size.
    assert peak < 3 * module.emb_layer.weight.numel() * module.emb_layer.weight.element_size()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("compressed", [False, True])
def test_text_embedding_load_preserves_default_dtype_and_encoding(tmp_path, dtype, compressed):
    path = tmp_path / ("vectors.txt.gz" if compressed else "vectors.txt")
    values = [[0.123456789012345, -0.987654321098765], [0.234567890123456, 0.876543210987654]]
    text = "2 2\n" + "\n".join(f"{word} {row[0]} {row[1]}" for word, row in zip(["red", "blue"], values))
    if compressed:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        path.write_text(text, encoding="utf-8")

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        module = WordEmbeddings.from_text_file(str(path), update_embeddings=True)
        expected = torch.tensor([[0, 0], *values], dtype=torch.float64).to(dtype)
        torch.testing.assert_close(module.emb_layer.weight, expected, rtol=0, atol=0)
        assert module.emb_layer.weight.requires_grad
        assert module.tokenizer.get_vocab() == ["PADDING_TOKEN", "red", "blue"]
        model = SentenceTransformer(modules=[module, Pooling(2)])
        actual = model.encode(["red", "blue", "red blue"], convert_to_tensor=True)
        torch.testing.assert_close(actual[:2], expected[1:], rtol=0, atol=0)
        torch.testing.assert_close(actual[2], expected[1:].mean(0), rtol=0, atol=0)
    finally:
        torch.set_default_dtype(previous_dtype)


def test_text_embedding_load_keeps_vocab_limit_and_malformed_row_handling(tmp_path):
    path = tmp_path / "vectors.txt"
    path.write_text("3 2\nred 0.25 0.5\nwrong 0 1 2\nblue -0.5 1\ngreen 1.5 2\n", encoding="utf-8")
    module = WordEmbeddings.from_text_file(str(path), max_vocab_size=2)
    assert module.tokenizer.get_vocab() == ["PADDING_TOKEN", "red", "blue"]
    torch.testing.assert_close(module.emb_layer.weight, torch.tensor([[0, 0], [0.25, 0.5], [-0.5, 1.0]]))


def test_text_embedding_load_preserves_numeric_string_parsing(tmp_path):
    path = tmp_path / "vectors.txt"
    values = ["1.0000000596046448", "-1.0000000596046448", "1_000", "+1e-10"]
    path.write_text("red " + " ".join(values) + "\n", encoding="utf-8")
    module = WordEmbeddings.from_text_file(str(path))
    expected = torch.tensor([float(value) for value in values], dtype=torch.float64).to(torch.get_default_dtype())
    torch.testing.assert_close(module.emb_layer.weight[1], expected, rtol=0, atol=0)
