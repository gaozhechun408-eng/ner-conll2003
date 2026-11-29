import pytest
import torch

from ner.models.bilstm_crf import BiLSTMCRF


def make_batch():
    input_ids = torch.tensor(
        [
            [1, 2, 3, 0, 0],
            [4, 5, 6, 7, 8],
        ]
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
        ]
    )
    tags = torch.tensor(
        [
            [0, 1, 2, 0, 0],
            [3, 4, 5, 6, 7],
        ]
    )
    return input_ids, attention_mask, tags


def make_model() -> BiLSTMCRF:
    torch.manual_seed(42)
    return BiLSTMCRF(
        vocab_size=20,
        num_tags=9,
        embedding_dim=16,
        hidden_dim=8,
        dropout=0.1,
    )


def test_emissions_shape():
    input_ids, _, _ = make_batch()
    model = make_model()
    emissions = model.emissions(input_ids)
    assert emissions.shape == (2, 5, 9)


def test_emissions_and_predictions_are_invariant_to_right_padding():
    model = make_model().eval()
    alone = torch.tensor([[1, 2, 3]])
    batch, mask, _ = make_batch()
    with torch.inference_mode():
        expected = model.emissions(alone, torch.ones_like(alone))
        actual = model.emissions(batch, mask)[0, :3]
        torch.testing.assert_close(actual, expected[0])
        assert model.decode(alone, torch.ones_like(alone))[0] == model.decode(batch, mask)[0]


def test_loss_is_finite_and_backward_works():
    input_ids, attention_mask, tags = make_batch()
    model = make_model()
    loss = model.loss(input_ids, attention_mask, tags)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.lstm.weight_ih_l0.grad is not None


def test_decode_respects_mask_lengths():
    input_ids, attention_mask, _ = make_batch()
    model = make_model()
    predictions = model.decode(input_ids, attention_mask)
    assert len(predictions) == 2
    assert len(predictions[0]) == 3
    assert len(predictions[1]) == 5


def test_pretrained_embedding_shape_is_checked():
    with pytest.raises(ValueError):
        BiLSTMCRF(
            vocab_size=20,
            embedding_dim=16,
            pretrained_embeddings=torch.zeros(20, 8),
        )


def test_pretrained_embeddings_are_copied():
    pretrained = torch.arange(20 * 16, dtype=torch.float32).reshape(20, 16)
    model = BiLSTMCRF(
        vocab_size=20,
        embedding_dim=16,
        pretrained_embeddings=pretrained,
        freeze_embeddings=True,
    )
    assert torch.equal(model.embedding.weight.detach(), pretrained)
    assert not model.embedding.weight.requires_grad
