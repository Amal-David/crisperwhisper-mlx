from crisperwhisper_mlx.convert import remap_key


def test_attention_weight_mapping() -> None:
    target, reason = remap_key("model.decoder.layers.3.encoder_attn.q_proj.weight")
    assert target == "decoder.blocks.3.cross_attn.query.weight"
    assert reason == "renamed"


def test_convolution_mapping() -> None:
    target, _ = remap_key("model.encoder.conv1.weight")
    assert target == "encoder.conv1.weight"


def test_every_ignored_tensor_has_an_explicit_reason() -> None:
    for key in (
        "model.encoder.embed_positions.weight",
        "proj_out.weight",
        "encoder_blank_head.weight",
        "encoder_blank_head.bias",
    ):
        target, reason = remap_key(key)
        assert target is None
        assert reason

