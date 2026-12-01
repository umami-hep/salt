import math

import pytest
import torch
from torch import nn

from salt.models import EdgeConstructor, GlobalAttentionPooling, SaltModel
from salt.models.attention import EdgeAttention
from salt.models.transformer import EncoderLayer, NormResidual, Transformer
from salt.utils.edge_features import calculate_edge_features, check_edge_config
from salt.utils.inputs import get_random_mask


def get_inputs(batch_size, seq_len, dim, edge_dim, frac_pad=0.0) -> tuple:
    torch.manual_seed(0)
    x = torch.randn(batch_size, seq_len, dim)
    mask = torch.rand(batch_size, seq_len) > frac_pad
    edges = torch.randn(batch_size, seq_len, seq_len, edge_dim)
    mask[:, 0] = False  # Make sure something can send
    return x, mask, edges


@pytest.mark.parametrize("seq_len", [1, 10])
@pytest.mark.parametrize("num_heads", [1, 2])
def test_edge_attention(
    seq_len,
    num_heads,
) -> None:
    batch_size = 2
    embed_dim = 32
    edge_dim = 33
    attn = EdgeAttention(
        embed_dim=embed_dim,
        edge_embed_dim=edge_dim,
        num_heads=num_heads,
        dropout=0.1,
        do_qk_norm=True,
        do_v_norm=True,
        update_edges=False,
    )

    x, mask, edge_x = get_inputs(batch_size, seq_len, embed_dim, edge_dim, 0.5)
    output, edge_output = attn(x, edge_x=edge_x, mask=mask)
    assert output.shape == (batch_size, seq_len, embed_dim)
    assert edge_output.shape == (batch_size, seq_len, seq_len, edge_dim)
    assert not torch.isnan(output).any()
    assert not torch.isnan(edge_output).any()
    assert torch.all(edge_x == edge_output)


@pytest.mark.parametrize("norm_type", ["pre", "post", "none"])
def test_norm_residual_edge_attention(norm_type) -> None:
    batch_size = 2
    seq_len = 5
    embed_dim = 32
    edge_dim = 33
    attn = EdgeAttention(
        embed_dim=embed_dim,
        edge_embed_dim=edge_dim,
        num_heads=2,
        dropout=0.1,
        do_qk_norm=True,
        do_v_norm=True,
        update_edges=False,
    )
    nr = NormResidual(attn, ls_init=0.1, embed_dim=embed_dim, norm_type=norm_type)

    x, mask, edge_x = get_inputs(batch_size, seq_len, embed_dim, edge_dim, 0.5)
    output, edge_output = nr(x, edge_x=edge_x, mask=mask)
    assert output.shape == (batch_size, seq_len, embed_dim)
    assert edge_output.shape == (batch_size, seq_len, seq_len, edge_dim)
    assert not torch.isnan(output).any()
    assert not torch.isnan(edge_output).any()
    assert torch.all(edge_x == edge_output)


def test_edge_attention_update_edges() -> None:
    batch_size, seq_len, edge_dim = 2, 5, 33
    embed_dim = 32
    attn = EdgeAttention(
        embed_dim=embed_dim,
        edge_embed_dim=edge_dim,
        num_heads=2,
        dropout=0.1,
        do_qk_norm=True,
        do_v_norm=True,
        update_edges=True,
    )
    x, mask, edge_x = get_inputs(batch_size, seq_len, embed_dim, edge_dim, 0.5)
    output, edge_output = attn(x, edge_x=edge_x, mask=mask)
    assert output.shape == (batch_size, seq_len, embed_dim)
    assert edge_output.shape == (batch_size, seq_len, seq_len, edge_dim)
    assert not torch.isnan(output).any()
    assert not torch.isnan(edge_output).any()
    assert ~torch.all(edge_x == edge_output)


@pytest.mark.parametrize("talking_heads", [True, False])
@pytest.mark.parametrize("edge_gate", [True, False])
@pytest.mark.parametrize("mup", [True, False])
def test_edge_attention_talking_heads_gate(talking_heads, edge_gate, mup) -> None:
    batch_size, seq_len, embed_dim, edge_dim = 2, 10, 16, 8
    num_heads = 4
    attn = EdgeAttention(
        embed_dim=embed_dim,
        edge_embed_dim=edge_dim,
        num_heads=num_heads,
        talking_heads=talking_heads,
        edge_gate=edge_gate,
        mup=mup,
    )
    # the gate/talking-heads submodules only exist when requested
    assert (attn.linear_g is not None) == edge_gate
    assert hasattr(attn, "talking_1") == talking_heads
    assert hasattr(attn, "talking_2") == talking_heads

    x, mask, edge_x = get_inputs(batch_size, seq_len, embed_dim, edge_dim, 0.5)
    output, edge_output = attn(x, edge_x=edge_x, mask=mask)
    assert output.shape == (batch_size, seq_len, embed_dim)
    assert edge_output.shape == (batch_size, seq_len, seq_len, edge_dim)
    assert not torch.isnan(output).any()
    assert not torch.isnan(edge_output).any()


def test_edge_attention_talking_heads_changes_output() -> None:
    batch_size, seq_len, embed_dim, edge_dim = 2, 8, 16, 8
    num_heads = 4
    x, mask, edge_x = get_inputs(batch_size, seq_len, embed_dim, edge_dim, 0.5)

    torch.manual_seed(0)
    plain = EdgeAttention(embed_dim, edge_dim, num_heads=num_heads, edge_gate=False)
    torch.manual_seed(0)
    talk = EdgeAttention(
        embed_dim, edge_dim, num_heads=num_heads, edge_gate=False, talking_heads=True
    )
    # share the projections so only the talking-heads mixing differs
    talk.load_state_dict(plain.state_dict(), strict=False)

    out_plain, _ = plain(x, edge_x=edge_x, mask=mask)
    out_talk, _ = talk(x, edge_x=edge_x, mask=mask)
    assert not torch.allclose(out_plain, out_talk)


def test_edge_attention_mup() -> None:
    batch_size, seq_len, embed_dim, edge_dim = 2, 5, 16, 8
    num_heads = 2
    attn = EdgeAttention(
        embed_dim=embed_dim,
        edge_embed_dim=edge_dim,
        num_heads=num_heads,
        update_edges=True,
        mup=True,
    )

    x, mask, edge_x = get_inputs(batch_size, seq_len, embed_dim, edge_dim, 0.5)
    output, edge_output = attn(x, edge_x=edge_x, mask=mask)
    assert output.shape == (batch_size, seq_len, embed_dim)
    assert edge_output.shape == (batch_size, seq_len, seq_len, edge_dim)
    assert not torch.isnan(output).any()
    assert not torch.isnan(edge_output).any()


@pytest.mark.parametrize("drop_registers", [True, False], ids=["DropRegisters", "KeepRegisters"])
def test_transformer_edges(drop_registers) -> None:
    bs, seq_len, embed_dim, edge_embed_dim = 2, 5, 10, 16
    num_registers = 3
    x = torch.rand(bs, seq_len, embed_dim)
    edge_x = torch.rand(bs, seq_len, seq_len, edge_embed_dim)

    x_zero_track = torch.rand(bs, 0, embed_dim)
    edge_x_zero_track = torch.rand(bs, 0, 0, edge_embed_dim)

    net = Transformer(
        embed_dim=embed_dim,
        edge_embed_dim=edge_embed_dim,
        num_layers=2,
        attn_kwargs={
            "num_heads": 2,
        },
        dense_kwargs={
            "activation": "ReLU",
        },
        update_edges=True,
        num_registers=num_registers,
        drop_registers=drop_registers,
    )

    # basic test
    out = net(x, edge_x=edge_x, pad_mask=get_random_mask(bs, seq_len, p_valid=0.5))[0]
    assert out.shape == (
        bs,
        seq_len if drop_registers else seq_len + num_registers,
        embed_dim,
    ), "Transformer with edges forward produced incorrect output shape"
    assert not torch.isnan(out).any(), "Transformer with edges forward produced NaNs"

    # test zero track case
    out_zero_track = net(
        x_zero_track, edge_x=edge_x_zero_track, pad_mask=get_random_mask(bs, 0, p_valid=0.5)
    )[0]
    assert out_zero_track.shape == (
        bs,
        0 if drop_registers else num_registers,
        embed_dim,
    ), "Transformer with edges zero-track forward produced incorrect output shape"
    assert not torch.isnan(out_zero_track).any(), (
        "Transformer with edges zero-track forward produced NaNs"
    )

    # test fully padded case
    out, _ = net(x, edge_x=edge_x, pad_mask=get_random_mask(bs, seq_len, p_valid=0.0))
    assert not torch.isnan(out).any(), "Transformer with edges forward produced NaNs"


def test_transformer_depart_style() -> None:
    bs, seq_len, embed_dim, edge_embed_dim = 2, 6, 16, 16
    num_registers = 2
    x = torch.rand(bs, seq_len, embed_dim)
    edge_x = torch.rand(bs, seq_len, seq_len, edge_embed_dim)

    # DeParT-style primitives composed through the Transformer: faithful additive-bias
    # attention (no gate) + talking-heads + gated FFN + LayerScale + linear drop-path.
    net = Transformer(
        embed_dim=embed_dim,
        edge_embed_dim=edge_embed_dim,
        num_layers=3,
        attn_kwargs={"num_heads": 2, "talking_heads": True, "edge_gate": False},
        dense_kwargs={"activation": "ReLU", "gated": True},
        ls_init=1e-5,
        drop_path=0.1,
        drop_path_schedule="linear",
        num_registers=num_registers,
    )
    out = net(x, edge_x=edge_x, pad_mask=get_random_mask(bs, seq_len, p_valid=0.5))[0]
    assert out.shape == (bs, seq_len + num_registers, embed_dim)
    assert not torch.isnan(out).any()

    # fully padded jets must still be NaN-free (registers guard the softmax)
    out, _ = net(x, edge_x=edge_x, pad_mask=get_random_mask(bs, seq_len, p_valid=0.0))
    assert not torch.isnan(out).any()


def test_edge_features_relative_angular_matches_absolute() -> None:
    # dR/kt use angular differences, so jet-relative deta/dphi must give the same result
    # as absolute eta/phi (the constant jet-axis offset cancels in the difference)
    torch.manual_seed(0)
    batch_size, seq_len = 2, 6
    feats = ["dR", "kt", "z", "isSelfLoop"]

    pt = torch.rand(batch_size, seq_len) + 0.5
    eta = torch.randn(batch_size, seq_len)
    phi = torch.randn(batch_size, seq_len)
    jet_eta, jet_phi = 0.3, -0.7
    deta, dphi = eta - jet_eta, phi - jet_phi

    check_edge_config(feats, ["pt", "eta", "phi"])
    e_abs = calculate_edge_features(
        torch.stack([pt, eta, phi], dim=-1), {"pt": 0, "eta": 1, "phi": 2}, feats
    )
    check_edge_config(feats, ["pt", "deta", "dphi"])
    e_rel = calculate_edge_features(
        torch.stack([pt, deta, dphi], dim=-1), {"pt": 0, "deta": 1, "dphi": 2}, feats
    )

    assert e_abs.shape == (batch_size, seq_len, seq_len, len(feats))
    assert torch.allclose(e_abs, e_rel, atol=1e-6)
    assert not torch.isnan(e_rel).any()


def test_edge_features_missing_angular_raises() -> None:
    with pytest.raises(ValueError, match="dR"):
        check_edge_config(["dR"], ["pt"])


def test_edge_updates():
    n_batch = 2
    n_trk = 3
    n_head = 1
    n_dim = 5

    x = torch.rand((n_batch, n_trk, n_dim))
    edges = torch.rand((n_batch, n_trk, n_trk, n_dim))

    # case where edges are updated
    net = EncoderLayer(
        embed_dim=n_dim,
        attn_kwargs={
            "num_heads": n_head,
        },
        edge_embed_dim=n_dim,
        update_edges=True,
    )

    _, edges_out = net(x, edge_x=edges)
    assert ~torch.all(edges == edges_out)

    # case where edges are not updated
    net = EncoderLayer(
        embed_dim=n_dim,
        attn_kwargs={
            "num_heads": n_head,
        },
        edge_embed_dim=n_dim,
        update_edges=False,
    )

    _, edges_out = net(x, edge_x=edges)
    assert torch.all(edges == edges_out)


def test_edge_constructor_edge_norm() -> None:
    """edge_norm standardises each edge feature and needs an entry for every feature."""
    variables = {"tracks": ["pt", "eta", "phi"]}
    norm = {"dR": {"mean": 0.5, "std": 2.0}, "z": {"mean": -1.0, "std": 0.5}}
    inputs = {"tracks": torch.rand(2, 4, 3)}
    raw = EdgeConstructor("tracks", ["dR", "z"], variables)(dict(inputs))
    normed = EdgeConstructor("tracks", ["dR", "z"], variables, edge_norm=norm)(dict(inputs))
    expected = (raw["_edge_features_tracks"] - torch.tensor([0.5, -1.0])) / torch.tensor([2.0, 0.5])
    torch.testing.assert_close(normed["_edge_features_tracks"], expected)
    with pytest.raises(ValueError, match="Missing edge_norm"):
        EdgeConstructor("tracks", ["dR", "z", "kt"], variables, edge_norm=norm)
    with pytest.raises(ValueError, match="Non-finite or zero"):
        EdgeConstructor("tracks", ["dR"], variables, edge_norm={"dR": {"mean": 0.0, "std": 0.0}})
    with pytest.raises(ValueError, match="Non-finite or zero"):
        bad = {"dR": {"mean": float("nan"), "std": 1.0}}
        EdgeConstructor("tracks", ["dR"], variables, edge_norm=bad)


class _CaptureEdges(nn.Module):
    def forward(self, xs, pad_mask=None, inputs=None, edge_x=None):
        self.edge_x = edge_x
        return xs["tracks"]


@pytest.mark.parametrize("remove_self_pairs", [False, True])
def test_saltmodel_remove_self_pairs(remove_self_pairs: bool) -> None:
    """remove_self_pairs zeros the embedded self pairs and keeps the other pairs."""
    variables = {"tracks": ["pt", "eta", "phi"], "_edge_features_tracks": ["dR", "z"], "jets": []}
    init = {"variables": variables, "global_object": "jets", "attach_global": False}
    dense = {"output_size": 4, "hidden_layers": [4]}
    edge_name = "_edge_features_tracks"
    encoder = _CaptureEdges()
    model = SaltModel(
        init_nets=[{"input_name": "tracks", "dense_config": dict(dense), **init}],
        edge_init_nets=[{"input_name": edge_name, "dense_config": dict(dense), **init}],
        tasks=nn.ModuleList(),
        encoder=encoder,
        pool_net=GlobalAttentionPooling(input_size=4),
        remove_self_pairs=remove_self_pairs,
    )
    inputs = {"tracks": torch.rand(2, 5, 3)}
    inputs = EdgeConstructor("tracks", ["dR", "z"], variables)(inputs)
    model(inputs, pad_masks={"tracks": torch.zeros(2, 5, dtype=torch.bool)})
    diag = torch.diagonal(encoder.edge_x, dim1=1, dim2=2)
    off_diag = encoder.edge_x[:, 0, 1]
    assert torch.all(diag == 0) == remove_self_pairs
    assert torch.any(off_diag != 0)


def test_saltmodel_remove_self_pairs_needs_edge_init_nets() -> None:
    """remove_self_pairs without edge_init_nets raises."""
    variables = {"tracks": ["pt"], "jets": []}
    init = {"variables": variables, "global_object": "jets", "attach_global": False}
    with pytest.raises(ValueError, match="remove_self_pairs needs edge_init_nets"):
        SaltModel(
            init_nets=[{"input_name": "tracks", "dense_config": {"output_size": 4}, **init}],
            tasks=nn.ModuleList(),
            pool_net=GlobalAttentionPooling(input_size=4),
            remove_self_pairs=True,
        )


def test_edge_features_dphi_wrap_symmetric() -> None:
    """dR and absdphi are symmetric and use the wrapped dphi for pairs across phi = +-pi."""
    x = torch.tensor([[[0.0, 3.0], [0.0, -3.0], [1.0, 0.5]]])
    e = calculate_edge_features(x, {"eta": 0, "phi": 1}, ["dR", "absdphi"])
    torch.testing.assert_close(e, e.transpose(1, 2))
    wrapped = 2 * math.pi - 6.0
    torch.testing.assert_close(e[0, 0, 1, 1], torch.tensor(wrapped))
    torch.testing.assert_close(e[0, 0, 1, 0], torch.log(torch.tensor(wrapped)))
