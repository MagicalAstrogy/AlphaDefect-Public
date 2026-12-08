import torch

from sts2rl import winprob_online as wp


def test_expand_old_winprob_preserves_logits_and_separates_mod_cards():
    args = dict(vocab_size=2304, d=8, hidden=16, dropout=0.0)
    old = wp.build(args).eval()
    state = dict(args=args, model=old.state_dict())
    rows = [([0.] * wp.N_SCALAR, {k: [i] if k == "deck" else [] for k in wp.BAGS})
            for i in (17, 2303, 4700, 4701)]
    batch = wp.collate(rows, "cpu")
    expanded = wp.build_for_training(8192, state).eval()
    torch.testing.assert_close(expanded(batch), old(batch), rtol=0, atol=0)
    assert state["model"]["emb.weight"].shape == (2304, 8)
    expanded.emb(batch["deck_id"][2:3]).sum().backward()
    grad = expanded.emb.weight.grad
    assert grad[4700].ne(0).all() and not grad[4701].any() and not grad[2303].any()

    resumed = wp.build_for_training(2304, dict(args=args, model=expanded.state_dict()))
    torch.testing.assert_close(resumed(batch), expanded(batch))
    assert wp.build_for_training(8192, None).emb.num_embeddings == 8192


def test_actor_reloads_a_larger_auxiliary_network(tmp_path):
    from sts2rl.actor import load_weights

    policy = torch.nn.Linear(3, 2)
    slot = {"net": None, "coef": 0., "device": "cpu"}
    version = -1
    for size in (2304, 8192):
        args = dict(vocab_size=size, d=8, hidden=16)
        aux = wp.build(args)
        path = tmp_path / f"{size}.pt"
        torch.save(dict(version=size, state=policy.state_dict(), progress=0., shaping=0.,
                        wp_coef=0.5, winprob=dict(args=args, model=aux.state_dict())), path)
        version, _, _ = load_weights(policy, str(path), version, wp=slot)
        assert version == size and slot["coef"] == 0.5
        torch.testing.assert_close(slot["net"].emb.weight, aux.emb.weight)
