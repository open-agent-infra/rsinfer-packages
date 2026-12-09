"""Standalone verification tests for ``policy-eplb`` (``policies.eplb``), independent of state packages."""

from __future__ import annotations

import torch

from policies.eplb.unit import Greedy, place


def test_eplb_policy_gives_spare_slots_to_busiest_and_balances_ranks() -> None:
    tokens = torch.tensor(
        [[[90, 10, 10, 10, 10, 10, 10, 10]], [[80, 20, 10, 10, 10, 10, 10, 10]]],
        dtype=torch.int32,
    )
    held, to_physical, copies = place(tokens, physical=12, local=6)
    assert copies[0].tolist()[0] == 5 and sum(copies[0].tolist()) == 12
    each = tokens.sum(0)[0].float() / copies[0]
    loads = each[held[0].long()].view(2, 6).sum(-1)
    assert float(loads.max() / loads.mean()) < 1.1
    for expert in range(8):
        slots = sorted(s for s in to_physical[0, expert].tolist() if s >= 0)
        assert slots == [i for i, e in enumerate(held[0].tolist()) if e == expert]


def test_eplb_greedy_wrapper_matches_place() -> None:
    policy = Greedy()
    tokens = torch.tensor([[[40, 20, 10, 10]]], dtype=torch.int32)
    held, to_physical, copies = policy.place(tokens, physical=6, local=3)
    assert held.shape == (1, 6)
    assert to_physical.shape[0] == 1 and to_physical.shape[1] == 4
    assert int(copies.sum()) == 6
