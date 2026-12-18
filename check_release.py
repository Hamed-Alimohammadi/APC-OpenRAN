"""Verify checkpoint compatibility, collective targets and archived aggregates offline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import apc

sys.path.insert(0, str(apc.SOURCE))
import train_cell as trainer
from methods.kpi_bound import core as bc

PAPER = apc.ROOT / "paper"
KB = PAPER / "kpi_bound"


def check_models():
    apc.verify_calibration()
    for (family, p, o), record in apc.registry().items():
        path = apc.checked(record)
        if record["method_family"] == "Specialist":
            model, payload = trainer.load_model(path, family)
            assert payload["objective"] == family
        else:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            assert (payload["family"], payload["ppo_seed"], payload["order_seed"]) == (family, p, o)
            if family.startswith("BC-"):
                assert payload["target_hash"] == apc.TARGET_SHA256
                assert set(payload["dual_values"]) == set(bc.dual_keys())
                model = bc.make_model(family)
            elif family.startswith("LG-"):
                model = trainer.c2.GateActorCritic2() if family.endswith("-2") else trainer.c3.GateActorCritic()
            else:
                model = trainer.ActorCriticLSTM(13 + int(family[-1]), 4, trainer.c3.config(p))
            model.load_state_dict(payload["model_state"], strict=True)
        assert payload["macro"] == int(record["selected_macro"])
        assert all(torch.isfinite(x).all() for x in model.parameters())
    for p in apc.SEEDS:
        for o in apc.SEEDS:
            trainer.load_experts(p, o, 3)


def check_banks():
    bank = {r.request_id: r for r in bc.validation_bank()}
    for path, count in [(KB / "validation_bank.csv", 24), (PAPER / "final_kpi_bound_request_bank.csv", 42)]:
        frame = pd.read_csv(path, float_precision="round_trip")
        assert len(frame) == count * 5 and frame.request_id.nunique() == count
        assert not frame.duplicated(["request_id", "TS"]).any()
        for r in frame.itertuples():
            if count == 24:
                request = bank[r.request_id]
                assert (request.mask, request.alpha) == (r.mask, r.zeta)
                np.testing.assert_array_equal(request.intent, [r.qU, r.qE, r.qL])
            targets, active = bc.interpolate_bounds(r.mask, r.zeta, r.TS)
            np.testing.assert_array_equal(targets, [r.U, r.E_MJ, r.L])
            np.testing.assert_array_equal(active, [r.active_U, r.active_E, r.active_L])
    dual = bc.DualTable()
    for mask in bc.MASKS:
        for region in range(3):
            r = bc.Request(np.ones(3) / 3, mask, (region + .5) / 3, "check")
            before, after = dual.update(r, np.ones(3))
            np.testing.assert_allclose(before, bc.ACTIVE[mask])
            np.testing.assert_allclose(after, np.array(bc.ACTIVE[mask]) * 1.01)
    assert len(dual.values) == 36 and set(dual.visits.values()) == {1}


def check_results():
    guards = pd.read_csv(KB / "guard_summary.csv")
    pool = guards[(guards.level == "Overall") & guards.eligible & (guards.candidate != 0)]
    best = pool.sort_values(["successes", "viol", "priority", "candidate"],
                            ascending=[False, True, True, True]).iloc[0]
    assert (best.beta, best.epsilon) == apc.GUARD
    rows = pd.read_csv(KB / "request_cells.csv")
    keys = ["method", "level", "ppo_seed", "order_seed"]
    assert len(rows) == 1890 and not rows.duplicated(keys + ["request_id"]).any()
    for group, filename, size in [(True, "aggregate", 15), (False, "stress", 6)]:
        grouped = rows[rows.feasible_group == group].groupby(keys)
        assert grouped.size().eq(size).all()
        actual = grouped[["sat", "viol"]].mean().groupby(level=[0, 1]).agg(["mean", "std"])
        actual.columns = ["_".join(pair) for pair in actual.columns]
        expected = pd.read_csv(KB / (filename + ".csv")).set_index(keys[:2]).sort_index()
        pd.testing.assert_frame_equal(actual, expected[actual.columns], atol=1e-10, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_models()
    check_banks()
    check_results()
    print("Verified 81 models, both request banks, 36 multipliers, guard and aggregate results.")
