"""Local CPU launcher. No job starts on import."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/learned_baselines/source"
SEEDS = (1234, 1235, 1236)
SPECIALISTS = {"SP-U": "Utilisation", "SP-E": "Energy Consumption", "SP-L": "Load Imbalance"}
BASELINES = ("PC-MORL", "LG-PMoE", "PC-MORL-2", "LG-PMoE-2", "BC-PC-MORL", "BC-LG-PMoE")
CONTROLLERS = ("FIXED-KB", "REACTIVE-KB", "GUARDED-KB")
MASKS = ("U", "E", "L", "U+E", "E+L", "U+L", "U+E+L")


GUARD = (0.2, 0.005)
TARGETS = ROOT / "results/kpi_bounds/per_ts_kpi_bounds.csv"
TARGET_SHA256 = "023b3febf611b3d758a5eed887d297953332c2f932562269e14ac4d1f25d79df"


def verify_calibration():
    if hashlib.sha256(TARGETS.read_bytes()).hexdigest() != TARGET_SHA256:
        raise ValueError("Calibration differs from the selected checkpoints")


def family(name):
    if name == "BC-PC-MORL":
        return "BC-PPO"
    return name + "-3" if name in ("PC-MORL", "LG-PMoE") else name


def registry():
    with (ROOT / "paper/checkpoint_registry.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    records = {(row["objective_or_identity"] if row["method_family"] == "Specialist"
                else row["method_family"], int(row["ppo_seed"]), int(row["order_seed"])): row
               for row in rows}
    names = set(SPECIALISTS.values()) | {family(name) for name in BASELINES}
    expected = {(name, seed, order) for name in names for seed in SEEDS for order in SEEDS}
    if len(rows) != len(expected) or set(records) != expected:
        raise ValueError("Incomplete or duplicated checkpoint registry")
    return records


def checked(row):
    path = ROOT / row["checkpoint_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    return path


def train(args):
    specialist = args.method in SPECIALISTS
    program = SOURCE / ("train_specialist.py" if specialist else "train_cell.py")
    name = SPECIALISTS[args.method] if specialist else family(args.method)
    command = [sys.executable, "-B", str(program), name, str(args.ppo), str(args.order)]
    if args.macros:
        command.extend(["--smoke", str(args.macros)])
    return subprocess.call(command, cwd=ROOT)


def evaluate(args):
    sys.path.insert(0, str(SOURCE))
    import train_cell as trainer
    import numpy as np
    import torch
    from methods.kpi_bound import paired, validate

    torch.set_num_threads(1)
    records = registry()
    method = family(args.method)
    count = len(args.intent)
    core = trainer.c2 if count == 2 else trainer.c3
    weights = np.asarray(args.intent, dtype=float)
    experts = None
    if args.specialists:
        experts = {}
        for objective, path in zip(core.EXPERT_ORDER, args.specialists):
            expert, payload = trainer.load_model(path, objective)
            if payload["objective"] != objective:
                raise ValueError(f"Expected {objective} at {path}")
            experts[objective] = expert.requires_grad_(False)
    elif "LG-PMoE" in method or method.startswith("APC") or method in CONTROLLERS:
        experts, _ = trainer.load_experts(args.ppo, args.order, count)
    model = None
    if args.method in BASELINES:
        path = args.checkpoint or checked(records[method, args.ppo, args.order])
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (payload["family"], payload["ppo_seed"], payload["order_seed"]) != (method, args.ppo, args.order):
            raise ValueError("Checkpoint family or seeds do not match")
        if method.startswith("BC-"):
            if payload.get("target_hash") != TARGET_SHA256 or set(payload["dual_values"]) != set(trainer.bc.dual_keys()):
                raise ValueError("Checkpoint uses a different KPI calibration or multiplier layout")
            model = trainer.bc.make_model(method)
        elif "LG-PMoE" in method:
            model = core.GateActorCritic2() if count == 2 else core.GateActorCritic()
        else:
            model = trainer.ActorCriticLSTM(13 + count, 4, core.config(args.ppo))
        model.load_state_dict(payload["model_state"])
        model.eval()
    if args.mask:
        request = trainer.bc.Request(weights, args.mask.replace("L", "LB"),
                                     float(args.level == "moderate"), "custom")
        if method in CONTROLLERS:
            row, slots = paired.baseline(method, request, args.repetition, experts, *GUARD)
        else:
            row, slots = validate.evaluate(method, model, request, args.repetition, experts)
        metrics = ("odu_utilisation", "controllable_energy_mj", "du_cu_load_imbalance")
        worst = 0.0
        for slot in slots:
            for code, metric in zip(trainer.bc.OBJECTIVE_CODES, metrics):
                bound = slot["bound_" + code]
                if bound:
                    sign = 1 if code == "U" else -1
                    worst = max(worst, sign * (bound - slot[metric]) * 100 / bound)
        row["worst_violation_pct"] = 0.0 if row["joint_sat_0pct"] else worst
    else:
        row, _ = core.evaluate(method.removesuffix("-2").removesuffix("-3"), model,
                               weights, args.repetition, experts)
    keys = ["odu_utilisation", "controllable_energy_mj", "du_cu_load_imbalance",
            "five_slot_feasible", "fallback_rate", "requested_intent_utility" if args.mask
            else "normalized_requested_utility"]
    if args.mask:
        keys.extend(["joint_sat_0pct", "worst_violation_pct"])
    result = {key: float(row[key]) for key in keys}
    print(json.dumps({**vars(args), "validation_seed": 12026, **result}, indent=2,
                     allow_nan=False, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check all 81 selected checkpoint hashes")
    run = commands.add_parser("evaluate", help="One macro on the validation scenario")
    fit = commands.add_parser("train", help="Train one seed cell in runs/")
    for command in (run, fit):
        command.add_argument("--ppo", type=int, choices=SEEDS, default=1234)
        command.add_argument("--order", type=int, choices=SEEDS, default=1234)
    fit.add_argument("method", choices=(*SPECIALISTS, *BASELINES))
    fit.add_argument("--macros", type=int, required=True, help="Five 100-step episodes per macro")
    run.add_argument("method", choices=("APC", "APC-2", *BASELINES, *CONTROLLERS))
    run.add_argument("--intent", type=float, nargs="+", help="U E L (U E for -2); default equal")
    run.add_argument("--repetition", type=int, default=0, help="Validation order index 0..19")
    run.add_argument("--mask", choices=MASKS)
    run.add_argument("--level", choices=("relaxed", "moderate"))
    run.add_argument("--checkpoint", type=Path, help="Trusted local learned baseline checkpoint")
    run.add_argument("--specialists", type=Path, nargs="+", help="Trusted APC checkpoints in intent order")
    args = parser.parse_args()
    verify_calibration()
    if args.command == "verify":
        for record in registry().values():
            checked(record)
        print("81 selected checkpoints verified (27 specialists, 54 learned baselines)")
        return
    if args.command == "train":
        limit = 2000 if args.method in SPECIALISTS else 6000
        if not 1 <= args.macros <= limit:
            parser.error(f"Choose 1..{limit} macros")
        return train(args)
    size = 2 if args.method.endswith("-2") else 3
    args.intent = args.intent or [1 / size] * size
    if len(args.intent) != size or not all(math.isfinite(x) for x in args.intent) or min(args.intent) < 0 or not math.isclose(sum(args.intent), 1, abs_tol=1e-8):
        parser.error(f"Provide {size} nonnegative weights summing to one")
    bounded = args.method in CONTROLLERS or args.method.startswith("BC-")
    if bounded != bool(args.mask) or bounded != bool(args.level):
        parser.error("Supply both --mask and --level for bound methods only")
    if args.checkpoint and args.method not in BASELINES:
        parser.error("Only learned baselines accept --checkpoint")
    if args.specialists and (not args.method.startswith("APC") or len(args.specialists) != size):
        parser.error("Supply one checkpoint per objective for APC or APC-2 only")
    if not 0 <= args.repetition < 20:
        parser.error("Use a repetition from 0 to 19")
    evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
