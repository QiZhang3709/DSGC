"""Train DSGC, evaluate a condensed graph, or replay its saved GCNs."""
import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dataset import NAMES, load_data
from evaluate import Evaluator


ROOT = Path(__file__).resolve().parent
EPOCHS = {"cora": 5000, "citeseer": 3000, "pubmed": 2000}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True, type=str.lower, choices=NAMES)
    common.add_argument("--rate", default=0.5, type=float, choices=(0.25, 0.5, 1.0),
                        help="fraction of training nodes retained (default: 0.5)")
    common.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    common.add_argument("--data-root", type=Path, default=ROOT / "data")
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", parents=[common], help="condense from scratch with the best preset")
    train.add_argument("--seed", type=int, default=3407)
    train.add_argument("--epochs", type=int, help="override the last condensation round index")
    train.add_argument("--output", type=Path, help="where to save the new condensed graph and GCNs")
    evaluate = modes.add_parser("evaluate", parents=[common], help="train three fresh GCNs on a saved graph")
    evaluate.add_argument("--seed", type=int, default=3407)
    replay = modes.add_parser("replay", parents=[common], help="run the three archived GCNs on the original test nodes")
    for cmd in (evaluate, replay):
        cmd.add_argument("--checkpoint", type=Path, help="use a different checkpoint instead of the bundled one")
    return parser.parse_args()


def print_scores(scores):
    print("GCN test accuracies:", ", ".join(f"{s:.2%}" for s in scores))
    print(f"Mean test accuracy: {np.mean(scores):.4%}", flush=True)


def main():
    args = arguments()
    rate = f"{args.rate:g}"
    preset = json.loads((ROOT / "presets.json").read_text())[args.dataset][rate]
    bundled = ROOT / "checkpoints" / f"{args.dataset}_{rate}.pt"
    device = torch.device(args.device)
    if args.mode != "replay":
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    print(f"{args.mode} | {NAMES[args.dataset]} | train-node fraction {rate} | "
          f"{preset['synthetic_nodes']} synthetic nodes | {device}", flush=True)
    data = load_data(args.dataset, args.data_root)
    evaluator = Evaluator(data, device)

    def fit_three(graph):
        runs = [evaluator.fit(graph) for _ in range(3)]
        scores, states = zip(*runs)
        print_scores(scores)
        return list(scores), list(states)

    if args.mode == "train":
        from condense import condense

        epochs = EPOCHS[args.dataset] if args.epochs is None else args.epochs
        if epochs < 0:
            raise SystemExit("--epochs must be nonnegative")
        output = args.output or ROOT / "runs" / f"{args.dataset}_{rate}_seed{args.seed}.pt"
        if (ROOT / "checkpoints") in output.resolve().parents:
            raise SystemExit("Choose an output path outside the bundled checkpoints directory.")
        weights = preset["weights"]
        print(f"Trial {preset['trial']} | weights {weights} | seed {args.seed} | rounds 0–{epochs}", flush=True)
        graph = condense(data, args.rate, weights, epochs, device, fit_three)
        scores, states = fit_three(graph)
        archive = {key: tensor.detach().cpu() for key, tensor in graph.items()}
        archive.update(dataset=args.dataset, rate=args.rate, seed=args.seed, epochs=epochs,
                       weights=weights, models=states, test_accuracies=scores)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            pending = Path(tmp) / "graph.pt"
            torch.save(archive, pending)
            pending.replace(output)
        print(f"Saved {output}")
        return

    path = args.checkpoint or bundled
    graph = torch.load(path, map_location="cpu", weights_only=True)
    if (graph["dataset"], graph["rate"]) != (args.dataset, args.rate):
        raise SystemExit("The checkpoint dataset and training-node fraction must match --dataset and --rate.")
    if args.mode == "evaluate":
        fit_three(graph)
    else:
        scores = [evaluator.score(state) for state in graph["models"]]
        print_scores(scores)
        reference = graph.get("test_accuracies")
        if reference is None and path.resolve() == bundled:
            reference = preset["test_accuracies"]
        if reference is not None:
            if not np.allclose(scores, reference, rtol=0, atol=1e-7):
                raise SystemExit(f"Replay differs from the saved test accuracies: {reference}")
            print("All three test accuracies match the saved run.")


if __name__ == "__main__":
    main()
