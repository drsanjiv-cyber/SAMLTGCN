import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from model import SAMTGCN


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train SA-MTGCN")
    parser.add_argument("--dataset", type=str, default="edurabsa")
    parser.add_argument("--model-name", type=str, default="roberta-base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--alpha", type=float, default=0.5, help="Weight for multi-task loss")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SAMTGCN(model_name=args.model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ate_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    spc_criterion = nn.CrossEntropyLoss()

    print(
        f"Initialized SA-MTGCN on {device} | dataset={args.dataset} | "
        f"seed={args.seed} | epochs={args.epochs} | lr={args.lr}"
    )


if __name__ == "__main__":
    main()
