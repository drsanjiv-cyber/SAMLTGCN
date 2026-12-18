import argparse
from sklearn.metrics import accuracy_score, f1_score


def evaluate_predictions(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": acc, "macro_f1": macro_f1}


def main():
    parser = argparse.ArgumentParser(description="Evaluate SA-MTGCN predictions")
    parser.add_argument("--dataset", type=str, default="edurabsa")
    args = parser.parse_args()
    print(f"Evaluation helper ready for dataset: {args.dataset}")


if __name__ == "__main__":
    main()
