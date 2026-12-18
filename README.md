# SA-MTGCN: Syntactic-Aware Multi-Task Graph Convolutional Network for ABSA

Reference implementation for **Syntactic-Aware Multi-Task Graph Convolutional Network (SA-MTGCN)** addressing subword-to-syntactic-tree misalignment in Aspect-Based Sentiment Analysis (ABSA) across Aspect Term Extraction (ATE) and Sentiment Polarity Classification (SPC).

## Repository Structure

```text
SA-MTGCN/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
└── src/
    ├── alignment.py
    ├── model.py
    ├── train.py
    └── eval.py
```

## Setup

```bash
conda create -n samtgcn python=3.10 -y
conda activate samtgcn
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Reproducing Experiments

Set a fixed random seed and run training on a benchmark dataset (`semeval14_rest`, `semeval14_laptop`, `twitter`, or `edurabsa`):

```bash
python src/train.py --dataset edurabsa --seed 42 --epochs 20 --batch-size 16 --lr 2e-5
```

Evaluate saved predictions or checkpoints:

```bash
python src/eval.py --dataset edurabsa
```

## Datasets

See `data/README.md` for dataset access, formatting, and train/validation/test split details for SemEval-2014 (Restaurant and Laptop), Twitter, and EduRABSA.
