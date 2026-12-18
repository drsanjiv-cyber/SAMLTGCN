from typing import Dict, List, Tuple
import numpy as np
import spacy
import torch

_NLP = None


def get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


def build_word_dependency_matrix(text: str) -> Tuple[List[str], List[Tuple[int, int]], np.ndarray]:
    """
    Extracts word tokens, (start_char, end_char) spans, and a symmetric
    word-level syntactic adjacency matrix with self-loops using spaCy.
    """
    nlp = get_nlp()
    doc = nlp(text)
    words = [token.text for token in doc]
    spans = [(token.idx, token.idx + len(token.text)) for token in doc]
    n = len(words)
    adj = np.eye(n, dtype=np.float32)

    for token in doc:
        if token.head != token:
            i, j = token.i, token.head.i
            adj[i, j] = 1.0
            adj[j, i] = 1.0

    return words, spans, adj


def align_subwords_to_words(
    offsets: List[Tuple[int, int]],
    word_spans: List[Tuple[int, int]],
) -> List[int]:
    """
    Maps each subword token index to its overlapping word index (-1 if special/unaligned).
    """
    subword_to_word: List[int] = []
    for s_start, s_end in offsets:
        if s_start == 0 and s_end == 0:
            subword_to_word.append(-1)
            continue

        matched_word = -1
        best_overlap = 0
        for w_idx, (w_start, w_end) in enumerate(word_spans):
            overlap = min(s_end, w_end) - max(s_start, w_start)
            if overlap > best_overlap:
                best_overlap = overlap
                matched_word = w_idx

        subword_to_word.append(matched_word)
    return subword_to_word


def build_aligned_subword_graph(
    offsets: List[Tuple[int, int]],
    word_spans: List[Tuple[int, int]],
    word_adj: np.ndarray,
) -> Dict[str, torch.Tensor]:
    """
    Projects word-level syntactic adjacency to subword tokens and applies
    row-normalized message passing weights.
    """
    num_subwords = len(offsets)
    sw_map = align_subwords_to_words(offsets, word_spans)
    sw_adj = np.eye(num_subwords, dtype=np.float32)

    for i, w_i in enumerate(sw_map):
        if w_i < 0:
            continue
        for j, w_j in enumerate(sw_map):
            if w_j < 0:
                continue
            if word_adj[w_i, w_j] > 0:
                sw_adj[i, j] = 1.0

    row_sum = sw_adj.sum(axis=-1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    norm_adj = sw_adj / row_sum

    return {
        "subword_to_word": torch.tensor(sw_map, dtype=torch.long),
        "norm_adj": torch.tensor(norm_adj, dtype=torch.float32),
    }
