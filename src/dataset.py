import re

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from config import WINDOW_SIZE, LABEL_MAP
from encoding import window_to_tensor


SEQ_CANDIDATES = [
    "sequence",
    "seq",
    "protein_sequence",
    "amino_acid_sequence",
    "primary_structure",
    "sequence_string"
]

SS_CANDIDATES = [
    "secondary_structure",
    "ss",
    "structure",
    "protein_structure",
    "secondary_structure_dssp",
    "dssp",
    "ss8",
    "ss3",
    "labels",
    "label"
]


def normalize_ss(ch: str) -> str:
    """
    Normalize secondary structure characters to Q3 labels:
        H: helix
        E: strand
        C: coil/other

    DSSP 8-class mapping:
        H, G, I -> H
        E, B    -> E
        C, T, S, others -> C
    """
    ch = ch.upper()

    if ch in "HGI":
        return "H"

    if ch in "EB":
        return "E"

    if ch == "C":
        return "C"

    # Some datasets may already use numeric Q3 labels.
    # This assumes:
    #   0 -> C
    #   1 -> H
    #   2 -> E
    if ch == "0":
        return "C"

    if ch == "1":
        return "H"

    if ch == "2":
        return "E"

    return "C"


def find_column(df: pd.DataFrame, candidates):
    """
    Try to find a suitable column name.
    """
    normalized = {}

    for col in df.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_")
        normalized[key] = col

    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    return None


def load_protein_csv(
    path: str,
    seq_col: str = None,
    ss_col: str = None,
    max_proteins: int = None
):
    """
    Load a CSV file where each row is one protein.

    Expected columns:
        - sequence string
        - per-residue secondary structure string

    The two strings must have equal length.
    """
    df = pd.read_csv(path)

    if seq_col is None:
        seq_col = find_column(df, SEQ_CANDIDATES)

    if ss_col is None:
        ss_col = find_column(df, SS_CANDIDATES)

    if seq_col is None or ss_col is None:
        raise ValueError(
            "Could not automatically detect sequence and secondary structure columns.\n"
            f"Available columns: {df.columns.tolist()}\n"
            "Pass them manually using --seq-col and --ss-col."
        )

    sequences = []
    structures = []
    skipped = 0

    for seq_raw, ss_raw in zip(df[seq_col].astype(str), df[ss_col].astype(str)):
        # Remove spaces, commas, brackets, quotes, etc.
        # This helps when the CSV stores lists like ['A', 'C', 'H'].
        seq = re.sub(r"[\s,;|\[\]']+", "", seq_raw).upper()
        ss = re.sub(r"[\s,;|\[\]']+", "", ss_raw).upper()

        if len(seq) == 0 or len(ss) == 0:
            skipped += 1
            continue

        if len(seq) != len(ss):
            skipped += 1
            continue

        normalized_ss = "".join(normalize_ss(ch) for ch in ss)

        sequences.append(seq)
        structures.append(normalized_ss)

        if max_proteins is not None and len(sequences) >= max_proteins:
            break

    if len(sequences) == 0:
        raise ValueError(
            "No valid protein rows were loaded.\n"
            "Check that the sequence and secondary structure columns have equal-length strings."
        )

    print(f"Loaded {len(sequences)} proteins. Skipped {skipped} invalid rows.")

    return sequences, structures


def protein_group_split(
    sequences,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15
):
    """
    Split by protein, not by residue.

    This avoids leakage from overlapping residue windows.
    """
    n = len(sequences)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n).tolist()

    if n < 3:
        return indices, indices[:1], indices[-1:]

    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac))

    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    if len(test_idx) == 0:
        test_idx = val_idx[-1:]

    return train_idx, val_idx, test_idx


class ProteinWindowDataset(Dataset):
    """
    Dataset that yields residue windows.

    Each sample:
        x: tensor of shape (window_size, feature_dim)
        y: label of the center residue, integer in {0, 1, 2}
    """

    def __init__(
        self,
        sequences,
        structures,
        protein_indices,
        window_size: int = WINDOW_SIZE,
        stride: int = 1
    ):
        self.sequences = sequences
        self.structures = structures
        self.window_size = window_size

        self.samples = []

        for protein_idx in protein_indices:
            seq = sequences[protein_idx]
            seq_len = len(seq)

            for center in range(0, seq_len, stride):
                self.samples.append((protein_idx, center))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        protein_idx, center = self.samples[idx]

        sequence = self.sequences[protein_idx]
        structure = self.structures[protein_idx]

        x = window_to_tensor(sequence, center, self.window_size)
        y = LABEL_MAP[structure[center]]

        return x, y