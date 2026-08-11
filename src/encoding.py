import numpy as np
import torch

from config import (
    AA_ALPHABET,
    AA_TO_INDEX,
    HYDROPHOBICITY,
    CHARGE,
    POLARITY,
    RESIDUE_VOLUME,
    WINDOW_SIZE,
    TIME_STEPS_PER_RESIDUE
)

_MIN_VOLUME = min(RESIDUE_VOLUME.values())
_MAX_VOLUME = max(RESIDUE_VOLUME.values())
_VOLUME_RANGE = _MAX_VOLUME - _MIN_VOLUME


def residue_to_vector(aa: str) -> np.ndarray:
    """
    Convert one amino acid residue into a feature vector.

    Feature vector:
    - one-hot amino acid representation
    - scaled hydrophobicity value
    - formal charge (-1 / 0 / +1)
    - polarity (0 nonpolar / 1 polar)
    - normalized side-chain volume

    Padding residue is '-'.
    Unknown residues are mapped to 'X'.
    """
    aa = aa.upper()

    # Treat common gap/separator characters as padding
    if aa in {".", "~", "_"}:
        aa = "-"

    idx = AA_TO_INDEX.get(aa, AA_TO_INDEX["X"])

    onehot = np.zeros(len(AA_ALPHABET), dtype=np.float32)
    onehot[idx] = 1.0

    hydrophobicity = HYDROPHOBICITY.get(aa, HYDROPHOBICITY["X"])

    if aa == "-":
        hydrophobicity_scaled = 0.0
        charge = 0.0
        polarity = 0.0
        volume_scaled = 0.0
    else:
        # Kyte-Doolittle scale is roughly in [-4.5, 4.5]
        hydrophobicity_scaled = (hydrophobicity + 4.5) / 9.0
        charge = CHARGE.get(aa, 0.0)
        polarity = POLARITY.get(aa, 0.0)
        volume = RESIDUE_VOLUME.get(aa, (_MIN_VOLUME + _MAX_VOLUME) / 2.0)
        volume_scaled = (volume - _MIN_VOLUME) / _VOLUME_RANGE

    extra = np.array(
        [hydrophobicity_scaled, charge, polarity, volume_scaled],
        dtype=np.float32
    )

    return np.concatenate([onehot, extra])


def window_to_tensor(
    sequence: str,
    center: int,
    window_size: int = WINDOW_SIZE
) -> torch.Tensor:
    """
    Build a temporal SNN input from a residue window with temporal encoding.
    
    Each residue is repeated TIME_STEPS_PER_RESIDUE times to give the LIF
    neurons time to integrate and fire meaningfully.

    Input:
        sequence: full protein sequence
        center: index of residue to classify
        window_size: number of residues in context window

    Output:
        tensor of shape (window_size * TIME_STEPS_PER_RESIDUE, feature_dim)
    """
    if window_size % 2 == 0:
        # For center-residue prediction, odd window size is preferred.
        window_size += 1

    half = window_size // 2
    n = len(sequence)

    vectors = []

    for pos in range(center - half, center + half + 1):
        if 0 <= pos < n:
            aa = sequence[pos]
        else:
            aa = "-"

        residue_vec = residue_to_vector(aa)
        
        # Repeat the same residue vector for temporal encoding
        for _ in range(TIME_STEPS_PER_RESIDUE):
            vectors.append(residue_vec.copy())

    features = np.stack(vectors).astype(np.float32)
    return torch.from_numpy(features)


def augment_sequence(sequence: str, mutation_prob: float = 0.0) -> str:
    """
    Augment sequence by randomly mutating amino acids with similar properties.
    Useful for training data augmentation.
    """
    if mutation_prob <= 0 or np.random.random() > mutation_prob:
        return sequence
    
    # Group amino acids by physicochemical properties
    similar_groups = [
        "AVLIM",  # Hydrophobic
        "FWY",    # Aromatic
        "ST",     # Small polar
        "NDEQ",   # Charged polar
        "KR",     # Basic
        "H",      # Histidine
        "P",      # Proline
        "G",      # Glycine
        "C"       # Cysteine
    ]
    
    seq_list = list(sequence)
    for i, aa in enumerate(seq_list):
        if aa == '-' or np.random.random() > mutation_prob:
            continue
        
        for group in similar_groups:
            if aa in group:
                # Replace with another amino acid from the same group
                new_aa = np.random.choice(list(group))
                seq_list[i] = new_aa
                break
    
    return ''.join(seq_list)