# Basic training configuration

# Wider context window: Q3 SS prediction benefits from more flanking
# residues than 15 (literature sweet spot is ~17-21 for window classifiers).
WINDOW_SIZE = 17
BATCH_SIZE = 64
EPOCHS = 50  # Increased from 40 for better convergence
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 5.0
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_FACTOR = 0.5
EARLY_STOP_PATIENCE = 10  # Increased from 8
DEVICE = "cpu"
SEED = 42

# 20 standard amino acids + unknown + padding
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX-"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# One-hot amino acid vector + hydrophobicity + charge + polarity + volume
FEATURE_DIM = len(AA_ALPHABET) + 4

# Q3 labels
LABEL_MAP = {
    "C": 0,
    "H": 1,
    "E": 2
}

LABEL_NAMES = ["C", "H", "E"]

# Kyte-Doolittle hydrophobicity scale
HYDROPHOBICITY = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
    "X": 0.0,
    "-": 0.0
}

# Formal side-chain charge at physiological pH
CHARGE = {
    "D": -1.0, "E": -1.0,
    "K": 1.0, "R": 1.0, "H": 1.0,
}

# Polarity: 1.0 = polar/charged, 0.0 = nonpolar/hydrophobic
POLARITY = {
    "A": 0.0, "V": 0.0, "L": 0.0, "I": 0.0, "P": 0.0,
    "F": 0.0, "W": 0.0, "M": 0.0, "G": 0.0, "C": 0.0,
    "S": 1.0, "T": 1.0, "Y": 1.0, "N": 1.0, "Q": 1.0,
    "D": 1.0, "E": 1.0, "K": 1.0, "R": 1.0, "H": 1.0,
}

# Zamyatnin residue volumes (A^3), min-max normalized downstream
RESIDUE_VOLUME = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

# New: Model architecture parameters
HIDDEN_SIZE_1 = 256
HIDDEN_SIZE_2 = 128
DROPOUT_RATE = 0.3  # Slightly higher dropout for regularization

# New: Temporal encoding - repeat each residue for better LIF dynamics
TIME_STEPS_PER_RESIDUE = 3

# New: Enable mixed precision training
USE_AMP = False  # Set to True if GPU supports it

# New: Data augmentation parameters
AUGMENTATION_PROB = 0.0  # Set >0 for random amino acid substitutions