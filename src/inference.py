import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple

from config import WINDOW_SIZE, FEATURE_DIM, LABEL_NAMES
from encoding import window_to_tensor
from model import SNN


def predict_single_sequence(
    sequence: str,
    model_path: str = "outputs/best_snn_protein_ss.pt",
    device: str = "cpu"
) -> Tuple[str, np.ndarray]:
    """
    Predict secondary structure for a single protein sequence.
    
    Args:
        sequence: Amino acid sequence string
        model_path: Path to trained model
        device: Device to use
    
    Returns:
        Tuple of (predicted Q3 string, confidence scores for each position)
    """
    # Load model
    model = SNN(input_dim=FEATURE_DIM).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()
    
    # Predict each position
    predictions = []
    confidences = []
    
    for i in range(len(sequence)):
        # Create window
        x = window_to_tensor(sequence, i, WINDOW_SIZE)
        
        # Run inference
        with torch.no_grad():
            x_batch = x.unsqueeze(1).to(device)
            logits = model(x_batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            
        pred_idx = np.argmax(probs)
        predictions.append(LABEL_NAMES[pred_idx])
        confidences.append(probs)
    
    return ''.join(predictions), np.array(confidences)


def predict_bulk(
    sequences: List[str],
    model_path: str = "outputs/best_snn_protein_ss.pt",
    batch_size: int = 32,
    device: str = "cpu"
) -> List[Tuple[str, np.ndarray]]:
    """
    Predict secondary structure for multiple protein sequences.
    """
    results = []
    
    for seq in sequences:
        pred, conf = predict_single_sequence(seq, model_path, device)
        results.append((pred, conf))
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Predict protein secondary structure")
    parser.add_argument("--sequence", help="Single amino acid sequence")
    parser.add_argument("--fasta", help="Path to FASTA file")
    parser.add_argument("--csv", help="Path to CSV file with sequences")
    parser.add_argument("--seq-col", default="sequence", help="Column name for sequences")
    parser.add_argument("--model", default="outputs/best_snn_protein_ss.pt", help="Model path")
    parser.add_argument("--output", default="predictions.csv", help="Output file")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    sequences = []
    names = []
    
    if args.sequence:
        sequences = [args.sequence]
        names = ["query"]
    elif args.fasta:
        from Bio import SeqIO
        for record in SeqIO.parse(args.fasta, "fasta"):
            sequences.append(str(record.seq))
            names.append(record.id)
    elif args.csv:
        df = pd.read_csv(args.csv)
        sequences = df[args.seq_col].tolist()
        names = df.get("id", [f"seq_{i}" for i in range(len(df))]).tolist()
    else:
        print("Please provide --sequence, --fasta, or --csv")
        return
    
    # Run predictions
    results = predict_bulk(sequences, args.model, device=device)
    
    # Save results
    output_data = {
        "id": names,
        "sequence": sequences,
        "prediction": [pred for pred, _ in results]
    }
    
    # Add confidence scores
    for label in LABEL_NAMES:
        output_data[f"confidence_{label}"] = [
            conf[:, LABEL_NAMES.index(label)].mean()
            for _, conf in results
        ]
    
    df_out = pd.DataFrame(output_data)
    df_out.to_csv(args.output, index=False)
    
    print(f"Saved predictions to {args.output}")
    
    # Print summary
    print("\n" + "="*50)
    print("PREDICTION SUMMARY")
    print("="*50)
    for name, seq, (pred, conf) in zip(names, sequences, results):
        print(f"\n{name} ({len(seq)} residues):")
        print(f"Sequence: {seq}")
        print(f"Prediction: {pred}")
        print(f"Avg. confidence: {conf.mean(axis=0).max():.3f}")


if __name__ == "__main__":
    main()