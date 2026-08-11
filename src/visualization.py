import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE

from config import WINDOW_SIZE, LABEL_NAMES, LABEL_MAP, DEVICE, FEATURE_DIM
from dataset import load_protein_csv, protein_group_split, ProteinWindowDataset
from model import SNN

# Set style for pretty plots
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 12


def create_output_dir():
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def plot_architecture_diagram(out_dir):
    """Draws a conceptual diagram of the SNN pipeline."""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2)
    ax.axis('off')
    ax.set_title("Enhanced SNN Architecture: Sequence to Spikes to Structure", fontsize=16, pad=20)

    # Boxes with enhanced architecture
    boxes = [
        (0.5, "Input Window\n(17 Residues)", "#E3F2FD"),
        (2.0, "Temporal\nEncoding\n(3x repetition)", "#BBDEFB"),
        (3.5, "Input\nProjection\n(64 dims)", "#90CAF9"),
        (5.5, "LIF Layer 1\n(256 Neurons)", "#64B5F6"),
        (7.5, "LIF Layer 2\n(128 Neurons)", "#42A5F5"),
        (9.5, "MLP Readout\n(Q3 Class)", "#2196F3")
    ]

    for x, text, color in boxes:
        rect = mpatches.FancyBboxPatch((x-0.8, 0.7), 1.6, 0.6, 
                                       boxstyle="round,pad=0.1", 
                                       fc=color, ec="black", lw=1.5)
        ax.add_patch(rect)
        ax.text(x, 1.0, text, ha='center', va='center', fontsize=10, fontweight='bold')

    # Arrows
    for x in [1.3, 2.7, 4.3, 6.3, 8.3]:
        ax.annotate("", xy=(x+0.4, 1.0), xytext=(x, 1.0),
                    arrowprops=dict(arrowstyle="->", color="black", lw=2))

    plt.tight_layout()
    plt.savefig(out_dir / "1_architecture_diagram.png", bbox_inches='tight')
    plt.close()
    print("Saved architecture diagram.")


def plot_snn_internals(model, x, seq_str, true_label, pred_label, out_dir):
    """Visualizes the Input Features and the Internal Spike Trains."""
    # x shape from dataset is (time, features). We need (time, batch, features)
    x_batch = x.unsqueeze(1).to(DEVICE) 

    # Run forward pass to get spikes
    with torch.no_grad():
        # Get intermediate values
        x_proj = model.input_proj(x_batch)
        spikes1, state1 = model.lif1(x_proj)
        spikes2, state2 = model.lif2(spikes1)

    # Convert to numpy
    spikes1_np = spikes1.squeeze(1).cpu().numpy()
    spikes2_np = spikes2.squeeze(1).cpu().numpy()
    x_proj_np = x_proj.squeeze(1).cpu().numpy()
    input_np = x.cpu().numpy()

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [1, 1.5, 1.5]})
    fig.suptitle("Inside the Enhanced SNN: From Amino Acids to Spike Trains", fontsize=18)

    # 1. Input Feature Heatmap
    sns.heatmap(input_np[:, :21].T, cmap="viridis", cbar=False, ax=axes[0], 
                xticklabels=list(seq_str), yticklabels=False)
    axes[0].set_title(f"Input Encoding (Window of {len(seq_str)} Residues, {input_np.shape[0]} timesteps)", fontsize=14)
    axes[0].set_ylabel("Features")

    # 2. Spike Raster Plot (Layer 1)
    time_steps, n_neurons = spikes1_np.shape
    n_plot = min(50, n_neurons)
    
    for neuron in range(n_plot):
        spike_times = np.where(spikes1_np[:, neuron] > 0)[0]
        axes[1].scatter(spike_times, np.ones_like(spike_times) * neuron, 
                        marker='|', s=100, color='black', linewidths=1.5)
        
    axes[1].set_xlim(-0.5, time_steps - 0.5)
    axes[1].set_ylim(-1, n_plot)
    axes[1].set_title("LIF Layer 1 Spike Raster (First 50 Neurons)", fontsize=14)
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("Neuron Index")
    axes[1].set_xticks(range(0, time_steps, 3))
    axes[1].set_xticklabels(list(seq_str)[::3])

    # 3. Firing rates heatmap (Layer 2)
    firing_rates = spikes2_np.mean(axis=0).reshape(8, 16)  # Reshape for visualization
    sns.heatmap(firing_rates, cmap="Reds", ax=axes[2], cbar_kws={'label': 'Firing Rate'})
    axes[2].set_title("LIF Layer 2 Firing Rates (Average over time)", fontsize=14)
    axes[2].set_xlabel("Neuron (Grouped)")
    axes[2].set_ylabel("Neuron (Grouped)")

    plt.tight_layout()
    plt.savefig(out_dir / "2_snn_internals.png", bbox_inches='tight')
    plt.close()
    print("Saved SNN internals visualization.")


def plot_sequence_prediction(seq_str, true_label, pred_label, probabilities, out_dir):
    """Shows the sequence with True vs Predicted colors and confidence."""
    label_colors = {"C": "#FF9800", "H": "#4CAF50", "E": "#2196F3"} # Orange, Green, Blue
    
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_title("Secondary Structure Prediction Result with Confidence", fontsize=16)
    ax.axis('off')

    # Draw True Labels
    ax.text(0.02, 0.7, "True:", fontsize=14, fontweight='bold', va='center')
    for i, (aa, ss) in enumerate(zip(seq_str, true_label)):
        color = label_colors.get(ss, "gray")
        rect = mpatches.Rectangle((0.08 + i*0.045, 0.6), 0.04, 0.2, fc=color, ec='black')
        ax.add_patch(rect)
        ax.text(0.08 + i*0.045 + 0.02, 0.7, aa, ha='center', va='center', fontsize=10)

    # Draw Predicted Labels with confidence
    ax.text(0.02, 0.3, "Pred:", fontsize=14, fontweight='bold', va='center')
    for i, (aa, ss, probs) in enumerate(zip(seq_str, pred_label, probabilities)):
        color = label_colors.get(ss, "gray")
        rect = mpatches.Rectangle((0.08 + i*0.045, 0.2), 0.04, 0.2, fc=color, ec='black')
        ax.add_patch(rect)
        ax.text(0.08 + i*0.045 + 0.02, 0.3, aa, ha='center', va='center', fontsize=10)
        
        # Show confidence
        confidence = max(probs)
        ax.text(0.08 + i*0.045 + 0.02, 0.15, f"{confidence:.2f}", 
                ha='center', va='center', fontsize=8, color='gray')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#4CAF50', edgecolor='black', label='Helix (H)'),
        mpatches.Patch(facecolor='#2196F3', edgecolor='black', label='Strand (E)'),
        mpatches.Patch(facecolor='#FF9800', edgecolor='black', label='Coil (C)')
    ]
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.0, 0.5))

    plt.tight_layout()
    plt.savefig(out_dir / "3_prediction_visual.png", bbox_inches='tight')
    plt.close()
    print("Saved prediction visualization.")


def plot_confusion_matrix(y_true, y_pred, out_dir):
    """Generates a professional confusion Matrix with percentages."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cm_percent = cm / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax1)
    ax1.set_xlabel("Predicted Label")
    ax1.set_ylabel("True Label")
    ax1.set_title("Confusion Matrix (Counts)")
    
    # Percentages
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax2)
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")
    ax2.set_title("Confusion Matrix (Percentages)")
    
    plt.tight_layout()
    plt.savefig(out_dir / "4_confusion_matrix.png", bbox_inches='tight')
    plt.close()
    print("Saved confusion matrix.")


def plot_tsne_embeddings(model, loader, out_dir, n_samples=500):
    """Visualizes the learned representations using t-SNE."""
    print("Computing t-SNE embeddings...")
    
    model.eval()
    embeddings = []
    labels = []
    
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if len(embeddings) >= n_samples:
                break
                
            x = x.transpose(0, 1).to(DEVICE)
            
            # Get intermediate embeddings
            x_proj = model.input_proj(x)
            spikes1, _ = model.lif1(x_proj)
            spikes2, _ = model.lif2(spikes1)
            
            # Pool over time
            embedding = spikes2.mean(dim=0).cpu().numpy()
            
            embeddings.extend(embedding)
            labels.extend(y.numpy())
    
    embeddings = np.array(embeddings)[:n_samples]
    labels = np.array(labels)[:n_samples]
    
    # t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#FF9800', '#4CAF50', '#2196F3']
    for label in range(3):
        mask = labels == label
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                  c=colors[label], label=LABEL_NAMES[label], alpha=0.6, s=50)
    
    ax.set_title("t-SNE Visualization of Learned Representations")
    ax.set_xlabel("t-SNE Component 1")
    ax.set_ylabel("t-SNE Component 2")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_dir / "5_tsne_visualization.png", bbox_inches='tight')
    plt.close()
    print("Saved t-SNE visualization.")


def main():
    out_dir = create_output_dir()

    # 1. Load Data and Model
    print("Loading dataset for visualization...")
    sequences, structures = load_protein_csv(
        path="data/raw/2018-06-06-pdb-intersect-pisces.csv",
        seq_col="seq", ss_col="sst3", max_proteins=100
    )
    
    _, _, test_idx = protein_group_split(sequences, seed=42)
    test_ds = ProteinWindowDataset(sequences, structures, test_idx, WINDOW_SIZE, stride=1)
    
    # Pick a sample
    sample_idx = 50
    x, y_true = test_ds[sample_idx]
    
    # Get sequence
    protein_idx, center = test_ds.samples[sample_idx]
    half = WINDOW_SIZE // 2
    seq_str = ""
    for pos in range(center - half, center + half + 1):
        if 0 <= pos < len(sequences[protein_idx]):
            seq_str += sequences[protein_idx][pos]
        else:
            seq_str += "-"

    print("Loading trained model...")
    model = SNN(input_dim=FEATURE_DIM).to(DEVICE)
    model.load_state_dict(torch.load("outputs/best_snn_protein_ss.pt", map_location=DEVICE, weights_only=True))
    model.eval()

    # Get Prediction with probabilities
    with torch.no_grad():
        x_batch = x.unsqueeze(1).to(DEVICE)
        logits = model(x_batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        y_pred = logits.argmax(dim=1).item()

    true_str = LABEL_NAMES[y_true]
    pred_str = LABEL_NAMES[y_pred]
    
    # Get probabilities for each residue in the window
    window_probs = []
    window_preds = []
    for i in range(len(seq_str)):
        # This is simplified - in reality we'd need to run inference for each center
        window_probs.append(probs)
        window_preds.append(pred_str)
    
    print(f"Generating visuals for sample: True={true_str}, Pred={pred_str}")

    # 2. Generate Figures
    plot_architecture_diagram(out_dir)
    plot_snn_internals(model, x, seq_str, true_str, pred_str, out_dir)
    plot_sequence_prediction(seq_str, true_str, pred_str, window_probs, out_dir)
    
    # Confusion Matrix on test set
    print("Generating confusion matrix...")
    y_trues = []
    y_preds = []
    for i in range(min(200, len(test_ds))):
        x_batch, y_t = test_ds[i]
        with torch.no_grad():
            logits = model(x_batch.unsqueeze(1).to(DEVICE))
            y_p = logits.argmax(dim=1).item()
        y_trues.append(y_t)
        y_preds.append(y_p)
        
    plot_confusion_matrix(y_trues, y_preds, out_dir)
    
    # t-SNE on test embeddings
    print("Generating t-SNE visualization...")
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False)
    plot_tsne_embeddings(model, test_loader, out_dir)

    print(f"\nAll visualizations saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()