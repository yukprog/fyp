import sys
from pathlib import Path
import random
import argparse
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
from code.siamese_network.modeling.model import SiameseStructuralGNN
from code.siamese_network.data_handling.dataset import CharacterGraphDataset

def find_project_root_for_path(marker='data'):
    """
    Robustly finds the project root directory by searching upwards for a marker folder.

    Args:
        marker (str): The name of a folder that indicates the project root.

    Returns:
        Path: The path to the project root directory.

    Raises:
        FileNotFoundError: If the project root cannot be located.
    """
    current_path = Path(__file__).resolve()
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists() and (parent / 'code').exists():
            return parent
    raise FileNotFoundError(f"Could not find project root. Make sure it contains a '{marker}' folder.")

try:
    project_root = find_project_root_for_path()
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))
except FileNotFoundError as e:
    print(f"Error setting up path: {e}")
    sys.exit(1)

@torch.no_grad()
def generate_embeddings(model, loader, device):
    """
    Generates high-dimensional embeddings for all graphs in a dataset using a trained model.

    Args:
        model (nn.Module): The trained model (or its encoder part).
        loader (DataLoader): The DataLoader for the dataset.
        device (torch.device): The device to run inference on.

    Returns:
        tuple[torch.Tensor, list[str]]: A tuple containing the concatenated embeddings
                                        and a list of corresponding labels.
    """
    model.eval()
    all_embeddings = []
    all_labels = []

    print("Generating embeddings for each graph in the dataset...")
    
    graph_files = loader.dataset.graph_files
    batch_size = loader.batch_size
    
    pbar = tqdm(range(0, len(graph_files), batch_size), desc="Generating Embeddings")
    for i in pbar:
        batch_paths = graph_files[i:i + batch_size]
        if not batch_paths:
            continue

        graph_data_list = [torch.load(p, map_location='cpu', weights_only=False) for p in batch_paths]
        
        batch = Batch.from_data_list(graph_data_list).to(device)
        
        embeddings = model.encoder(batch)
        all_embeddings.append(embeddings.cpu())

        for graph_path in batch_paths:
            class_name = f"{graph_path.parent.parent.name}_{graph_path.parent.name}"
            all_labels.append(class_name)

    return torch.cat(all_embeddings, dim=0), all_labels

def main(args):
    """
    Main function to load a model and dataset, generate embeddings, reduce their
    dimensionality using t-SNE, and create a 2D scatter plot to visualize the
    embedding space.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading the trained model encoder...")
    model = SiameseStructuralGNN(
        node_feature_dim=args.node_feature_dim,
        edge_feature_dim=args.edge_feature_dim,
        embedding_dim=args.embedding_dim
    ).to(device)
    
    encoder_path = Path(args.encoder_path)
    if not encoder_path.exists():
        print(f"Error: Encoder path not found at '{encoder_path}'")
        return
        
    state_dict = torch.load(encoder_path, map_location=device)
    model.encoder.load_state_dict(state_dict)
    print(f"Successfully loaded encoder from {encoder_path}")

    root_dir = project_root
    graph_data_base_dir = root_dir / "data" / "graph_data"
    
    all_class_dirs = []
    for name in args.dataset_names:
        dataset_dir = graph_data_base_dir / name
        if dataset_dir.exists():
            all_class_dirs.extend([p for p in dataset_dir.iterdir() if p.is_dir()])
    
    all_unique_class_names = sorted([f"{p.parent.name}_{p.name}" for p in all_class_dirs])
    random.seed(42)
    random.shuffle(all_unique_class_names)

    split_idx = int(len(all_unique_class_names) * args.train_split_ratio)
    val_classes = all_unique_class_names[split_idx:]
    
    print("\n--- Loading Validation Data for Visualization ---")
    val_dataset = CharacterGraphDataset(
        base_path=graph_data_base_dir,
        dataset_names=args.dataset_names,
        class_list_filter=val_classes
    )
    
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    embeddings, labels = generate_embeddings(model, val_loader, device)
    print(f"Generated {len(embeddings)} embeddings.")

    unique_labels = sorted(list(set(labels)))
    if args.num_classes_to_plot < len(unique_labels):
        print(f"Visualizing a random subset of {args.num_classes_to_plot} classes for clarity...")
        random.shuffle(unique_labels)
        labels_to_plot = unique_labels[:args.num_classes_to_plot]
        
        indices_to_keep = [i for i, label in enumerate(labels) if label in labels_to_plot]
        
        embeddings = embeddings[indices_to_keep]
        labels = [labels[i] for i in indices_to_keep]
        print(f"Plotting {len(labels)} points from {args.num_classes_to_plot} classes.")

    print(f"Performing t-SNE with perplexity={args.perplexity}... (this may take a while)")
    tsne = TSNE(n_components=2, verbose=1, perplexity=args.perplexity, max_iter=1000, learning_rate='auto', init='pca')
    tsne_results = tsne.fit_transform(embeddings.numpy())

    print("Plotting results...")
    df = pd.DataFrame()
    df['tsne-2d-one'] = tsne_results[:,0]
    df['tsne-2d-two'] = tsne_results[:,1]
    df['label'] = labels

    plt.figure(figsize=(16, 16))
    sns.scatterplot(
        x="tsne-2d-one", y="tsne-2d-two",
        hue="label",
        palette=sns.color_palette("hsv", len(set(labels))),
        data=df,
        legend="full" if args.num_classes_to_plot <= 30 else False,
        alpha=0.7
    )
    plt.title(f't-SNE Projection of GNN Embeddings ({args.num_classes_to_plot} classes, Perplexity: {args.perplexity})')
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    
    save_path = project_root / "reports" / "gnn_embedding_visualization.png"
    save_path.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(save_path)
    print(f"Visualization saved to: {save_path}")
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize GNN embeddings using t-SNE.")
    parser.add_argument('--encoder_path', type=str, required=True, 
                        help='Path to the saved encoder .pth file.')
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, 
                        help='Names of the dataset folders used for training.')
    parser.add_argument('--node_feature_dim', type=int, default=3, help='Dimension of node features.')
    parser.add_argument('--edge_feature_dim', type=int, default=2, help='Dimension of edge features.')
    parser.add_argument('--embedding_dim', type=int, default=256, help='Dimension of the graph embedding vector.')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for generating embeddings.')
    parser.add_argument('--train_split_ratio', type=float, default=0.85, help='Ratio of classes used for training (must match training script).')
    parser.add_argument('--num_classes_to_plot', type=int, default=20, 
                        help='Number of random classes to visualize. Plotting all can be messy.')
    parser.add_argument('--perplexity', type=int, default=30, 
                        help='Perplexity for t-SNE. Related to the number of nearest neighbors. Typical values are between 5 and 50.')

    args = parser.parse_args()
    main(args)