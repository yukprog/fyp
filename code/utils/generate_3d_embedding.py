import argparse
import json
import sys
from pathlib import Path
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm
import joblib
from torch_geometric.data import Batch
from code.siamese_network.data_handling.dataset import (
    InferenceJsonDataset, CharacterGraphDataset, DualBranchTestDataset
)
from code.siamese_network.modeling.model import (
    HybridSSN, StructuralGNN_V2, TrainableSymmetricCrossAttentionFusionModel
)

try:
    """
    Dynamically adds the project root directory to the system path.
    This allows for correct module resolution when running the script from any location.
    """
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
except IndexError:
    raise RuntimeError("Could not determine project root.")

def collate_fn_dual_branch(batch):
    """
    Custom collate function for the `DualBranchTestDataset`.

    It filters `None` values and properly batches tuples of (image, graph, label),
    using `torch.stack` for images/labels and `torch_geometric.data.Batch` for graphs.

    Args:
        batch (list): A list of (image, graph, label) tuples.

    Returns:
        tuple or None: A tuple of (batched_images, batched_graphs, batched_labels),
                       or (None, None, None) if the batch is empty after filtering.
    """
    batch = [item for item in batch if item is not None]
    if not batch:
        return None, None, None

    images, graphs, labels = zip(*batch)

    batched_images = torch.stack(images, 0)
    batched_labels = torch.stack(labels, 0)

    batched_graphs = Batch.from_data_list(graphs)
    
    return batched_images, batched_graphs, batched_labels

def generate_embeddings(args):
    """
    Generates 3D embeddings for a web visualization.

    This function performs a two-step process:
    1. Extracts high-dimensional embeddings from a trained fusion model for the entire test set.
    2. Uses t-SNE to reduce these embeddings to 3 dimensions for high-quality visualization and saves them to a JSON file.
    3. Trains a separate PCA model on the same high-dimensional data and saves it. This PCA model is much faster and can be used for real-time projection of single query points in the web app.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    with open(args.json_path_v, 'r') as f:
        data_split = json.load(f)

    train_data = data_split.get('train', {})
    if not train_data:
        raise ValueError("Could not find 'train' split in JSON to build class map.")
    
    class_names = set()
    for dataset_name, class_dict in train_data.items():
        for class_id in class_dict.keys():
            class_names.add(f"{dataset_name}_{class_id}")
    
    class_to_idx = {name: i for i, name in enumerate(sorted(list(class_names)))}
    num_classes = len(class_to_idx)
    print(f"Loaded {num_classes} classes.")

    ssn_backbone = HybridSSN()
    gnn_backbone = StructuralGNN_V2(node_feature_dim=8, edge_feature_dim=2, embedding_dim=1024)
    model = TrainableSymmetricCrossAttentionFusionModel(
        ssn_model=ssn_backbone, gnn_model=gnn_backbone, num_classes=num_classes
    )
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    print("Loading test dataset...")
    visual_dataset = InferenceJsonDataset(args.json_path_v, args.dataset_names, 'test', class_to_idx=class_to_idx)
    structural_dataset = CharacterGraphDataset(args.json_path_s, args.dataset_names, 'test', PROJECT_ROOT, class_to_idx=class_to_idx)
    test_dataset = DualBranchTestDataset(visual_dataset, structural_dataset)
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True,
        collate_fn=collate_fn_dual_branch
    )

    print("Extracting embeddings from the model...")
    all_embeddings = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Extracting"):
            if batch[0] is None: continue
            
            images, graphs, labels = batch
            images = images.to(device)
            graphs = graphs.to(device)
            
            embeddings = model(images, graphs, return_embedding=True)
            
            all_embeddings.append(embeddings.cpu())
            all_labels.extend([visual_dataset.idx_to_class[l.item()] for l in labels])

    if not all_embeddings:
        print("Error: No embeddings were extracted. Exiting.")
        return

    embeddings_tensor = torch.cat(all_embeddings, dim=0)
    print(f"Extracted {embeddings_tensor.shape[0]} embeddings of dimension {embeddings_tensor.shape[1]}.")

    print("Performing t-SNE to reduce dimensions to 3D for visualization...")
    tsne = TSNE(n_components=3, perplexity=args.perplexity, max_iter=1000, random_state=42, n_jobs=-1)
    embeddings_3d = tsne.fit_transform(embeddings_tensor.numpy())
    print("t-SNE complete.")

    print("Training a PCA model for real-time query projection...")
    pca = PCA(n_components=3)
    pca.fit(embeddings_tensor.numpy())
    
    pca_model_path = Path(args.output_dir) / "pca_model.pkl"
    joblib.dump(pca, pca_model_path)
    print(f"Saved trained PCA model to: {pca_model_path}")

    output_data = []
    for i in range(embeddings_3d.shape[0]):
        output_data.append({
            "x": float(embeddings_3d[i, 0]),
            "y": float(embeddings_3d[i, 1]),
            "z": float(embeddings_3d[i, 2]),
            "label": all_labels[i],
            "type": "gallery"
        })

    output_path = Path(args.output_dir) / "embeddings.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(output_data, f)
    
    print(f"\nSuccess! Saved 3D t-SNE embedding data to:\n{output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate 3D embeddings for visualization using t-SNE.")
    parser.add_argument('--model_path', type=Path, required=True, help='Path to the trained fusion model .pth file.')
    parser.add_argument('--json_path_v', type=Path, required=True, help='Path to the main JSON file for datasets.')
    parser.add_argument('--json_path_s', type=Path, required=True, help='Path to the main JSON file for datasets.')
    parser.add_argument('--dataset_names', type=str, nargs='+', default=['jgw_hust_obc_deciphered', 'cuneiform_cdli'], help='List of dataset names to use.')
    parser.add_argument('--output_dir', type=Path, default=PROJECT_ROOT / "code/demo/app/static/data", help='Directory to save the output JSON file.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for processing.')
    parser.add_argument('--perplexity', type=int, default=30, help='Perplexity for t-SNE. Typical values are between 5 and 50.')
    
    args = parser.parse_args()
    generate_embeddings(args)