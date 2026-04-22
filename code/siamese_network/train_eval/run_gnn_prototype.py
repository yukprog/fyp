import sys
from pathlib import Path
import torch
import argparse
from tqdm import tqdm
import numpy as np
from torch_geometric.loader import DataLoader
from code.siamese_network.modeling.model import StructuralGNN, PrototypicalGNN
from code.siamese_network.data_handling.dataset import CharacterGraphDataset
from code.siamese_network.training.train_gnn import collate_multiview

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

def main(args):
    """
    Main function to evaluate a trained GNN encoder using a prototypical network approach.

    The script loads a trained GNN encoder, builds a gallery of class prototypes
    from the training set, and then evaluates the classification accuracy on the
    validation set by finding the nearest prototype for each query graph.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\n--- Loading Model and Data ---")
    encoder = StructuralGNN(
        node_feature_dim=args.node_feature_dim,
        edge_feature_dim=args.edge_feature_dim,
        embedding_dim=args.embedding_dim
    ).to(device)

    encoder_path = Path(args.encoder_path)
    if not encoder_path.exists():
        sys.exit(f"Error: Encoder path not found at {encoder_path}")

    print(f"Loading trained encoder weights from: {encoder_path}")
    encoder.load_state_dict(torch.load(encoder_path, map_location=device)['model_state_dict'])

    proto_model = PrototypicalGNN(trained_gnn_encoder=encoder).to(device)

    train_dataset = CharacterGraphDataset(
        json_path=args.json_path,
        dataset_names=args.dataset_names,
        split='train',
        project_root=project_root,
        use_augmentation=False
    )
    
    val_dataset = CharacterGraphDataset(
        json_path=args.json_path,
        dataset_names=args.dataset_names,
        split='val',
        project_root=project_root,
        class_to_idx=train_dataset.class_to_idx,
        use_augmentation=False
    )
    
    num_workers = 4 if sys.platform != "win32" else 0
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_multiview)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_multiview)

    proto_model.create_prototype_gallery(train_loader, device)

    print("\n--- Evaluating Prototypical Network on Validation Set ---")
    total_correct = 0
    total_samples = 0
    
    prototype_idx_to_pos = {proto_idx: i for i, proto_idx in enumerate(proto_model.prototype_class_indices)}

    with torch.no_grad():
        for batch_view1, _ in tqdm(val_loader, desc="Evaluating"):
            if batch_view1 is None:
                continue
            
            true_labels = batch_view1.y.cpu().numpy()
            
            scores, prototype_indices = proto_model(batch_view1)
            
            predicted_positions = torch.argmax(scores, dim=1).cpu().numpy()
            
            predicted_labels = [prototype_indices[pos] for pos in predicted_positions]

            for i in range(len(true_labels)):
                if predicted_labels[i] == true_labels[i]:
                    total_correct += 1
            total_samples += len(true_labels)

    accuracy = (total_correct / total_samples) * 100 if total_samples > 0 else 0
    print("\n" + "="*50)
    print(f"Final Prototypical Network Accuracy: {accuracy:.2f}%")
    print(f"({total_correct} correct out of {total_samples} validation samples)")
    print("="*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a trained GNN encoder as a Prototypical Network.")
    parser.add_argument('--encoder_path', type=str, required=True, help='Path to the saved SupCon GNN encoder state_dict (supcon_gnn_best.pth).')
    parser.add_argument('--json_path', type=str, required=True, help='Path to the graph split JSON file.')
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, help='Names of the datasets to use.')
    parser.add_argument('--node_feature_dim', type=int, default=8, help='Dimension of node features.')
    parser.add_argument('--edge_feature_dim', type=int, default=2, help='Dimension of edge features.')
    parser.add_argument('--embedding_dim', type=int, default=1024, help='Dimension of the projection head embedding.')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for evaluation.')
    
    args = parser.parse_args()
    main(args)