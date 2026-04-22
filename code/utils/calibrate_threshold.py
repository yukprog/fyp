import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import argparse
from tqdm import tqdm
import numpy as np
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.data import Batch
from code.siamese_network.modeling.model import (
    HybridSSN, 
    StructuralGNN_V2, 
    TrainableSymmetricCrossAttentionFusionModel
)
from code.siamese_network.data_handling.dataset import InferenceJsonDataset, CharacterGraphDataset, DualBranchTestDataset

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

def collate_dual_branch_test(batch):
    """
    A robust collate function for the `DualBranchTestDataset`.

    It filters out `None` values and properly batches tuples of (image, graph, label).

    Args:
        batch (list): A list of (image, graph, label) tuples.

    Returns:
        tuple or None: A tuple of (batched_images, batched_graphs, batched_labels),
                       or (None, None, None) if the batch is empty after filtering.
    """
    valid_batch = [b for b in batch if b is not None and all(x is not None for x in b)]
    if not valid_batch:
        return None, None, None
    image_list, graph_list, label_list = zip(*valid_batch)
    image_batch = torch.stack(image_list)
    label_batch = torch.tensor(label_list, dtype=torch.long)
    graph_batch = Batch.from_data_list(graph_list)
    return image_batch, graph_batch, label_batch

@torch.no_grad()
def extract_features(model, batch, device, fusion_mode):
    """
    Extracts the intermediate feature vector from a fusion model, before the final classifier.

    Args:
        model (nn.Module): The trained fusion model.
        batch: The data batch from the DataLoader.
        device (torch.device): The device to run on.
        fusion_mode (str): The fusion mechanism used by the model.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple of (features, labels).
    """
    images, graphs, labels = batch
    images, graphs = images.to(device), graphs.to(device)
    
    ssn_features = model.ssn_backbone.forward_one(images, mode='representation')
    gnn_features = model.gnn_backbone(graphs, mode='representation')
    
    if fusion_mode == 'simple':
        features = torch.cat([ssn_features, gnn_features], dim=1)
    elif fusion_mode == 'attention':
        features_for_attention = torch.cat([ssn_features, gnn_features], dim=1)
        attention_scores = model.attention_network(features_for_attention)
        attention_weights = F.softmax(attention_scores, dim=1)
        w_ssn, w_gnn = attention_weights[:, 0].unsqueeze(1), attention_weights[:, 1].unsqueeze(1)
        features = torch.cat([w_ssn * ssn_features, w_gnn * gnn_features], dim=1)
    elif fusion_mode == 'cross-attention':
        ssn_proj = model.ssn_proj(ssn_features).unsqueeze(1)
        gnn_proj = model.gnn_proj(gnn_features).unsqueeze(1)
        attn_output, _ = model.cross_attention(query=ssn_proj, key=gnn_proj, value=gnn_proj)
        x = model.norm1(ssn_proj + attn_output)
        contextual_gnn_features = model.norm2(x + model.ffn(x)).squeeze(1)
        features = torch.cat([ssn_features, contextual_gnn_features], dim=1)
    elif fusion_mode == 'symmetric-cross-attention':
        ssn_proj, gnn_proj = model.ssn_proj(ssn_features).unsqueeze(1), model.gnn_proj(gnn_features).unsqueeze(1)
        attn_output_g, _ = model.ssn_queries_gnn_attention(query=ssn_proj, key=gnn_proj, value=gnn_proj)
        x_g = model.norm_s1(ssn_proj + attn_output_g)
        contextual_gnn_features = model.norm_s2(x_g + model.ffn_s(x_g)).squeeze(1)
        attn_output_s, _ = model.gnn_queries_ssn_attention(query=gnn_proj, key=ssn_proj, value=ssn_proj)
        x_s = model.norm_g1(gnn_proj + attn_output_s)
        contextual_ssn_features = model.norm_g2(x_s + model.ffn_g(x_s)).squeeze(1)
        features = torch.cat([contextual_ssn_features, contextual_gnn_features], dim=1)
    else:
        raise ValueError(f"Unknown fusion mode: {fusion_mode}")
        
    return features, labels.to(device)

def main(args):
    """
    Calibrates an optimal rejection threshold for open-set recognition.

    This script uses the validation set, which contains both known and unknown classes.
    It builds a feature gallery from the known training samples. Then, for each
    validation sample, it finds the maximum similarity score against the gallery.
    Finally, it iterates through possible threshold values to find the one that
    best separates known from unknown samples, maximizing the binary classification
    accuracy.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\n--- Loading 'train' dataset to determine class count ---")
    visual_train_dataset = InferenceJsonDataset(
        json_path=args.json_path_visual, 
        dataset_name=args.dataset_names, 
        split='train'
    )
    num_classes = len(visual_train_dataset.class_to_idx)
    print(f"Found {num_classes} known classes in the training split.")

    print("\n--- Initializing End-to-End Fusion Model Architecture ---")
    
    ssn_model = HybridSSN()
    gnn_model = StructuralGNN_V2(
        node_feature_dim=args.node_feature_dim,
        edge_feature_dim=args.edge_feature_dim,
        embedding_dim=args.embedding_dim
    )
    
    model = TrainableSymmetricCrossAttentionFusionModel(
        ssn_model=ssn_model,
        gnn_model=gnn_model,
        num_classes=num_classes
    ).to(device)

    print(f"Loading trained weights from: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print("Fusion model loaded successfully.")

    print("\n--- Building feature gallery from 'train' split (k-NN style) ---")
    structural_train_dataset = CharacterGraphDataset(json_path=args.json_path_structural, dataset_names=args.dataset_names, split='train', project_root=project_root, use_augmentation=False, class_to_idx=visual_train_dataset.class_to_idx)
    combined_train_dataset = DualBranchTestDataset(visual_train_dataset, structural_train_dataset)
    train_loader = TorchDataLoader(combined_train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_dual_branch_test, pin_memory=True)

    gallery_features = []
    for batch in tqdm(train_loader, desc="Extracting gallery features"):
        if batch[0] is None: continue
        features, _ = extract_features(model, batch, device, args.fusion_mode)
        gallery_features.append(features.cpu())
    
    gallery_features = F.normalize(torch.cat(gallery_features, dim=0), p=2, dim=1)
    print(f"Feature gallery built with {len(gallery_features)} samples.")

    print("\n--- Loading 'val' split for calibration ---")
    visual_val_dataset = InferenceJsonDataset(json_path=args.json_path_visual, dataset_name=args.dataset_names, split='val', class_to_idx=visual_train_dataset.class_to_idx)
    structural_val_dataset = CharacterGraphDataset(json_path=args.json_path_structural, dataset_names=args.dataset_names, split='val', project_root=project_root, class_to_idx=visual_train_dataset.class_to_idx)
    combined_val_dataset = DualBranchTestDataset(visual_val_dataset, structural_val_dataset)
    val_loader = TorchDataLoader(combined_val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_dual_branch_test, pin_memory=True)

    print("\n--- Getting max similarity scores from the validation set ---")
    all_max_scores = []
    is_known_labels = []
    
    gallery_features = gallery_features.to(device)
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Calibrating"):
            if batch[0] is None: continue
            
            query_features, label_batch = extract_features(model, batch, device, args.fusion_mode)
            query_features = F.normalize(query_features, p=2, dim=1)
            
            cos_sim = F.linear(query_features, gallery_features)
            
            max_scores, _ = torch.max(cos_sim, dim=1)
            
            all_max_scores.extend(max_scores.cpu().numpy())
            
            for label_idx in label_batch.cpu().numpy():
                is_known_labels.append(1 if label_idx != -1 else 0)

    print("\n--- Finding optimal rejection threshold ---")
    best_accuracy = 0.0
    best_threshold = 0.0
    
    all_max_scores = np.array(all_max_scores)
    is_known_labels = np.array(is_known_labels)

    if len(all_max_scores) == 0:
        sys.exit("Error: No scores were generated. Check data loading and paths.")
        
    num_known = np.sum(is_known_labels)
    num_unknown = len(is_known_labels) - num_known
    print(f"Calibrating on {num_known} known samples and {num_unknown} unknown samples.")
    
    if num_unknown == 0:
        print("\nWARNING: Your validation set contains NO unknown classes. Calibration is not possible.")

    for threshold in np.arange(0.0, 1.005, 0.005):
        predictions = (all_max_scores >= threshold).astype(int)
        accuracy = np.mean(predictions == is_known_labels)
        
        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    print("\n" + "="*50)
    print("--- Calibration Complete ---")
    print(f"Optimal Rejection Threshold (based on max similarity): {best_threshold:.4f}")
    print(f"Known/Unknown Classification Accuracy at this threshold: {best_accuracy:.4f}")
    print("="*50)
    print("\nUse this threshold in your inference script for open-set rejection.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Calibrate the open-set rejection threshold for a unified fusion model.")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained end-to-end fusion model (.pth).')
    parser.add_argument('--json_path_visual', type=str, required=True, help='Path to the data split JSON file.')
    parser.add_argument('--json_path_structural', type=str, required=True, help='Path to the graph split JSON file.')
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, help='Names of the datasets to use.')
    parser.add_argument('--node_feature_dim', type=int, default=8, help='GNN part: Dimension of node features.')
    parser.add_argument('--edge_feature_dim', type=int, default=2, help='GNN part: Dimension of edge features.')
    parser.add_argument('--embedding_dim', type=int, default=1024, help='Embedding dimension for GNN backbone.')
    parser.add_argument('--fusion_mode', type=str, default='symmetric-cross-attention', choices=['simple', 'attention', 'cross-attention', 'symmetric-cross-attention'], help="Fusion mechanism to use for feature extraction.")
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for processing.')
    
    args = parser.parse_args()
    main(args)