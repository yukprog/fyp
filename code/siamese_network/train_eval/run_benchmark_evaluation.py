import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm
import numpy as np
from collections import defaultdict
from sklearn.metrics import classification_report, accuracy_score
from code.siamese_network.modeling.model import (
    HybridSSN, StructuralGNN_V2, TrainableFusionModel, TrainableAttentionFusionModel,
    TrainableCrossAttentionFusionModel, TrainableSymmetricCrossAttentionFusionModel
)
from code.siamese_network.data_handling.dataset import InferenceJsonDataset, CharacterGraphDataset, DualBranchTestDataset
from code.siamese_network.train_eval.train_fusion import collate_paired_data
from torch_geometric.data import Batch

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

def load_model(args, num_classes, device):
    """
    Initializes and loads the specified model architecture and its trained weights.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
        num_classes (int): The number of classes the model was trained on.
        device (torch.device): The device to load the model onto.

    Returns:
        nn.Module: The loaded and initialized model.
    """
    model_type = args.model_type
    
    if model_type == 'hybrid_ssn':
        print("Initializing HybridSSN model...")
        model = HybridSSN()
    elif model_type == 'gnn':
        print("Initializing StructuralGNN_V2 model...")
        model = StructuralGNN_V2(
            node_feature_dim=args.node_feature_dim,
            edge_feature_dim=args.edge_feature_dim,
            embedding_dim=args.embedding_dim
        )
    elif model_type == 'fusion':
        print("Initializing base models for fusion...")
        ssn_model = HybridSSN()
        gnn_model = StructuralGNN_V2(
            node_feature_dim=args.node_feature_dim,
            edge_feature_dim=args.edge_feature_dim,
            embedding_dim=args.embedding_dim
        )
        
        if args.fusion_mode == 'attention':
            print("Initializing GATED ATTENTION Fusion Model...")
            model = TrainableAttentionFusionModel(ssn_model, gnn_model, num_classes)
        elif args.fusion_mode == 'cross-attention':
            print("Initializing CROSS-ATTENTION Fusion Model...")
            model = TrainableCrossAttentionFusionModel(ssn_model, gnn_model, num_classes)
        elif args.fusion_mode == 'symmetric-cross-attention':
            print("Initializing SYMMETRIC CROSS-ATTENTION Fusion Model...")
            model = TrainableSymmetricCrossAttentionFusionModel(ssn_model, gnn_model, num_classes)
        else:
            print("Initializing SIMPLE Fusion Model...")
            model = TrainableFusionModel(ssn_model, gnn_model, num_classes)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print(f"Loading model weights from: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def get_dataloaders(args, class_to_idx):
    """
    Initializes and returns the appropriate training and test dataloaders
    based on the specified model type.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
        class_to_idx (dict): The class-to-index mapping to be used by the datasets.

    Returns:
        tuple[DataLoader, DataLoader]: A tuple containing the train and test dataloaders.
    """
    model_type = args.model_type
    num_workers = 4 if sys.platform != "win32" else 0
    
    if model_type == 'hybrid_ssn':
        train_dataset = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='train', class_to_idx=class_to_idx, use_transforms=False)
        test_dataset = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='test', class_to_idx=class_to_idx, use_transforms=False)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    elif model_type == 'gnn':
        train_dataset = CharacterGraphDataset(json_path=args.structural_json_path, dataset_names=args.dataset_names, split='train', project_root=project_root, class_to_idx=class_to_idx, use_augmentation=False)
        test_dataset = CharacterGraphDataset(json_path=args.structural_json_path, dataset_names=args.dataset_names, split='test', project_root=project_root, class_to_idx=class_to_idx, use_augmentation=False)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=Batch.from_data_list)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=Batch.from_data_list)
    elif model_type == 'fusion':
        train_visual = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='train', class_to_idx=class_to_idx, use_transforms=False)
        train_structural = CharacterGraphDataset(json_path=args.structural_json_path, dataset_names=args.dataset_names, split='train', project_root=project_root, class_to_idx=class_to_idx, use_augmentation=False)
        train_dataset = DualBranchTestDataset(train_visual, train_structural)

        test_visual = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='test', class_to_idx=class_to_idx, use_transforms=False)
        test_structural = CharacterGraphDataset(json_path=args.structural_json_path, dataset_names=args.dataset_names, split='test', project_root=project_root, class_to_idx=class_to_idx, use_augmentation=False)
        test_dataset = DualBranchTestDataset(test_visual, test_structural)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_paired_data, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_paired_data, pin_memory=True)
    else:
        raise ValueError(f"Unknown model_type for data loading: {model_type}")
        
    return train_loader, test_loader

@torch.no_grad()
def extract_features(model, batch, model_type, device, fusion_mode=None):
    """
    Extracts feature representations from a given model and data batch.

    This function handles different model types and fusion mechanisms to extract
    the appropriate feature vector (typically the input to the final classifier).

    Args:
        model (nn.Module): The model to use for feature extraction.
        batch: The data batch from the DataLoader.
        model_type (str): The type of model ('hybrid_ssn', 'gnn', 'fusion').
        device (torch.device): The device to run on.
        fusion_mode (str, optional): The fusion mechanism if `model_type` is 'fusion'.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple of (features, labels).
    """
    if model_type == 'hybrid_ssn':
        images, _, labels, _ = batch
        images = images.to(device)
        features = model.forward_one(images, mode='representation')
        return features, labels.to(device)
        
    elif model_type == 'gnn':
        graphs = batch.to(device)
        labels = graphs.y
        features = model(graphs, mode='representation')
        return features, labels

    elif model_type == 'fusion':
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
            w_ssn = attention_weights[:, 0].unsqueeze(1)
            w_gnn = attention_weights[:, 1].unsqueeze(1)
            features = torch.cat([w_ssn * ssn_features, w_gnn * gnn_features], dim=1)
        elif fusion_mode == 'cross-attention':
            ssn_proj_features = model.ssn_proj(ssn_features)
            gnn_proj_features = model.gnn_proj(gnn_features)
            ssn_q, gnn_kv = ssn_proj_features.unsqueeze(1), gnn_proj_features.unsqueeze(1)
            attn_output, _ = model.cross_attention(query=ssn_q, key=gnn_kv, value=gnn_kv)
            x = model.norm1(ssn_q + attn_output)
            ffn_output = model.ffn(x)
            contextual_gnn_features = model.norm2(x + ffn_output).squeeze(1)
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
    return None, None

@torch.no_grad()
def run_knn_classification(model, train_loader, test_loader, args, device, class_names):
    """
    Performs k-NN classification to evaluate the quality of the model's embeddings.

    It first extracts features for the entire training set to create a "gallery".
    Then, it classifies each test sample by finding its k-nearest neighbors in
    the gallery and taking a majority vote on their labels.

    Args:
        model (nn.Module): The model to evaluate.
        train_loader (DataLoader): DataLoader for the training set (gallery).
        test_loader (DataLoader): DataLoader for the test set (queries).
        args (argparse.Namespace): Parsed command-line arguments.
        device (torch.device): The device to run on.
        class_names (list[str]): A list of class names for the classification report.

    Returns:
        float: The overall k-NN accuracy.
    """
    model.eval()
    
    print("\n--- Building feature gallery from training set ---")
    gallery_features, gallery_labels = [], []
    for batch in tqdm(train_loader, desc="Extracting gallery features"):
        if batch is None or (isinstance(batch, list) and batch[0] is None): continue
        features, labels = extract_features(model, batch, args.model_type, device, args.fusion_mode)
        gallery_features.append(features.cpu())
        gallery_labels.append(labels.cpu())
    
    gallery_features = F.normalize(torch.cat(gallery_features, dim=0), p=2, dim=1)
    gallery_labels = torch.cat(gallery_labels, dim=0)
    print(f"Gallery built with {len(gallery_features)} samples.")

    print(f"\n--- Running k-NN Classification (k={args.k_neighbors}) on test set ---")
    all_preds, all_labels = [], []
    for batch in tqdm(test_loader, desc="Evaluating test set"):
        if batch is None or (isinstance(batch, list) and batch[0] is None): continue
        query_features, query_labels = extract_features(model, batch, args.model_type, device, args.fusion_mode)
        query_features = F.normalize(query_features, p=2, dim=1)

        cos_sim = F.linear(query_features, gallery_features.to(device))
        
        _, topk_indices = torch.topk(cos_sim, k=args.k_neighbors, dim=1, largest=True)
        
        topk_gallery_labels = gallery_labels[topk_indices.cpu()]
        
        predictions, _ = torch.mode(topk_gallery_labels, dim=1)
        
        all_preds.extend(predictions.numpy())
        all_labels.extend(query_labels.cpu().numpy())

    print("\n--- Unified k-NN Classification Results ---")
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Overall Test Accuracy (k={args.k_neighbors}): {accuracy * 100:.2f}%\n")
    
    present_labels = sorted(list(set(all_labels)))
    present_class_names = [class_names[i] for i in present_labels]

    report = classification_report(
        all_labels, 
        all_preds, 
        labels=present_labels,
        target_names=present_class_names, 
        zero_division=0,
        digits=3
    )
    print("Classification Report:")
    print(report)
    return accuracy

def main(args):
    """
    Main function to orchestrate the unified benchmark evaluation.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Starting Unified Benchmark Evaluation on Device: {device} ---")
    print(f"--- Model Type: {args.model_type.upper()} ---")

    print("\n--- Loading Class Mappings ---")
    base_train_dataset = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='train')
    class_to_idx = base_train_dataset.class_to_idx
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    num_classes = len(class_to_idx)
    class_names = [idx_to_class[i] for i in range(num_classes)]
    print(f"Found {num_classes} classes in the training set.")

    model = load_model(args, num_classes, device)
    
    train_loader, test_loader = get_dataloaders(args, class_to_idx)

    run_knn_classification(model, train_loader, test_loader, args, device, class_names)
    
    print("\n--- Evaluation Complete ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Unified benchmark evaluation for visual, GNN, and fusion models.")
    parser.add_argument('--model_type', type=str, required=True, choices=['hybrid_ssn', 'gnn', 'fusion'], help="The type of model to evaluate.")
    parser.add_argument('--model_path', type=str, required=True, help="Path to the trained model (.pth file).")
    parser.add_argument('--visual_json_path', type=str, required=True, help="Path to the visual data split JSON.")
    parser.add_argument('--structural_json_path', type=str, required=True, help="Path to the structural data split JSON.")
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True, help="Names of the datasets to include.")
    parser.add_argument('--node_feature_dim', type=int, default=8, help="Node feature dimension for GNN/Fusion.")
    parser.add_argument('--edge_feature_dim', type=int, default=2, help="Edge feature dimension for GNN/Fusion.")
    parser.add_argument('--embedding_dim', type=int, default=1024, help="Embedding dimension for GNN.")
    parser.add_argument('--fusion_mode', type=str, default='simple', choices=['simple', 'attention', 'cross-attention', 'symmetric-cross-attention'], help="Fusion mechanism (only for model_type='fusion').")
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--k_neighbors', type=int, default=5, help="Number of neighbors for k-NN classification.")
    
    args = parser.parse_args()
    main(args)