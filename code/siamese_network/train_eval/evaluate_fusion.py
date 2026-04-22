import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm
import numpy as np
import random
from collections import defaultdict
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, precision_recall_curve, auc
from sklearn.preprocessing import label_binarize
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

@torch.no_grad()
def get_features(model, image_data, graph_data, fusion_mode):
    """
    Extracts the intermediate feature vector from a fusion model, right before the final classifier.

    This function correctly handles different fusion mechanisms to return the
    concatenated feature vector that is fed into the classification head.

    Args:
        model: The trained fusion model.
        image_data (torch.Tensor): The batch of image data.
        graph_data: The batch of graph data.
        fusion_mode (str): The fusion mechanism used by the model.

    Returns:
        torch.Tensor: The extracted feature vector.
    """
    ssn_features = model.ssn_backbone.forward_one(image_data, mode='representation')
    gnn_features = model.gnn_backbone(graph_data, mode='representation')

    if fusion_mode == 'simple':
        return torch.cat([ssn_features, gnn_features], dim=1)

    elif fusion_mode == 'attention':
        features_for_attention = torch.cat([ssn_features, gnn_features], dim=1)
        attention_scores = model.attention_network(features_for_attention)
        attention_weights = F.softmax(attention_scores, dim=1)
        w_ssn = attention_weights[:, 0].unsqueeze(1)
        w_gnn = attention_weights[:, 1].unsqueeze(1)
        return torch.cat([w_ssn * ssn_features, w_gnn * gnn_features], dim=1)

    elif fusion_mode == 'cross-attention':
        ssn_proj_features = model.ssn_proj(ssn_features)
        gnn_proj_features = model.gnn_proj(gnn_features)
        ssn_q = ssn_proj_features.unsqueeze(1)
        gnn_kv = gnn_proj_features.unsqueeze(1)
        attn_output, _ = model.cross_attention(query=ssn_q, key=gnn_kv, value=gnn_kv)
        x = model.norm1(ssn_q + attn_output)
        ffn_output = model.ffn(x)
        contextual_gnn_features = model.norm2(x + ffn_output).squeeze(1)
        return torch.cat([ssn_features, contextual_gnn_features], dim=1)

    elif fusion_mode == 'symmetric-cross-attention':
        ssn_proj = model.ssn_proj(ssn_features).unsqueeze(1)
        gnn_proj = model.gnn_proj(gnn_features).unsqueeze(1)
        
        attn_output_g, _ = model.ssn_queries_gnn_attention(query=ssn_proj, key=gnn_proj, value=gnn_proj)
        x_g = model.norm_s1(ssn_proj + attn_output_g)
        ffn_output_g = model.ffn_s(x_g)
        contextual_gnn_features = model.norm_s2(x_g + ffn_output_g).squeeze(1)

        attn_output_s, _ = model.gnn_queries_ssn_attention(query=gnn_proj, key=ssn_proj, value=ssn_proj)
        x_s = model.norm_g1(gnn_proj + attn_output_s)
        ffn_output_s = model.ffn_g(x_s)
        contextual_ssn_features = model.norm_g2(x_s + ffn_output_s).squeeze(1)
        
        return torch.cat([contextual_ssn_features, contextual_gnn_features], dim=1)
    
    else:
        raise ValueError(f"Unknown fusion mode for feature extraction: {fusion_mode}")

@torch.no_grad()
def run_standard_evaluation(model, loader, device, fusion_mode, class_names):
    """
    Calculates and prints standard classification metrics (accuracy, precision, recall, F1-score).

    Args:
        model: The trained model to evaluate.
        loader (DataLoader): The data loader for the test set.
        device (torch.device): The device to run evaluation on.
        fusion_mode (str): The fusion mechanism used by the model.
        class_names (list[str]): A list of class names for the report.

    Returns:
        float: The overall test accuracy.
    """
    model.eval()
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Running Standard Evaluation on Test Set", leave=False)
    for batch_data in pbar:
        if batch_data[0] is None: continue
        images, graphs, labels = batch_data
        images, graphs, labels = images.to(device), graphs.to(device), labels.to(device)
        
        outputs = model(images, graphs)
        logits = outputs[0] if fusion_mode in ['attention', 'cross-attention', 'symmetric-cross-attention'] else outputs
        
        preds = torch.argmax(logits, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    print("\n--- Standard Evaluation Results ---")
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Overall Test Accuracy: {accuracy * 100:.2f}%\n")
    
    present_labels = sorted(list(set(all_labels)))
    present_class_names = [class_names[i] for i in present_labels if i < len(class_names)]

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

@torch.no_grad()
def run_advanced_metrics_evaluation(model, loader, device, fusion_mode, num_classes, num_bins=15):
    """
    Calculates macro-averaged AUC, AUPRC, and Expected Calibration Error (ECE).

    Args:
        model: The trained model to evaluate.
        loader (DataLoader): The data loader for the test set.
        device (torch.device): The device to run evaluation on.
        fusion_mode (str): The fusion mechanism used by the model.
        num_classes (int): The total number of classes.
        num_bins (int): The number of bins to use for ECE calculation.

    Returns:
        float: The calculated Expected Calibration Error.
    """
    model.eval()
    all_probs, all_labels = [], []

    pbar = tqdm(loader, desc="Calculating Advanced Metrics (AUC, AUPRC, ECE)", leave=False)
    for batch_data in pbar:
        if batch_data[0] is None: continue
        images, graphs, labels = batch_data
        images, graphs, labels = images.to(device), graphs.to(device), labels.to(device)
        
        outputs = model(images, graphs)
        logits = outputs[0] if fusion_mode in ['attention', 'cross-attention', 'symmetric-cross-attention'] else outputs
        
        probs = F.softmax(logits, dim=1)
        
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    labels_binarized = label_binarize(all_labels, classes=range(num_classes))

    print("\n--- Advanced Metrics Results ---")

    try:
        if labels_binarized.shape[1] == num_classes:
            auc_macro = roc_auc_score(labels_binarized, all_probs, multi_class='ovr', average='macro')
            print(f"Area Under ROC Curve (AUC, macro-avg): {auc_macro:.4f}")
        else:
            print("Warning: Could not compute AUC. The number of unique classes in the test set is less than expected.")
    except Exception as e:
        print(f"Could not compute AUC score. Reason: {e}")

    try:
        if labels_binarized.shape[1] == num_classes:
            all_pr_aucs = []
            for i in range(num_classes):
                if np.sum(labels_binarized[:, i]) > 0:
                    precision, recall, _ = precision_recall_curve(labels_binarized[:, i], all_probs[:, i])
                    pr_auc = auc(recall, precision)
                    all_pr_aucs.append(pr_auc)
            
            if all_pr_aucs:
                auprc_macro = np.mean(all_pr_aucs)
                print(f"Area Under PR Curve (AUPRC, macro-avg): {auprc_macro:.4f}")
            else:
                print("Warning: No positive samples found for any class to compute AUPRC.")
        else:
            print("Warning: Could not compute AUPRC. Class mismatch between labels and predictions.")
    except Exception as e:
        print(f"Could not compute AUPRC score. Reason: {e}")

    confidences, predictions = torch.max(torch.from_numpy(all_probs), 1)
    accuracies = predictions.eq(torch.from_numpy(all_labels))
    
    ece = 0.0
    bin_boundaries = torch.linspace(0, 1, num_bins + 1)
    
    for i in range(num_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i+1])
        prop_in_bin = in_bin.float().mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    print(f"Expected Calibration Error (ECE): {ece.item():.4f}")
    
    return ece.item()

@torch.no_grad()
def run_n_way_k_shot_evaluation(model, test_dataset, device, fusion_mode, n_way, k_shot, num_episodes=1000):
    """
    Performs N-way K-shot few-shot classification evaluation.

    In each episode, it samples N classes, creates K-shot support sets for each,
    builds prototypes, and classifies query samples from those N classes.

    Args:
        model: The trained model.
        test_dataset: The dataset to sample from.
        device (torch.device): The device to run on.
        fusion_mode (str): The fusion mechanism used by the model.
        n_way (int): The number of classes per episode.
        k_shot (int): The number of support samples per class.
        num_episodes (int): The number of episodes to average results over.

    Returns:
        float: The mean accuracy across all episodes.
    """
    model.eval()
    print(f"\n--- Running {n_way}-way {k_shot}-shot Evaluation ({num_episodes} episodes) ---")

    class_to_items = defaultdict(list)
    for i in range(len(test_dataset)):
        class_idx = test_dataset.aligned_items[i]['class_idx']
        if class_idx != -1:
            class_to_items[class_idx].append(i)

    valid_classes = [c for c, items in class_to_items.items() if len(items) >= k_shot + 1]
    if len(valid_classes) < n_way:
        print(f"Error: Not enough classes ({len(valid_classes)}) with >= {k_shot+1} samples to run {n_way}-way evaluation. Skipping.")
        return 0.0

    episode_accuracies = []

    pbar = tqdm(range(num_episodes), desc=f"{n_way}-way {k_shot}-shot", leave=False)
    for _ in pbar:
        episode_classes = random.sample(valid_classes, n_way)
        
        support_set_features = []
        support_set_labels = []
        query_set_items = []

        for i, class_idx in enumerate(episode_classes):
            samples_for_class = random.sample(class_to_items[class_idx], k_shot + 1)
            
            support_indices = samples_for_class[:k_shot]
            query_index = samples_for_class[k_shot]

            for s_idx in support_indices:
                img, graph, _ = test_dataset[s_idx]
                graph_batch = Batch.from_data_list([graph]).to(device)
                img = img.unsqueeze(0).to(device)
                
                features = get_features(model, img, graph_batch, fusion_mode)
                support_set_features.append(features.squeeze(0))
                support_set_labels.append(i)

            query_set_items.append((query_index, i))

        support_features_tensor = torch.stack(support_set_features)
        support_labels_tensor = torch.tensor(support_set_labels, device=device)
        
        prototypes = torch.stack([
            support_features_tensor[support_labels_tensor == i].mean(0) for i in range(n_way)
        ])
        prototypes = F.normalize(prototypes, p=2, dim=1)

        query_indices, query_relative_labels = zip(*query_set_items)
        query_batch = [test_dataset[q_idx] for q_idx in query_indices]
        
        q_images, q_graphs, _ = collate_paired_data(query_batch)
        if q_images is None: continue
        q_images, q_graphs = q_images.to(device), q_graphs.to(device)
        
        query_features = get_features(model, q_images, q_graphs, fusion_mode)
        query_features = F.normalize(query_features, p=2, dim=1)

        cos_sim = F.linear(query_features, prototypes)
        predictions = torch.argmax(cos_sim, dim=1).cpu().numpy()
        
        correct_predictions = (predictions == np.array(query_relative_labels)).sum()
        num_queries_in_episode = len(query_set_items)
        episode_acc = (correct_predictions / num_queries_in_episode) if num_queries_in_episode > 0 else 0.0
        episode_accuracies.append(episode_acc)

    if not episode_accuracies:
        print("Accuracy: 0.00% ± 0.00%")
        return 0.0

    mean_accuracy = np.mean(episode_accuracies)
    std_accuracy = np.std(episode_accuracies)

    print(f"Accuracy: {mean_accuracy * 100:.2f}% ± {std_accuracy * 100:.2f}%")
    return mean_accuracy

def main(args):
    """
    Main function to orchestrate the evaluation of a trained fusion model.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Starting Evaluation on Device: {device} ---")
    
    print("\n--- Loading Models ---")
    ssn_model = HybridSSN()
    gnn_model = StructuralGNN_V2(node_feature_dim=args.node_feature_dim, edge_feature_dim=args.edge_feature_dim, embedding_dim=1024)

    print("Loading training set to establish class mapping...")
    base_train_dataset = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='train')
    class_to_idx = base_train_dataset.class_to_idx
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    num_classes = len(class_to_idx)
    class_names = [idx_to_class[i] for i in range(num_classes) if i in idx_to_class]
    print(f"Found {num_classes} classes in the training set.")

    if args.fusion_mode == 'attention':
        print("Initializing GATED ATTENTION Fusion Model...")
        fusion_model = TrainableAttentionFusionModel(ssn_model, gnn_model, num_classes)
    elif args.fusion_mode == 'cross-attention':
        print("Initializing CROSS-ATTENTION Fusion Model...")
        fusion_model = TrainableCrossAttentionFusionModel(ssn_model, gnn_model, num_classes)
    elif args.fusion_mode == 'symmetric-cross-attention':
        print("Initializing SYMMETRIC CROSS-ATTENTION Fusion Model...")
        fusion_model = TrainableSymmetricCrossAttentionFusionModel(ssn_model, gnn_model, num_classes)
    else:
        print("Initializing SIMPLE Fusion Model...")
        fusion_model = TrainableFusionModel(ssn_model, gnn_model, num_classes)

    print(f"Loading trained fusion model weights from: {args.fusion_model_path}")
    fusion_model.load_state_dict(torch.load(args.fusion_model_path, map_location=device))
    fusion_model.to(device)
    fusion_model.eval()

    print("\n--- Loading and Aligning Test Dataset ---")
    test_visual_data = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='test', class_to_idx=class_to_idx, use_transforms=False)
    test_structural_data = CharacterGraphDataset(json_path=args.structural_json_path, dataset_names=args.dataset_names, split='test', project_root=project_root, class_to_idx=class_to_idx, use_augmentation=False)
    test_dataset = DualBranchTestDataset(test_visual_data, test_structural_data)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_paired_data, pin_memory=True)

    run_standard_evaluation(fusion_model, test_loader, device, args.fusion_mode, class_names)
    
    run_advanced_metrics_evaluation(fusion_model, test_loader, device, args.fusion_mode, num_classes)
    
    for k in [1, 5, 10]:
        run_n_way_k_shot_evaluation(fusion_model, test_dataset, device, args.fusion_mode, n_way=20, k_shot=k)
        
    print("\n--- Evaluation Complete ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a trained fusion model.")
    parser.add_argument('--fusion_model_path', type=str, required=True, help="Path to the trained fusion model (.pth file).")
    parser.add_argument('--visual_json_path', type=str, required=True)
    parser.add_argument('--structural_json_path', type=str, required=True)
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True)
    parser.add_argument('--node_feature_dim', type=int, default=8)
    parser.add_argument('--edge_feature_dim', type=int, default=2)
    parser.add_argument('--fusion_mode', type=str, default='attention', choices=['simple', 'attention', 'cross-attention', 'symmetric-cross-attention'], help="Must match the trained model's fusion mechanism.")
    parser.add_argument('--batch_size', type=int, default=128)
    
    args = parser.parse_args()
    main(args)