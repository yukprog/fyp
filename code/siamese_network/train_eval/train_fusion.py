import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm
import numpy as np
import random
from itertools import chain
import json
from code.siamese_network.modeling.model import (
    HybridSSN, StructuralGNN_V2, TrainableFusionModel, TrainableAttentionFusionModel, 
    TrainableCrossAttentionFusionModel, TrainableSymmetricCrossAttentionFusionModel, 
    LabelSmoothingCrossEntropy
)
from code.siamese_network.data_handling.dataset import (
    InferenceJsonDataset, CharacterGraphDataset, DualBranchTestDataset
)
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

class EarlyStopping:
    """
    Implements early stopping to halt training when validation loss ceases to improve.

    Args:
        patience (int): Number of epochs to wait for improvement before stopping.
        verbose (bool): If True, prints a message for each validation loss improvement.
        delta (float): Minimum change in the monitored quantity to qualify as an improvement.
        path (str): Path for the checkpoint to be saved to.
        trace_func (function): Function to use for printing messages.
    """
    def __init__(self, patience=5, verbose=False, delta=0, path='checkpoint.pth', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decreases.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

def collate_paired_data(batch):
    """
    Custom collate function for the `DualBranchTestDataset`.

    It filters out `None` samples and collates the images, graphs, and labels
    into their respective batch types (torch.Tensor for images/labels,
    torch_geometric.data.Batch for graphs).

    Args:
        batch (list): A list of (image, graph, label) tuples.

    Returns:
        tuple: A tuple of (images_batch, graphs_batch, labels_batch).
    """
    batch = [b for b in batch if b is not None]
    if not batch: return None, None, None
    
    images, graphs, labels = zip(*batch)
    images = torch.stack(images)
    graphs = Batch.from_data_list(graphs)
    labels = torch.stack(labels)
    return images, graphs, labels

def train_one_epoch(model, loader, loss_fn, optimizer, device, fusion_mode, fine_tune_enabled, current_epoch):
    """
    Performs a single training epoch for the fusion model.

    Args:
        model (nn.Module): The fusion model.
        loader (DataLoader): The training data loader.
        loss_fn (nn.Module): The loss function.
        optimizer (optim.Optimizer): The optimizer.
        device (torch.device): The device to train on.
        fusion_mode (str): The type of fusion being used ('attention', 'simple', etc.).
        fine_tune_enabled (bool): Whether backbone heads are being fine-tuned.
        current_epoch (int): The current epoch number for logging.

    Returns:
        tuple: Average loss, average accuracy, and average attention weights (if applicable).
    """
    model.train()
    if fine_tune_enabled:
        model.ssn_backbone.fusion_head.train()
        model.gnn_backbone.representation_head.train()

    total_loss, total_correct, total_samples = 0, 0, 0
    all_attention_weights = []
    
    pbar = tqdm(loader, desc=f"Training (Epoch {current_epoch})", leave=False)
    for batch_data in pbar:
        if batch_data[0] is None: continue
        images, graphs, labels = batch_data
        images, graphs, labels = images.to(device), graphs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images, graphs)
        
        if fusion_mode in ['attention', 'cross-attention', 'symmetric-cross-attention']:
            logits, attention_weights = outputs
            if fusion_mode == 'attention' and len(all_attention_weights) < 1000:
                all_attention_weights.append(attention_weights.detach().cpu())
        else:
            logits = outputs

        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * labels.size(0)
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        
        pbar.set_postfix(loss=f"{(total_loss / total_samples):.4f}", acc=f"{(100 * total_correct / total_samples):.2f}%")
        
    avg_loss = total_loss / total_samples if total_samples > 0 else 0
    avg_acc = (100 * total_correct / total_samples) if total_samples > 0 else 0
    avg_attention = torch.cat(all_attention_weights).mean(dim=0) if fusion_mode == 'attention' and all_attention_weights else None
    
    return avg_loss, avg_acc, avg_attention

@torch.no_grad()
def validate_one_epoch(model, loader, loss_fn, device, fusion_mode, current_epoch):
    """
    Performs a single validation epoch for the fusion model.

    Args:
        model (nn.Module): The fusion model.
        loader (DataLoader): The validation data loader.
        loss_fn (nn.Module): The loss function.
        device (torch.device): The device to run validation on.
        fusion_mode (str): The type of fusion being used.
        current_epoch (int): The current epoch number for logging.

    Returns:
        tuple: Average validation loss and average validation accuracy.
    """
    model.eval()
    total_loss, total_correct, total_samples = 0, 0, 0

    pbar = tqdm(loader, desc=f"Validating (Epoch {current_epoch})", leave=False)
    for batch_data in pbar:
        if batch_data[0] is None: continue
        images, graphs, labels = batch_data
        images, graphs, labels = images.to(device), graphs.to(device), labels.to(device)
        
        outputs = model(images, graphs)
        logits = outputs[0] if fusion_mode in ['attention', 'cross-attention', 'symmetric-cross-attention'] else outputs

        loss = loss_fn(logits, labels)
        total_loss += loss.item() * labels.size(0)
        
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        
        pbar.set_postfix(val_acc=f"{(100 * total_correct / total_samples):.2f}%")

    avg_loss = total_loss / total_samples if total_samples > 0 else 0
    avg_acc = (100 * total_correct / total_samples) if total_samples > 0 else 0
    return avg_loss, avg_acc

def main(args):
    """
    Main function to run the fusion model training and validation process.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("\n--- Loading Pre-trained Backbones ---")
    ssn_model = HybridSSN() 
    ssn_model.load_state_dict(torch.load(args.ssn_model_path, map_location='cpu'))
    gnn_model = StructuralGNN_V2(node_feature_dim=args.node_feature_dim, edge_feature_dim=args.edge_feature_dim, embedding_dim=1024)
    gnn_model.load_state_dict(torch.load(args.gnn_model_path, map_location='cpu'))

    print("\n--- Loading and Aligning Datasets ---")
    base_train_dataset = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='train')
    class_to_idx = base_train_dataset.class_to_idx
    num_classes = len(class_to_idx)
    print(f"Found {num_classes} classes in the training set.")
    
    train_visual_data = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='train', class_to_idx=class_to_idx, use_transforms=args.use_img_aug)
    train_structural_data = CharacterGraphDataset(json_path=args.structural_json_path, dataset_names=args.dataset_names, split='train', project_root=project_root, class_to_idx=class_to_idx, use_augmentation=args.use_graph_aug)
    train_dataset = DualBranchTestDataset(train_visual_data, train_structural_data)
    
    val_visual_data = InferenceJsonDataset(json_path=args.visual_json_path, dataset_name=args.dataset_names, split='val', class_to_idx=class_to_idx, use_transforms=False)
    val_structural_data = CharacterGraphDataset(json_path=args.structural_json_path, dataset_names=args.dataset_names, split='val', project_root=project_root, class_to_idx=class_to_idx, use_augmentation=False)
    val_dataset = DualBranchTestDataset(val_visual_data, val_structural_data)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=collate_paired_data, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_paired_data, pin_memory=True)
    
    if args.fusion_mode == 'attention':
        print("\n--- Initializing GATED ATTENTION Fusion Model ---")
        fusion_model = TrainableAttentionFusionModel(ssn_model, gnn_model, num_classes).to(device)
    elif args.fusion_mode == 'cross-attention':
        print("\n--- Initializing CROSS-ATTENTION Fusion Model ---")
        fusion_model = TrainableCrossAttentionFusionModel(ssn_model, gnn_model, num_classes).to(device)
    elif args.fusion_mode == 'symmetric-cross-attention':
        print("\n--- Initializing SYMMETRIC CROSS-ATTENTION Fusion Model ---")
        fusion_model = TrainableSymmetricCrossAttentionFusionModel(ssn_model, gnn_model, num_classes).to(device)
    else:
        print("\n--- Initializing SIMPLE Fusion Model (Concatenation) ---")
        fusion_model = TrainableFusionModel(ssn_model, gnn_model, num_classes).to(device)
    
    print("\n--- Setting up Fine-Tuning ---")
    if args.fine_tune:
        print("Unfreezing backbone representation heads for fine-tuning.")
        for param in fusion_model.ssn_backbone.fusion_head.parameters():
            param.requires_grad = True
        for param in fusion_model.gnn_backbone.representation_head.parameters():
            param.requires_grad = True
    else:
        print("Backbone representation heads will remain FROZEN.")

    loss_fn = LabelSmoothingCrossEntropy(smoothing=0.1)
    print(f"Using Label Smoothing Cross Entropy with smoothing=0.1")

    fusion_head_lr = args.lr
    ssn_backbone_lr = args.ssn_backbone_lr if args.fine_tune else 0
    gnn_backbone_lr = args.gnn_backbone_lr if args.fine_tune else 0

    trainable_params = []
    if args.fusion_mode == 'simple':
        trainable_params.append({'params': fusion_model.fusion_classifier.parameters(), 'lr': fusion_head_lr, 'name': 'FusionHead'})
    elif args.fusion_mode == 'attention':
        trainable_params.append({'params': chain(fusion_model.attention_network.parameters(), fusion_model.fusion_classifier.parameters()), 'lr': fusion_head_lr, 'name': 'FusionHead'})
    elif args.fusion_mode == 'cross-attention':
        trainable_params.append({'params': chain(fusion_model.ssn_proj.parameters(), fusion_model.gnn_proj.parameters(), fusion_model.cross_attention.parameters(), fusion_model.norm1.parameters(), fusion_model.norm2.parameters(), fusion_model.ffn.parameters(), fusion_model.fusion_classifier.parameters()), 'lr': fusion_head_lr, 'name': 'FusionHead'})
    elif args.fusion_mode == 'symmetric-cross-attention':
        trainable_params.append({'params': chain(
            fusion_model.ssn_proj.parameters(), fusion_model.gnn_proj.parameters(),
            fusion_model.ssn_queries_gnn_attention.parameters(), fusion_model.gnn_queries_ssn_attention.parameters(),
            fusion_model.norm_s1.parameters(), fusion_model.norm_s2.parameters(), fusion_model.ffn_s.parameters(),
            fusion_model.norm_g1.parameters(), fusion_model.norm_g2.parameters(), fusion_model.ffn_g.parameters(),
            fusion_model.fusion_classifier.parameters()
        ), 'lr': fusion_head_lr, 'name': 'FusionHead'})

    if args.fine_tune:
        trainable_params.append({'params': fusion_model.ssn_backbone.fusion_head.parameters(), 'lr': ssn_backbone_lr, 'name': 'SSN_Backbone_Head'})
        trainable_params.append({'params': fusion_model.gnn_backbone.representation_head.parameters(), 'lr': gnn_backbone_lr, 'name': 'GNN_Backbone_Head'})

    optimizer = optim.AdamW(trainable_params, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-6)

    best_val_acc = -1.0
    
    save_dir = project_root / "models" / f"fusion_model_{args.fusion_mode}"
    save_dir.mkdir(parents=True, exist_ok=True)
    model_filename = f"best_model_{args.run_name}.pth"
    best_model_path = save_dir / model_filename
    
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, path=best_model_path)

    print(f"\n--- Starting Training: {args.run_name} ({args.fusion_mode} fusion) for {args.epochs} epochs ---")
    print(f"Early stopping is active with patience={args.patience}")
    print(f"Models will be saved to: {best_model_path}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, avg_attention = train_one_epoch(fusion_model, train_loader, loss_fn, optimizer, device, args.fusion_mode, args.fine_tune, epoch)
        
        val_loss, val_acc = validate_one_epoch(fusion_model, val_loader, loss_fn, device, args.fusion_mode, epoch)
        
        scheduler.step()
        
        head_lr = optimizer.param_groups[0]['lr']
        ssn_lr_str = f", SSN_LR: {optimizer.param_groups[1]['lr']:.1e}" if args.fine_tune else ""
        gnn_lr_str = f", GNN_LR: {optimizer.param_groups[2]['lr']:.1e}" if args.fine_tune else ""
        log_msg = f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% | Head_LR: {head_lr:.1e}{ssn_lr_str}{gnn_lr_str}"
        
        if avg_attention is not None:
            log_msg += f" | Avg Gate (SSN/GNN): {avg_attention[0]:.2f}/{avg_attention[1]:.2f}"
        print(log_msg)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"  -> New best validation accuracy: {best_val_acc:.2f}%")
        
        early_stopping(val_loss, fusion_model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    print(f"\nTraining Complete! Best Validation Accuracy for this run: {best_val_acc:.2f}%")
    print(f"Best model (based on validation loss) saved to: {best_model_path}")
    fusion_model.load_state_dict(torch.load(best_model_path))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a fusion head on top of pre-trained SSN and GNN models.")
    parser.add_argument('--run_name', type=str, required=True, help="A unique name for this training run to avoid overwriting models.")
    parser.add_argument('--ssn_model_path', type=str, required=True)
    parser.add_argument('--gnn_model_path', type=str, required=True)
    parser.add_argument('--visual_json_path', type=str, required=True)
    parser.add_argument('--structural_json_path', type=str, required=True)
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True)
    parser.add_argument('--node_feature_dim', type=int, default=8)
    parser.add_argument('--edge_feature_dim', type=int, default=2)
    parser.add_argument('--fusion_mode', type=str, default='attention', choices=['simple', 'attention', 'cross-attention', 'symmetric-cross-attention'])
    parser.add_argument('--fine_tune', action='store_true', help="If set, unfreezes and trains the final layers of the backbones.")
    parser.add_argument('--use_img_aug', action='store_true', help="If set, applies data augmentation to images during fusion training.")
    parser.add_argument('--use_graph_aug', action='store_true', help="If set, applies data augmentation to graphs during fusion training.")
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=96)
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning rate for the main fusion head.")
    parser.add_argument('--ssn_backbone_lr', type=float, default=1e-6, help="Learning rate for fine-tuning the SSN backbone head.")
    parser.add_argument('--gnn_backbone_lr', type=float, default=5e-6, help="Learning rate for fine-tuning the GNN backbone head.")
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=15, help="Patience for early stopping.")

    args = parser.parse_args()
    main(args)