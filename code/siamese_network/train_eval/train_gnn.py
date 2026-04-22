import sys
from pathlib import Path
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch
import argparse
import os
from tqdm import tqdm
import torch.nn.functional as F
from itertools import repeat
import numpy as np
from code.siamese_network.modeling.model import StructuralGNN_V2, SupConLoss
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

class BalancedClassSampler(torch.utils.data.Sampler):
    """
    A custom sampler for creating batches for supervised contrastive learning.

    For each batch, it samples a fixed number of classes and then a fixed number
    of samples from each of those classes. This ensures that each batch contains
    multiple views (samples) of several classes, which is essential for SupConLoss.

    Args:
        dataset: The underlying dataset.
        num_classes_per_batch (int): The number of distinct classes to include in each batch.
        num_samples_per_class (int): The number of samples to draw from each selected class.
    """
    def __init__(self, dataset, num_classes_per_batch, num_samples_per_class):
        self.dataset = dataset
        self.num_classes_per_batch = num_classes_per_batch
        self.num_samples_per_class = num_samples_per_class
        self.batch_size = self.num_classes_per_batch * self.num_samples_per_class
        self.class_indices = dataset.files_by_class
        self.class_list = list(self.class_indices.keys())
        self.flat_graph_files = dataset.graph_files
        self.file_to_idx = {file_path: i for i, (file_path, class_name) in enumerate(self.flat_graph_files)}
        self.num_batches = len(self.dataset) // self.batch_size

    def __iter__(self):
        for _ in range(self.num_batches):
            batch_indices = []
            replace_flag = self.num_classes_per_batch > len(self.class_list)
            selected_classes = np.random.choice(self.class_list, self.num_classes_per_batch, replace=replace_flag)
            for class_idx in selected_classes:
                file_paths_for_class = self.class_indices.get(class_idx, [])
                if not file_paths_for_class:
                    continue
                sampled_paths = np.random.choice(file_paths_for_class, self.num_samples_per_class, replace=True)
                indices = [self.file_to_idx[path] for path in sampled_paths]
                batch_indices.extend(indices)
            random.shuffle(batch_indices)
            yield batch_indices

    def __len__(self):
        return self.num_batches

def collate_multiview(batch):
    """
    Custom collate function for multi-view (augmented) data.

    It assumes each item in the batch is a tuple of two augmented views of the
    same graph. It filters out `None` values and collates each view into a
    separate `torch_geometric.data.Batch` object.

    Args:
        batch (list): A list of (view1, view2) tuples.

    Returns:
        tuple: A tuple containing (batch_view1, batch_view2).
    """
    batch = list(filter(lambda x: x is not None and x[0] is not None and x[1] is not None and x[0].num_nodes > 0 and x[1].num_nodes > 0, batch))
    if not batch:
        return None, None
    list_view1, list_view2 = zip(*batch)
    batch_view1 = Batch.from_data_list(list(list_view1))
    batch_view2 = Batch.from_data_list(list(list_view2))
    return batch_view1, batch_view2

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """
    Performs a single training epoch using Supervised Contrastive Loss.

    Args:
        model (nn.Module): The GNN model.
        loader (DataLoader): The training data loader.
        loss_fn (nn.Module): The SupConLoss function.
        optimizer (optim.Optimizer): The optimizer.
        device (torch.device): The device to train on.

    Returns:
        float: The average training loss for the epoch.
    """
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc="Training (SupCon Multi-View)", leave=False)

    for batch_view1, batch_view2 in pbar:
        if batch_view1 is None or batch_view2 is None: 
            continue
        
        batch_view1 = batch_view1.to(device)
        batch_view2 = batch_view2.to(device)
        
        labels = batch_view1.y
        optimizer.zero_grad()
        
        embeddings1 = model(batch_view1)
        embeddings2 = model(batch_view2)
        
        features = torch.stack([embeddings1, embeddings2], dim=1)
        loss = loss_fn(features, labels)

        if not torch.isfinite(loss):
            print("\nWarning: Non-finite loss detected. Skipping batch.")
            continue
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    return total_loss / len(loader) if len(loader) > 0 else 0

@torch.no_grad()
def validate_one_epoch_knn(model, train_loader_for_val, val_loader, device, k_vals):
    """
    Performs k-Nearest Neighbors (k-NN) validation.

    It first builds a feature gallery from the entire (clean) training set. Then,
    for each sample in the validation set, it finds the k-nearest neighbors in
    the gallery and predicts the class via majority vote. This is a common way to
    evaluate the quality of embeddings from self-supervised or contrastive learning.

    Args:
        model (nn.Module): The GNN model.
        train_loader_for_val (DataLoader): DataLoader for the clean training set.
        val_loader (DataLoader): DataLoader for the validation set.
        device (torch.device): The device to run on.
        k_vals (list[int]): A list of k values to evaluate (e.g., [1, 5, 10]).

    Returns:
        dict: A dictionary of accuracies for each k value (e.g., {'acc@1': 95.0}).
    """
    model.eval()
    
    train_features_list = []
    train_labels_list = []
    print("Validating on REPRESENTATION embeddings (output of representation_head).")
    print("--> Building a CLEAN feature gallery from original training data (no augmentations).")
    for batch_view1, _ in tqdm(train_loader_for_val, desc="Extracting train features", leave=False):
        if batch_view1 is None: continue
        batch_view1 = batch_view1.to(device)
        rep_embeddings = model(batch_view1, mode='representation') 
        train_features_list.append(rep_embeddings.cpu())
        train_labels_list.append(batch_view1.y.cpu())
    
    if not train_features_list:
        print("Warning: Could not extract any training features for validation.")
        return {f'acc@{k}': 0.0 for k in k_vals}

    train_features = torch.cat(train_features_list, dim=0)
    train_labels = torch.cat(train_labels_list, dim=0)

    val_features_list = []
    val_labels_list = []
    for batch_view1, _ in tqdm(val_loader, desc="Extracting val features", leave=False):
        if batch_view1 is None: continue
        batch_view1 = batch_view1.to(device)
        val_features_list.append(model(batch_view1, mode='representation').cpu())
        val_labels_list.append(batch_view1.y.cpu())

    if not val_features_list:
        print("Warning: Could not extract any validation features.")
        return {f'acc@{k}': 0.0 for k in k_vals}

    val_features = torch.cat(val_features_list, dim=0)
    val_labels = torch.cat(val_labels_list, dim=0)
    
    all_topk_indices = []
    val_batch_size = 256 
    for i in tqdm(range(0, val_features.size(0), val_batch_size), desc="Calculating k-NN distances", leave=False):
        val_batch = val_features[i:i+val_batch_size].to(device)
        dist_matrix_batch = 1 - F.linear(F.normalize(val_batch), F.normalize(train_features.to(device)))
        _, topk_indices_batch = torch.topk(dist_matrix_batch, k=max(k_vals), dim=1, largest=False)
        all_topk_indices.append(topk_indices_batch.cpu())

    topk_indices = torch.cat(all_topk_indices, dim=0)
    
    accuracies = {}
    for k in k_vals:
        topk_labels = train_labels[topk_indices[:, :k]]
        predicted_labels, _ = torch.mode(topk_labels, dim=1)
        correct_predictions = torch.sum(predicted_labels == val_labels).item()
        total_predictions = val_labels.size(0)
        accuracy = 100 * correct_predictions / total_predictions if total_predictions > 0 else 0
        accuracies[f'acc@{k}'] = accuracy
        
    return accuracies

def main(args):
    """
    Main function to run the Supervised Contrastive training and validation process for the GNN.
    """
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") is None:
        print("\nRecommendation: To potentially reduce memory fragmentation, consider setting the following environment variable:")
        print("  -> For PowerShell: $env:PYTORCH_CUDA_ALLOC_CONF=\"expandable_segments:True\"")
        print("  -> For bash/zsh:   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    root_dir = project_root
    datasets_str = '_'.join(sorted(args.dataset_names))
    experiment_name = f"supcon_gnn_v2_wide_{datasets_str}_temp{args.temperature}_bs{args.num_classes_per_batch}x{args.num_samples_per_class}"
    save_dir = root_dir / "models" / experiment_name
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models and checkpoints will be saved to: {save_dir}")

    best_model_path = save_dir / "supcon_gnn_v2_wide_best.pth"
    last_checkpoint_path = save_dir / "checkpoint_v2_wide_last.pth"

    print("\n--- Loading Data ---")
    train_dataset = CharacterGraphDataset(json_path=args.json_path, dataset_names=args.dataset_names, split='train', project_root=project_root, use_augmentation=args.use_augmentation)
    
    print("\n--- Loading Clean Data for Validation Gallery ---")
    train_dataset_for_val = CharacterGraphDataset(json_path=args.json_path, dataset_names=args.dataset_names, split='train', project_root=project_root, use_augmentation=False, class_to_idx=train_dataset.class_to_idx, precomputed_files=train_dataset.class_to_files)
    
    val_dataset = CharacterGraphDataset(json_path=args.json_path, dataset_names=args.dataset_names, split='val', project_root=project_root, class_to_idx=train_dataset.class_to_idx, use_augmentation=False)
    if len(train_dataset) == 0 or len(val_dataset) == 0: sys.exit("Error: Training or validation dataset is empty.")
    
    num_workers = 4 if sys.platform != "win32" else 0
    effective_batch_size = args.num_classes_per_batch * args.num_samples_per_class
    print(f"\nUsing BalancedClassSampler with {args.num_classes_per_batch} classes and {args.num_samples_per_class} samples per class.")
    print(f"Effective batch size (per view): {effective_batch_size}")
    
    train_sampler = BalancedClassSampler(train_dataset, args.num_classes_per_batch, args.num_samples_per_class)
    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, num_workers=num_workers, collate_fn=collate_multiview)
    train_loader_for_val = DataLoader(train_dataset_for_val, batch_size=effective_batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_multiview)
    val_loader = DataLoader(val_dataset, batch_size=effective_batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_multiview)
    
    num_classes = len(train_dataset.class_names)
    print(f"\nTraining with {num_classes} classes.")

    print("\n--- Setting up Model and Optimizers ---")
    model = StructuralGNN_V2(
        node_feature_dim=args.node_feature_dim, 
        edge_feature_dim=args.edge_feature_dim, 
        embedding_dim=args.embedding_dim
    ).to(device)
    print(f"Using SupConLoss with temperature: {args.temperature}")
    loss_fn = SupConLoss(temperature=args.temperature).to(device)
    k_vals_for_validation = [1, 5, 10, 20]

    start_epoch = 1
    best_val_acc = -1.0
    total_epochs = args.epochs

    if args.resume and not args.fine_tune:
        if last_checkpoint_path.exists():
            print(f"Resuming training from checkpoint: {last_checkpoint_path}")
            checkpoint = torch.load(last_checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint.get('best_val_acc', -1.0)
            print(f"Resumed from Epoch {start_epoch-1}. Best Acc so far: {best_val_acc:.2f}%.")
        else:
            print(f"Warning: --resume flag was set, but checkpoint '{last_checkpoint_path}' not found. Starting from scratch.")
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)
            print("Training from scratch.")

    elif args.resume and args.fine_tune:
        if last_checkpoint_path.exists():
            print(f"--- FINE-TUNING MODE ---")
            print(f"Loading model weights from checkpoint: {last_checkpoint_path}")
            checkpoint = torch.load(last_checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint.get('best_val_acc', -1.0)
            total_epochs = start_epoch + args.fine_tune_epochs - 1
            
            print(f"Loaded model from Epoch {start_epoch-1}. Best Acc was: {best_val_acc:.2f}%.")
            print(f"Starting fine-tuning for {args.fine_tune_epochs} epochs with LR={args.fine_tune_lr:.2e}.")
            
            optimizer = optim.AdamW(model.parameters(), lr=args.fine_tune_lr, weight_decay=args.weight_decay)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.fine_tune_epochs)
        else:
            sys.exit(f"Error: --fine_tune requires a checkpoint to exist at '{last_checkpoint_path}'. Aborting.")
            
    else: 
        print("Training from scratch.")
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)

    print("\n" + "="*50)
    if args.resume and args.fine_tune:
        print(f"Starting fine-tuning from epoch {start_epoch} to {total_epochs}.")
    else:
        print(f"Starting training for {total_epochs} epochs with {args.warmup_epochs} warmup epochs.")
    print("="*50 + "\n")
    
    for epoch in range(start_epoch, total_epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']
        stage_str = "Train"

        avg_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        
        if not (args.resume and args.fine_tune) and epoch <= args.warmup_epochs:
            stage_str = "Warmup"
            lr_scale = min(1., epoch / args.warmup_epochs)
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr * lr_scale
        else:
            if args.resume and args.fine_tune:
                stage_str = "Fine-Tune"
                scheduler.step()
            else:
                if epoch == args.warmup_epochs + 1:
                    print("\nWarmup complete. Cosine annealing scheduler now active.\n")
                scheduler.step()
        
        print(f"Epoch {epoch}/{total_epochs} ({stage_str}) | Avg Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")

        if epoch % args.val_freq == 0 or epoch == total_epochs:
            print(f"--- Running Validation for Epoch {epoch} ---")
            val_accuracies = validate_one_epoch_knn(model, train_loader_for_val, val_loader, device, k_vals=k_vals_for_validation)
            acc_str = " | ".join([f"k-NN@{k}={acc:.2f}%" for k, acc in val_accuracies.items()])
            print(f"Validation Result | {acc_str}")

            current_acc = val_accuracies[f'acc@{k_vals_for_validation[0]}']
            if current_acc > best_val_acc:
                best_val_acc = current_acc
                torch.save(model.state_dict(), best_model_path)
                print(f"  -> New best validation accuracy (acc@1)! Saved best model to {best_model_path}")
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_acc': best_val_acc,
            'args': args
        }, last_checkpoint_path)
        
        if epoch % args.val_freq != 0:
             print(f"  -> Checkpoint saved. Next validation in {args.val_freq - (epoch % args.val_freq)} epochs.")

    print(f"\nTraining Complete! Best Validation acc@1: {best_val_acc:.2f}%")
    print(f"Best model saved to: {best_model_path}")

if __name__ == '__main__':
    torch.cuda.empty_cache()
    parser = argparse.ArgumentParser(description="Train a GNN with Supervised Contrastive loss using multi-view augmentations.")
    parser.add_argument('--node_feature_dim', type=int, default=8)
    parser.add_argument('--edge_feature_dim', type=int, default=2)
    parser.add_argument('--embedding_dim', type=int, default=1024)
    parser.add_argument('--json_path', type=str, required=True)
    parser.add_argument('--dataset_names', type=str, nargs='+', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val_freq', type=int, default=5)
    parser.add_argument('--use_augmentation', action='store_true')
    parser.add_argument('--epochs', type=int, default=350)
    parser.add_argument('--warmup_epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--num_classes_per_batch', type=int, default=32) 
    parser.add_argument('--num_samples_per_class', type=int, default=6)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fine_tune', action='store_true')
    parser.add_argument('--fine_tune_epochs', type=int, default=100)
    parser.add_argument('--fine_tune_lr', type=float, default=5e-5)

    args = parser.parse_args()
    
    if args.fine_tune and not args.resume:
        parser.error("--fine_tune must be used with --resume.")
        
    main(args)