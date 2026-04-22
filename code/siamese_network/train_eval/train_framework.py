import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
import os
from pathlib import Path
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
from code.siamese_network.modeling.model import (
    SiameseNetwork, 
    SiameseSimilarityNetwork, 
    TripletMSBNetwork,
    PretrainedSiameseCNN,
    HybridSSN,
    ContrastiveLoss,
    TripletLoss, 
    SoftSimilarityContrastLoss
)
from code.siamese_network.data_handling.dataset import SiameseJsonDataset

class BaseTrainer:
    """
    A base class for training various Siamese-style models.

    This class provides a generic framework for the training loop, validation,
    optimizer setup, and model saving. Subclasses are responsible for implementing
    the specific logic for model and data setup, as well as loss and metric computation.

    Args:
        config (dict): A configuration dictionary containing all necessary parameters
                       for data, model, training, and output.
    """
    def __init__(self, config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.output_dir = self.config["output"]["model_save_path"].parent
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.loss_fn = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = None
        self.validation_loader = None
        
        self._setup_model_and_loss()
        self._setup_optimizers()
        self._setup_dataloaders()

    def _setup_model_and_loss(self):
        """
        Abstract method to be implemented by subclasses.

        This method should instantiate the model and the loss function based on the
        provided configuration and assign them to `self.model` and `self.loss_fn`.
        """
        raise NotImplementedError

    def _setup_optimizers(self):
        """
        Sets up the AdamW optimizer and a CosineAnnealingLR scheduler.
        """
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=self.config["training"]["learning_rate"], 
            weight_decay=self.config["training"]["weight_decay"]
        )
        self.scheduler = lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=self.config["training"]["epochs"], 
            eta_min=1e-6
        )

    def _setup_dataloaders(self):
        """
        Abstract method to be implemented by subclasses.

        This method should create and assign the training and validation DataLoaders
        to `self.train_loader` and `self.validation_loader`.
        """
        raise NotImplementedError

    def _train_one_epoch(self):
        """
        Executes a single training epoch, iterating over the training data,
        computing loss, performing backpropagation, and updating model weights.

        Returns:
            float: The average training loss for the epoch.
        """
        self.model.train()
        running_loss = 0.0
        progress_bar = tqdm(self.train_loader, desc="Training", total=len(self.train_loader), leave=False)
        
        for i, data in enumerate(progress_bar):
            self.optimizer.zero_grad()
            loss = self._compute_loss(data)
            
            if torch.isnan(loss):
                print(f"Warning: NaN loss detected at batch {i}. Skipping update.")
                continue
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['training']['grad_clip'])
            self.optimizer.step()
            
            running_loss += loss.item()
            progress_bar.set_postfix(loss=running_loss / (i + 1))
            
        return running_loss / len(self.train_loader) if self.train_loader else 0.0

    def _validate_one_epoch(self):
        """
        Executes a single validation epoch.

        It computes metrics (distances or scores) for all pairs in the validation set
        and then finds the optimal decision threshold that maximizes accuracy.

        Returns:
            tuple[float, float]: A tuple containing the average validation loss and the
                                 best validation accuracy achieved.
        """
        self.model.eval()
        running_loss = 0.0
        
        all_metrics = []
        all_labels = []

        with torch.no_grad():
            progress_bar = tqdm(self.validation_loader, desc="Validation", total=len(self.validation_loader), leave=False)
            for i, data in enumerate(progress_bar):
                val_loss, metrics, labels = self._compute_validation_metrics(data)
                
                if labels is None or metrics is None:
                    continue

                running_loss += val_loss
                all_metrics.append(metrics.cpu())
                all_labels.append(labels.cpu())
                progress_bar.set_postfix(loss=running_loss / (i + 1))
        
        if not all_metrics:
            return 0, 0

        all_metrics = torch.cat(all_metrics)
        all_labels = torch.cat(all_labels)

        thresholds = torch.linspace(0.0, 2.0, 200)
        best_accuracy = 0.0
        
        for threshold in thresholds:
            predicted_labels = (all_metrics < threshold).float()
            correct_predictions = (predicted_labels == all_labels).sum().item()
            accuracy = (correct_predictions / len(all_labels)) * 100
            if accuracy > best_accuracy:
                best_accuracy = accuracy
        
        avg_loss = running_loss / len(self.validation_loader)
        val_accuracy = best_accuracy
        
        return avg_loss, val_accuracy

    def _compute_loss(self, data):
        """
        Abstract method to compute the training loss for a single batch.

        Args:
            data: The batch data from the DataLoader.

        Returns:
            torch.Tensor: The computed loss tensor.
        """
        raise NotImplementedError

    def _compute_validation_metrics(self, data):
        """
        Abstract method to compute validation metrics for a single batch.

        Args:
            data: The batch data from the DataLoader.

        Returns:
            tuple: A tuple of (validation_loss, raw_metric_tensor, labels_tensor).
        """
        raise NotImplementedError

    def run(self):
        """
        The main execution method that orchestrates the entire training process,
        including the training loop, validation, learning rate scheduling,
        early stopping, and model saving.
        """
        print(f"--- RUNNING EXPERIMENT: {self.config['exp_name']} ---")
        print(f"Using device: {self.device}")
        print(f"Training dataset size: {len(self.train_loader.dataset)}")
        print(f"Validation dataset size: {len(self.validation_loader.dataset)}")

        if len(self.train_loader.dataset) == 0 or len(self.validation_loader.dataset) == 0:
            print("Error: One or both datasets are empty. Exiting.")
            return

        best_val_accuracy = 0.0
        epochs_no_improve = 0
        patience = self.config['training']['patience']
        
        warmup_epochs = self.config['training'].get('warmup_epochs', 0)
        initial_lr = self.config['training']['learning_rate']

        for epoch in range(self.config["training"]["epochs"]):
            print(f"\n--- Epoch {epoch+1}/{self.config['training']['epochs']} ---")

            self._on_epoch_start(epoch)

            if epoch < warmup_epochs:
                warmup_lr = initial_lr * (epoch + 1) / warmup_epochs
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = warmup_lr

            avg_train_loss = self._train_one_epoch()
            avg_val_loss, val_accuracy = self._validate_one_epoch()

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1} Summary: Avg Train Loss: {avg_train_loss:.4f}, Avg Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%, LR: {current_lr:.1e}")

            if epoch >= warmup_epochs:
                self.scheduler.step()
            
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                print(f"New best validation accuracy: {best_val_accuracy:.2f}%. Saving model...")
                torch.save(self.model.state_dict(), self.config["output"]["model_save_path"])
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {patience} epochs with no improvement.")
                break

        print("\n--- Training Finished ---")
        print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
        print(f"Model saved to {self.config['output']['model_save_path']}")

    def _on_epoch_start(self, epoch):
        """
        A hook for subclasses to execute logic at the start of an epoch.
        This is primarily used for enabling hard mining after a certain number of epochs.

        Args:
            epoch (int): The current epoch number.
        """
        pass

class TripletTrainer(BaseTrainer):
    """
    A concrete trainer for models that use TripletLoss, such as `TripletMSBNetwork`
    or `SiameseNetwork` in triplet mode.
    """
    def _setup_model_and_loss(self):
        model_name = self.config['model_name']
        if model_name == 'msb_triplet':
            self.model = TripletMSBNetwork().to(self.device)
        elif model_name == 'cnn_triplet':
            self.model = SiameseNetwork().to(self.device)
        elif model_name == 'resnet_triplet':
            self.model = PretrainedSiameseCNN().to(self.device)
        else:
            raise ValueError(f"Unknown model name for TripletTrainer: {model_name}")
            
        self.loss_fn = TripletLoss(margin=self.config["training"]["loss_margin"])

    def _setup_dataloaders(self):
        train_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='train',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='triplet'
        )
        self.train_loader = DataLoader(train_dataset, batch_size=self.config["training"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        
        validation_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='val',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='pair'
        )
        self.validation_loader = DataLoader(validation_dataset, batch_size=self.config["training"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    def _compute_loss(self, data):
        anchor, positive, negative, _, _, _ = data
        anchor, positive, negative = anchor.to(self.device), positive.to(self.device), negative.to(self.device)
        output_anchor, output_positive, output_negative = self.model(anchor, positive, negative)
        return self.loss_fn(output_anchor, output_positive, output_negative)

    def _compute_validation_metrics(self, data):
        img1, img2, labels, _, _ = data
        if labels[0] == -1: 
            return None, None, None 

        img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)
        output1, output2 = self.model(img1, img2)
        
        distance = F.pairwise_distance(output1, output2)
        val_loss = distance.mean().item()
        
        return val_loss, distance, labels

class ContrastiveTrainer(BaseTrainer):
    """
    A concrete trainer for models that use ContrastiveLoss, working with pairs of images.
    """
    def _setup_model_and_loss(self):
        model_name = self.config['model_name']
        if model_name == 'cnn_contrastive':
            self.model = SiameseNetwork().to(self.device)
        elif model_name == 'resnet_contrastive':
            self.model = PretrainedSiameseCNN().to(self.device)
        else:
            raise ValueError(f"Unknown model name for ContrastiveTrainer: {model_name}")
        
        self.loss_fn = ContrastiveLoss(margin=self.config["training"]["loss_margin"])

    def _setup_dataloaders(self):
        train_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='train',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='pair'
        )
        self.train_loader = DataLoader(train_dataset, batch_size=self.config["training"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        
        validation_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='val',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='pair'
        )
        self.validation_loader = DataLoader(validation_dataset, batch_size=self.config["training"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    def _compute_loss(self, data):
        img1, img2, label, _, _ = data
        if label[0] == -1: return torch.tensor(0.0, device=self.device)
        img1, img2, label = img1.to(self.device), img2.to(self.device), label.to(self.device)
        output1, output2 = self.model(img1, img2)
        return self.loss_fn(output1, output2, label)

    def _compute_validation_metrics(self, data):
        img1, img2, labels, _, _ = data
        if labels[0] == -1: return None, None, None
        img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)
        output1, output2 = self.model(img1, img2)
        
        val_loss = self.loss_fn(output1, output2, labels).item()
        
        distance = F.pairwise_distance(output1, output2)
        
        return val_loss, distance, labels

class SSNTrainer(BaseTrainer):
    """
    A specific trainer for the Siamese Similarity Network (SSN) model.

    This trainer uses `SoftSimilarityContrastLoss` and supports an optional
    hard pair mining phase during training. It also overrides the validation
    loop to handle similarity scores instead of distances.
    """
    def _setup_model_and_loss(self):
        self.model = SiameseSimilarityNetwork().to(self.device)
        self.loss_fn = SoftSimilarityContrastLoss(
            a=self.config['training']['loss_a'], 
            b=self.config['training']['loss_b']
        )

    def _setup_dataloaders(self):
        train_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='train',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='pair'
        )
        self.train_loader = DataLoader(train_dataset, batch_size=self.config["training"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        
        validation_dataset = SiameseJsonDataset(
            json_path=self.config["data"]["json_path"],
            split='val',
            dataset_name=self.config["data"]["dataset_name"],
            image_size=self.config["data"]["img_size"],
            mode='pair'
        )
        self.validation_loader = DataLoader(validation_dataset, batch_size=self.config["training"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    def _on_epoch_start(self, epoch):
        if 'hard_mining_start_epoch' in self.config['training'] and epoch >= self.config['training']['hard_mining_start_epoch']:
            print(f"\nSwitching to Hard Pair Mining for epoch {epoch+1} onwards.")
            hard_mining_dataset = SiameseJsonDataset(
                json_path=self.config["data"]["json_path"],
                split='train',
                dataset_name=self.config["data"]["dataset_name"],
                image_size=self.config["data"]["img_size"],
                mode='hard_pair_mining',
                model=self.model,
                device=self.device,
                config=self.config
            )
            if len(hard_mining_dataset) > 0:
                self.train_loader = DataLoader(hard_mining_dataset, batch_size=self.config["training"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
                print(f"New training dataset size: {len(self.train_loader.dataset)}")
            else:
                print("Warning: No hard pairs found. Continuing with the previous data loader.")

    def _compute_loss(self, data):
        img1, img2, label, _, _ = data
        if label[0] == -1: return torch.tensor(0.0, device=self.device)
        img1, img2, label = img1.to(self.device), img2.to(self.device), label.to(self.device)
        similarity_score = self.model(img1, img2)
        return self.loss_fn(similarity_score, label)

    def _compute_validation_metrics(self, data):
        img1, img2, labels, _, _ = data
        if labels[0] == -1: return None, None, None
        img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)
        
        similarity_score = self.model(img1, img2)
        val_loss = self.loss_fn(similarity_score, labels).item()
        
        return val_loss, similarity_score, labels

    def _validate_one_epoch(self):
        """
        Overrides the base validation loop to handle similarity scores, where
        a higher score indicates similarity.
        """
        self.model.eval()
        running_loss = 0.0
        
        all_scores = []
        all_labels = []

        with torch.no_grad():
            progress_bar = tqdm(self.validation_loader, desc="Validation", total=len(self.validation_loader), leave=False)
            for i, data in enumerate(progress_bar):
                val_loss, scores, labels = self._compute_validation_metrics(data)
                
                if labels is None or scores is None:
                    continue

                running_loss += val_loss
                all_scores.append(scores.cpu())
                all_labels.append(labels.cpu())
                progress_bar.set_postfix(loss=running_loss / (i + 1))
        
        if not all_scores:
            return 0, 0

        all_scores = torch.cat(all_scores)
        all_labels = torch.cat(all_labels)

        thresholds = torch.linspace(0.0, 1.0, 101)
        best_accuracy = 0.0
        
        for threshold in thresholds:
            predicted_labels = (all_scores > threshold).float()
            correct_predictions = (predicted_labels == all_labels).sum().item()
            accuracy = (correct_predictions / len(all_labels)) * 100
            if accuracy > best_accuracy:
                best_accuracy = accuracy
        
        avg_loss = running_loss / len(self.validation_loader)
        val_accuracy = best_accuracy
        
        return avg_loss, val_accuracy

class HybridSSNTrainer(SSNTrainer):
    """
    A specific trainer for the HybridSSN model.

    It inherits from `SSNTrainer` as the loss and validation logic are the same.
    It adds functionality to unfreeze the pretrained visual backbone for fine-tuning
    after a specified number of warmup epochs.
    """
    def _setup_model_and_loss(self):
        pretrained_path = self.config.get('pretrained_visual_path', None)
        self.model = HybridSSN(pretrained_visual_path=pretrained_path).to(self.device)
        self.loss_fn = SoftSimilarityContrastLoss(
            a=self.config['training']['loss_a'], 
            b=self.config['training']['loss_b']
        )

    def _on_epoch_start(self, epoch):
        unfreeze_epoch = self.config['training'].get('warmup_epochs', 5)
        
        is_frozen = not self.model.visual_backbone.conv1.weight.requires_grad
        
        if is_frozen and epoch >= unfreeze_epoch:
            print(f"\nUnfreezing layers of the visual_backbone for fine-tuning at epoch {epoch+1}.")
            for param in self.model.visual_backbone.parameters():
                param.requires_grad = True

            print("Re-initializing optimizer to include unfrozen backbone parameters.")
            self._setup_optimizers()

        super()._on_epoch_start(epoch)