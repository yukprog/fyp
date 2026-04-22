# FYP/code/siamese_network/data_handling/dataset.py

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Dataset as GeoDataset
from PIL import Image
import random
import os
import json
from torchvision import transforms
from itertools import chain
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from torch_geometric.utils import dropout_edge

class SiameseJsonDataset(Dataset):
    """
    A flexible dataset for Siamese networks that loads image paths from a JSON file.

    It supports triplet loss training, pair-based contrastive loss training, and
    a special 'hard_pair_mining' mode for Siamese Similarity Networks (SSN).
    It also handles data augmentation differently for training and validation splits.

    Args:
        json_path (str): Path to the JSON file containing data splits.
        dataset_name (str or list): The name(s) of the dataset(s) to load.
        split (str): The data split to use ('train', 'val', or 'test').
        image_size (tuple): The target size to resize images to.
        epoch_length (int, optional): The number of items to generate per epoch for training.
        mode (str): 'triplet' for triplet loss, 'pair' for contrastive loss, or 'hard_pair_mining'.
        model (nn.Module, optional): The model, required for 'hard_pair_mining'.
        device (torch.device, optional): The device, required for 'hard_pair_mining'.
        config (dict, optional): The configuration dictionary, required for 'hard_pair_mining'.
    """
    def __init__(self, json_path, dataset_name, split='train', image_size=(105, 105), epoch_length=None, mode='triplet', model=None, device=None, config=None):
        self.json_path = json_path
        self.split = split
        self.dataset_names = dataset_name if isinstance(dataset_name, list) else [dataset_name]
        self.image_size = image_size
        self.mode = mode
        
        self.class_to_images, self.class_list = self._load_data()

        if self.split == 'train':
            self.transform = transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=15), 
                transforms.RandomPerspective(distortion_scale=0.4, p=0.6),
                transforms.RandomChoice([
                    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 0.5)),
                    transforms.GaussianBlur(kernel_size=(3, 7), sigma=(0.5, 1.5)),
                ]),
                transforms.ElasticTransform(alpha=60.0, sigma=5.0),
                transforms.ColorJitter(brightness=0.5, contrast=0.5),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0),
                transforms.Normalize((0.5,), (0.5,))
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])

        if self.mode == 'hard_pair_mining':
            if not all([model, device, config]):
                raise ValueError("Model, device, and config must be provided for 'hard_pair_mining' mode.")
            print("\n--- Entering Hard Pair Mining Mode ---")
            self.train_pairs = self._mine_and_combine_pairs(model, device, config)
            self.epoch_length = len(self.train_pairs)
            print(f"Created a mixed dataset of {self.epoch_length} pairs for training.")
            self.transform = transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=15), 
                transforms.RandomPerspective(distortion_scale=0.4, p=0.6),
                transforms.RandomChoice([
                    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 0.5)),
                    transforms.GaussianBlur(kernel_size=(3, 7), sigma=(0.5, 1.5)),
                ]),
                transforms.ElasticTransform(alpha=60.0, sigma=5.0),
                transforms.ColorJitter(brightness=0.5, contrast=0.5),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0),
                transforms.Normalize((0.5,), (0.5,))
            ])
        elif self.split == 'train':
            self.epoch_length = epoch_length if epoch_length is not None else sum(len(v) for v in self.class_to_images.values())
        else:
            self.val_pairs = self._generate_validation_pairs()
            self.epoch_length = len(self.val_pairs)

    def _load_data(self):
        print(f"Loading datasets from JSON: {self.json_path}")
        with open(self.json_path, 'r') as f:
            data = json.load(f)

        combined_class_to_images = {}
        for name in self.dataset_names:
            print(f"--> Loading data for '{name}'...")
            try:
                dataset_data = data[self.split][name]
                prefixed_data = {f"{name}_{class_id}": paths for class_id, paths in dataset_data.items()}
                combined_class_to_images.update(prefixed_data)
            except KeyError:
                print(f"Warning: Could not find split '{self.split}' or dataset '{name}' in the JSON file. Skipping.")
                continue
        
        if not combined_class_to_images:
            print("Error: No data loaded. Please check dataset names and JSON structure.")
            return {}, []

        if self.split == 'train':
            usable_classes = {}
            single_sample_classes_augmented = 0
            for class_id, images in combined_class_to_images.items():
                if len(images) == 1:
                    usable_classes[class_id] = [images[0], images[0], images[0]]
                    single_sample_classes_augmented += 1
                elif len(images) > 1:
                    usable_classes[class_id] = images
            
            if single_sample_classes_augmented > 0:
                print(f"Info for '{self.split}': Augmented {single_sample_classes_augmented} classes that had only one sample by duplicating them.")
            
            class_to_images = usable_classes
        else:
            class_to_images = combined_class_to_images
        
        total_images = sum(len(v) for v in class_to_images.values())
        print(f"Loaded a total of {total_images} images for '{self.split}' split across {len(class_to_images)} usable classes from {len(self.dataset_names)} dataset(s).")
        return class_to_images, list(class_to_images.keys())

    def _mine_and_combine_pairs(self, model, device, config):
        model.eval()
        hard_pairs = []
        inspection_report = []

        a = config['training']['loss_a']
        b = config['training']['loss_b']
        
        num_candidates_per_class = 20
        
        candidate_pairs = []
        for class_id in self.class_list:
            images_in_class = self.class_to_images[class_id]
            for _ in range(num_candidates_per_class):
                if len(images_in_class) > 1:
                    img1_path, img2_path = random.sample(images_in_class, 2)
                    candidate_pairs.append((img1_path, img2_path, 1.0))

        all_images_flat = list(chain.from_iterable(self.class_to_images.values()))
        image_to_class = {img: cls for cls, imgs in self.class_to_images.items() for img in imgs}
        for _ in range(len(candidate_pairs)):
            img1_path, img2_path = random.sample(all_images_flat, 2)
            if image_to_class.get(img1_path) != image_to_class.get(img2_path):
                 candidate_pairs.append((img1_path, img2_path, 0.0))
        
        print(f"Generating and evaluating ~{len(candidate_pairs)} candidate pairs for hard mining...")

        batch_size = config['training']['batch_size'] * 2
        mining_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        with torch.no_grad():
            pbar = tqdm(range(0, len(candidate_pairs), batch_size), desc="Mining hard pairs")
            for i in pbar:
                batch_pairs = candidate_pairs[i:i+batch_size]
                if not batch_pairs: continue

                img1s, img2s, labels, paths1, paths2 = [], [], [], [], []
                for p1, p2, label in batch_pairs:
                    try:
                        img1 = Image.open(p1).convert('L')
                        img2 = Image.open(p2).convert('L')
                        img1s.append(mining_transform(img1))
                        img2s.append(mining_transform(img2))
                        labels.append(label)
                        paths1.append(p1)
                        paths2.append(p2)
                    except Exception:
                        continue

                if not img1s: continue
                
                img1_tensor = torch.stack(img1s).to(device)
                img2_tensor = torch.stack(img2s).to(device)
                scores = model(img1_tensor, img2_tensor)

                for j, score in enumerate(scores):
                    label = labels[j]
                    score_item = score.item()
                    is_hard = False
                    if label == 1.0 and score_item < a: 
                        is_hard = True
                        pair_type = "Hard Positive"
                    elif label == 0.0 and score_item > b: 
                        is_hard = True
                        pair_type = "Hard Negative"

                    if is_hard:
                        hard_pairs.append((paths1[j], paths2[j], label))
                        if len(inspection_report) < 20:
                            inspection_report.append({
                                "type": pair_type,
                                "score": f"{score_item:.4f}",
                                "label": label,
                                "threshold": a if label == 1.0 else b,
                                "img1_path": paths1[j],
                                "img2_path": paths2[j]
                            })

        if inspection_report:
            report_path = "hard_mining_inspection_report.json"
            with open(report_path, 'w') as f:
                json.dump(inspection_report, f, indent=2)
            print(f"Saved a sample of hard pairs for inspection to {report_path}")
        
        print(f"Mined {len(hard_pairs)} hard pairs.")

        num_random_pairs_to_gen = int(len(hard_pairs) * 2.33) 
        random_pairs = []
        print(f"Generating {num_random_pairs_to_gen} random pairs to mix with hard pairs...")
        
        for _ in tqdm(range(num_random_pairs_to_gen), desc="Generating random pairs"):
            if self.split != 'train' and any(len(v) == 1 for v in self.class_to_images.values()):
                should_get_positive_pair = random.choice([True, False])
            else:
                should_get_positive_pair = random.randint(0, 1)

            if should_get_positive_pair and self.class_list:
                target_class = random.choice(self.class_list)
                if len(self.class_to_images[target_class]) > 1:
                    img1_path, img2_path = random.sample(self.class_to_images[target_class], 2)
                    random_pairs.append((img1_path, img2_path, 1.0))
            elif len(self.class_list) > 1:
                class1, class2 = random.sample(self.class_list, 2)
                img1_path = random.choice(self.class_to_images[class1])
                img2_path = random.choice(self.class_to_images[class2])
                random_pairs.append((img1_path, img2_path, 0.0))

        combined_pairs = hard_pairs + random_pairs
        random.shuffle(combined_pairs)
        
        model.train()
        return combined_pairs

    def _generate_validation_pairs(self):
        pairs = []
        for class_id, images in self.class_to_images.items():
            if len(images) > 1:
                for i in range(len(images)):
                    img1_path = images[i]
                    img2_path = images[(i + 1) % len(images)]
                    pairs.append((img1_path, img2_path, 1.0))
            elif len(images) == 1:
                pairs.append((images[0], images[0], 1.0))

        num_positive_pairs = len(pairs)
        all_images_flat = list(chain.from_iterable(self.class_to_images.values()))
        image_to_class = {img: cls for cls, imgs in self.class_to_images.items() for img in imgs}

        max_attempts = num_positive_pairs * 5
        attempts = 0
        num_negative_to_generate = num_positive_pairs
        generated_negatives = 0
        
        if len(all_images_flat) > 1:
            while generated_negatives < num_negative_to_generate and attempts < max_attempts:
                img1_path, img2_path = random.sample(all_images_flat, 2)
                if image_to_class.get(img1_path) != image_to_class.get(img2_path):
                    pairs.append((img1_path, img2_path, 0.0))
                    generated_negatives += 1
                attempts += 1
        
        random.shuffle(pairs)
        return pairs

    def __len__(self):
        return self.epoch_length

    def __getitem__(self, index):
        if self.mode == 'triplet' and self.split == 'train':
            if len(self.class_list) < 2:
                return self.__getitem__(0) 

            anchor_class = random.choice(self.class_list)
            anchor_path, positive_path = random.sample(self.class_to_images[anchor_class], 2)
            negative_class = random.choice([c for c in self.class_list if c != anchor_class])
            negative_path = random.choice(self.class_to_images[negative_class])

            try:
                anchor_img = Image.open(anchor_path).convert('L')
                positive_img = Image.open(positive_path).convert('L')
                negative_img = Image.open(negative_path).convert('L')

                anchor_tensor = self.transform(anchor_img)
                positive_tensor = self.transform(positive_img)
                negative_tensor = self.transform(negative_img)
                
                return anchor_tensor, positive_tensor, negative_tensor, anchor_path, positive_path, negative_path
            except Exception as e:
                return None

        if self.mode == 'hard_pair_mining':
            img1_path, img2_path, label_val = self.train_pairs[index]
        elif self.split == 'train':
            should_get_positive_pair = random.randint(0, 1)
            if should_get_positive_pair and self.class_list:
                target_class = random.choice(self.class_list)
                img1_path, img2_path = random.sample(self.class_to_images[target_class], 2)
                label_val = 1.0
            elif len(self.class_list) > 1:
                class1, class2 = random.sample(self.class_list, 2)
                img1_path = random.choice(self.class_to_images[class1])
                img2_path = random.choice(self.class_to_images[class2])
                label_val = 0.0
            else:
                return self.__getitem__(0)
        else:
            img1_path, img2_path, label_val = self.val_pairs[index]

        label = torch.tensor(label_val, dtype=torch.float32)
        try:
            img1 = Image.open(img1_path).convert('L')
            img2 = Image.open(img2_path).convert('L')
            
            img1_tensor = self.transform(img1)
            img2_tensor = self.transform(img2)

            return img1_tensor, img2_tensor, label, img1_path, img2_path
        except Exception as e:
            return None

class InferenceJsonDataset(Dataset):
    """
    A dataset for inference tasks, loading data from a JSON file.

    This dataset is optimized for classification or retrieval tasks. It loads all
    images from a given split and maps them to class indices. It can either create
    a new class-to-index mapping or use a provided one.

    Args:
        json_path (str): Path to the JSON file with data splits.
        dataset_name (str or list): The name(s) of the dataset(s) to load.
        split (str): The data split to use ('train', 'val', or 'test').
        image_size (tuple): The target size for image resizing.
        class_to_idx (dict, optional): A predefined mapping from class names to indices.
        use_transforms (bool): Whether to apply data augmentation (for training split).
    """
    def __init__(self, json_path, dataset_name, split, image_size=(105, 105), class_to_idx=None, use_transforms=False):
        self.json_path = json_path
        self.split = split
        
        with open(json_path, 'r') as f:
            data = json.load(f)

        self.dataset_names = dataset_name if isinstance(dataset_name, list) else [dataset_name]
        
        raw_class_to_images = {}
        for name in self.dataset_names:
            try:
                dataset_data = data[split][name]
                prefixed_data = {f"{name}_{class_id}": paths for class_id, paths in dataset_data.items()}
                raw_class_to_images.update(prefixed_data)
            except KeyError:
                print(f"Warning: Could not find split '{split}' or dataset '{name}' in the JSON file. Skipping.")
                continue
        
        if class_to_idx is None:
            print(f"No class_to_idx provided. Creating a new one for '{split}' split.")
            class_to_images = {}
            if split == 'train':
                for class_id, images in raw_class_to_images.items():
                    if len(images) == 1:
                        class_to_images[class_id] = [images[0], images[0], images[0]]
                    else:
                        class_to_images[class_id] = images
            else:
                class_to_images = raw_class_to_images
            
            self.all_class_ids_sorted = sorted(class_to_images.keys())
            self.class_to_idx = {class_id: i for i, class_id in enumerate(self.all_class_ids_sorted)}
            self.idx_to_class = {i: class_id for class_id, i in self.class_to_idx.items()}
            class_to_load = class_to_images
        
        else:
            print(f"Using provided class_to_idx for '{split}' split.")
            self.class_to_idx = class_to_idx
            self.idx_to_class = {i: class_id for class_id, i in self.class_to_idx.items()}
            class_to_load = raw_class_to_images
            
            known_in_split = len([k for k in class_to_load.keys() if k in self.class_to_idx])
            unknown_in_split = len(class_to_load) - known_in_split
            print(f"Info for '{split}' set: Found {known_in_split} known classes and {unknown_in_split} unknown classes.")

        self.image_list = []
        for class_id, images in class_to_load.items():
            for img_path in images:
                self.image_list.append((img_path, class_id))
        
        if use_transforms and split == 'train':
            print("Image augmentation ENABLED for fusion training.")
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.4),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.3, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0),
                transforms.Normalize((0.5,), (0.5,))
            ])
        else:
            if split == 'train':
                print("Image augmentation DISABLED for fusion training.")
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
        
        print(f"Loaded {len(self.image_list)} images for inference from '{split}' split, across {len(class_to_load)} total classes.")

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        img_path, class_id_str = self.image_list[index]
        class_idx = self.class_to_idx.get(class_id_str, -1) 
        
        try:
            img = Image.open(img_path).convert('L')
            img_tensor = self.transform(img)
            return img_tensor, class_id_str, torch.tensor(class_idx, dtype=torch.long), img_path
        except Exception as e:
            return None

class CharacterGraphDataset(GeoDataset):
    """
    A PyTorch Geometric dataset for loading character graphs.

    This dataset loads graph data (`.pt` files) specified in a JSON file. It includes
    caching of valid file paths to speed up initialization on subsequent runs and
    supports optional graph augmentation for the training split.

    Args:
        json_path (str): Path to the JSON file with data splits.
        dataset_names (str or list): The name(s) of the dataset(s) to load.
        split (str): The data split to use ('train', 'val', or 'test').
        project_root (str or Path): The root directory of the project.
        transform (callable, optional): A function/transform to apply to the data object.
        pre_transform (callable, optional): A function/transform to apply before saving to disk.
        class_to_idx (dict, optional): A predefined mapping from class names to indices.
        use_augmentation (bool): Whether to apply graph augmentation during training.
    """
    def __init__(self, json_path, dataset_names, split, project_root, transform=None, pre_transform=None, class_to_idx=None, use_augmentation=False):
        self.json_path = Path(json_path)
        self.dataset_names = dataset_names if isinstance(dataset_names, list) else [dataset_names]
        self.split = split
        self.project_root = Path(project_root)
        
        if self.split == 'train' and use_augmentation:
            print("Graph augmentation is ENABLED for training.")
            self.augmentation = GraphAugmentation(node_drop_rate=0.10, feature_mask_rate=0.10, edge_drop_rate=0.15)
        else:
            print("Graph augmentation is DISABLED.")
            self.augmentation = None

        ds_name_str = '_'.join(sorted(self.dataset_names))
        cache_filename = f"{self.json_path.stem}_{ds_name_str}_{self.split}_scan_cache.json"
        self.cache_path = self.json_path.parent / cache_filename

        if self.cache_path.exists():
            print(f"Found and loading cached file list: {self.cache_path}")
            with open(self.cache_path, 'r') as f:
                self.class_to_files = json.load(f)
        else:
            raw_class_to_files = self._load_data_from_json()
            self.class_to_files = self._scan_and_cache_files(raw_class_to_files)

        if class_to_idx is None:
            print(f"No class_to_idx provided for '{self.split}'. Creating a new one.")
            self.class_names = sorted(list(self.class_to_files.keys()))
            self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        else:
            print(f"Using provided class_to_idx for '{self.split}' split.")
            self.class_to_idx = class_to_idx
            self.class_names = sorted(list(self.class_to_files.keys()))
            
            known_in_split = len([k for k in self.class_names if k in self.class_to_idx])
            unknown_in_split = len(self.class_names) - known_in_split
            print(f"Info for '{self.split}' set: Found {known_in_split} known classes and {unknown_in_split} unknown classes.")

        self.files_by_class = self.class_to_files
        if not self.class_to_files:
             raise ValueError(f"No usable graph data found for split '{self.split}' after filtering. Please check the JSON and dataset names.")        

        self.graph_files = []
        for class_name, files in self.class_to_files.items():
            for file_path in files:
                self.graph_files.append((str(file_path), class_name))

        print(f"Initialized '{self.split}' dataset with {len(self.graph_files)} graphs from {len(self.class_names)} classes.")
        
        super().__init__(root=str(self.json_path.parent), transform=transform, pre_transform=pre_transform)
    
    def _scan_and_cache_files(self, class_to_file_paths):
        print("Pre-scanning graph files for validity (this will be cached for future runs)...")
        valid_class_to_files = {}
        for class_name, file_paths in tqdm(class_to_file_paths.items(), desc="Filtering graphs"):
            valid_paths = []
            for file_path_str in file_paths:
                full_path = Path(file_path_str)
                if not full_path.exists():
                    continue
                try:
                    graph_data = torch.load(full_path, map_location='cpu', weights_only=False)
                    if graph_data.num_nodes > 0:
                        valid_paths.append(str(full_path))
                except Exception:
                    continue
            
            if not valid_paths:
                continue

            if self.split == 'train':
                if len(valid_paths) == 1:
                    valid_class_to_files[class_name] = [valid_paths[0], valid_paths[0]]
                else:
                    valid_class_to_files[class_name] = valid_paths
            else: 
                if valid_paths:
                    valid_class_to_files[class_name] = valid_paths

        num_original = len(class_to_file_paths)
        num_valid = len(valid_class_to_files)
        if num_original > num_valid:
            print(f"Info for '{self.split}' split: Removed {num_original - num_valid} classes due to missing/empty files.")
        
        print(f"Saving filtered file list to cache: {self.cache_path}")
        try:
            with open(self.cache_path, 'w') as f:
                json.dump(valid_class_to_files, f)
        except Exception as e:
            print(f"\nWarning: Could not write to cache file {self.cache_path}. Error: {e}")

        return valid_class_to_files

    def _load_data_from_json(self):
        print(f"Loading '{self.split}' graph data from JSON: {self.json_path}")
        with open(self.json_path, 'r') as f:
            data = json.load(f)

        combined_class_to_files = {}
        for name in self.dataset_names:
            print(f"--> Loading data for dataset '{name}'...")
            try:
                dataset_data = data[self.split][name]
                prefixed_data = {f"{name}_{class_id}": paths for class_id, paths in dataset_data.items()}
                combined_class_to_files.update(prefixed_data)
            except KeyError:
                print(f"Warning: Could not find split '{self.split}' or dataset '{name}' in the JSON file. Skipping.")
                continue
        
        return combined_class_to_files

    def len(self):
        return len(self.graph_files)

    def get(self, idx):
        try:
            if idx >= len(self.graph_files):
                return None

            graph_path, class_name = self.graph_files[idx]
            
            label_idx = self.class_to_idx.get(class_name, -1)
            
            graph = torch.load(graph_path, weights_only=False)
            graph.validate(raise_on_error=True)
            
            label = torch.tensor(label_idx, dtype=torch.long)
            graph.y = label

            if self.augmentation:
                return self.augmentation(graph.clone())
            else:
                return graph

        except Exception as e:
            return None

class GraphAugmentation:
    """
    Applies a set of augmentations to a graph data object.

    This includes node dropping, feature masking, and edge dropping to improve
    the robustness of GNN models during training.

    Args:
        node_drop_rate (float): The probability of dropping a node.
        feature_mask_rate (float): The probability of masking a node feature.
        edge_drop_rate (float): The probability of dropping an edge.
    """
    def __init__(self, node_drop_rate=0.05, feature_mask_rate=0.05, edge_drop_rate=0.05):
        self.node_drop_rate = node_drop_rate
        self.feature_mask_rate = feature_mask_rate
        self.edge_drop_rate = edge_drop_rate
        print(f"GraphAugmentation initialized with: NodeDrop={node_drop_rate}, FeatMask={feature_mask_rate}, EdgeDrop={edge_drop_rate}")

    def __call__(self, data):
        data = data.clone()
        if data.num_nodes == 0: return data

        num_nodes = data.num_nodes
        if num_nodes > 1 and self.node_drop_rate > 0:
            num_to_drop = int(num_nodes * self.node_drop_rate)
            if num_to_drop > 0 and (num_nodes - num_to_drop > 0):
                nodes_to_keep = random.sample(range(num_nodes), num_nodes - num_to_drop)
                nodes_to_keep_mask = torch.tensor(nodes_to_keep, dtype=torch.long)
                data = data.subgraph(nodes_to_keep_mask)

        if data.num_nodes == 0: return data

        if self.feature_mask_rate > 0:
            num_nodes, num_features = data.x.size()
            mask = torch.rand(num_nodes, num_features, device=data.x.device) > self.feature_mask_rate
            data.x = data.x * mask.float()

        if self.edge_drop_rate > 0 and data.num_edges > 0:
            new_edge_index, edge_mask = dropout_edge(
                data.edge_index, p=self.edge_drop_rate, training=True
            )
            if 'edge_attr' in data and data.edge_attr is not None:
                new_edge_attr = data.edge_attr[edge_mask]
            else:
                new_edge_attr = None
            data.edge_index = new_edge_index
            data.edge_attr = new_edge_attr
            
        return data

class DualBranchTestDataset(Dataset):
    """
    A dataset wrapper for dual-branch models that require both image and graph inputs.

    It takes a visual and a structural dataset and aligns them, ensuring that
    each item returned contains a corresponding image-graph pair. The alignment
    is cached to speed up subsequent runs.

    Args:
        visual_dataset (InferenceJsonDataset): The dataset providing image data.
        structural_dataset (CharacterGraphDataset): The dataset providing graph data.
    """
    def __init__(self, visual_dataset: InferenceJsonDataset, structural_dataset: CharacterGraphDataset):
        self.visual_dataset = visual_dataset
        self.structural_dataset = structural_dataset
        
        assert self.visual_dataset.class_to_idx == self.structural_dataset.class_to_idx, \
            "Class-to-index maps must be identical between visual and structural datasets."
        
        print("\n--- Aligning visual and structural datasets ---")

        ds_names_str = '_'.join(sorted(self.visual_dataset.dataset_names))
        split = self.visual_dataset.split
        cache_filename = f"alignment_cache_{ds_names_str}_{split}.json"
        self.cache_path = Path(self.visual_dataset.json_path).parent / cache_filename

        if self.cache_path.exists():
            print(f"Found and loading cached alignment file: {self.cache_path}")
            with open(self.cache_path, 'r') as f:
                self.aligned_items = json.load(f)
        else:
            print("No alignment cache found. Performing alignment...")
            self._align_and_cache_data()

        self.img_path_to_idx = {path: i for i, (path, _) in enumerate(self.visual_dataset.image_list)}
        self.graph_path_to_idx = {path: i for i, (path, _) in enumerate(self.structural_dataset.graph_files)}
            
        print(f"Successfully loaded {len(self.aligned_items)} aligned items for dual-branch processing.")

    def _align_and_cache_data(self):
        stem_to_graph_path = {Path(p).stem: p for p, _ in self.structural_dataset.graph_files}
        
        self.aligned_items = []
        unmatched_images = 0
        
        for img_path, class_id_str in tqdm(self.visual_dataset.image_list, desc="Aligning items"):
            img_stem = Path(img_path).stem
            graph_path = stem_to_graph_path.get(img_stem)
            
            if graph_path:
                class_idx = self.visual_dataset.class_to_idx.get(class_id_str, -1)
                self.aligned_items.append({
                    "image_path": img_path,
                    "graph_path": str(graph_path),
                    "class_idx": class_idx
                })
            else:
                unmatched_images += 1
        
        if unmatched_images > 0:
            print(f"Warning: Could not find matching graph files for {unmatched_images} images. They will be excluded.")
        
        print(f"Saving alignment cache to: {self.cache_path}")
        try:
            with open(self.cache_path, 'w') as f:
                json.dump(self.aligned_items, f)
        except Exception as e:
            print(f"\nWarning: Could not write to alignment cache file {self.cache_path}. Error: {e}")

    def __len__(self):
        return len(self.aligned_items)

    def __getitem__(self, idx):
        item = self.aligned_items[idx]
        
        try:
            visual_idx = self.img_path_to_idx[item["image_path"]]
            structural_idx = self.graph_path_to_idx[item["graph_path"]]

            visual_data = self.visual_dataset[visual_idx]
            graph_data = self.structural_dataset.get(structural_idx)

            if visual_data is None or graph_data is None:
                return None

            image_tensor, _, label, _ = visual_data
            graph_data.y = label
            
            return image_tensor, graph_data, label
        except Exception as e:
            return None