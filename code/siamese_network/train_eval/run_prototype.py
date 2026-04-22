import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import defaultdict
import json
from pathlib import Path
import argparse
from PIL import Image
import torchvision.transforms as transforms
from code.siamese_network.modeling.model import HybridSSN, PrototypicalHybridSSN
from code.siamese_network.data_handling.dataset import InferenceJsonDataset

def run_prototypical_evaluation(config):
    """
    Loads a trained model, builds a prototype gallery, and evaluates its
    Top-1 and Top-5 classification accuracy on a test set.

    Args:
        config (dict): A configuration dictionary with paths and parameters.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading trained HybridSSN model from: {config['model_save_path']}")
    trained_model = HybridSSN()
    trained_model.load_state_dict(torch.load(config['model_save_path'], map_location=device))
    
    proto_net = PrototypicalHybridSSN(trained_model)

    print("\nLoading training data to build prototype gallery...")
    train_dataset = InferenceJsonDataset(
        json_path=config['json_path'],
        dataset_name=config['dataset_name'],
        split='train',
        image_size=config['img_size']
    )
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)

    proto_net.create_prototype_gallery(train_loader, device)

    print("\nLoading test data for evaluation...")
    test_dataset = InferenceJsonDataset(
        json_path=config['json_path'],
        dataset_name=config['dataset_name'],
        split='test',
        image_size=config['img_size'],
        class_to_idx=proto_net.class_to_idx
    )
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)

    top1_correct = 0
    top5_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, _, class_indices, _ in tqdm(test_loader, desc="Evaluating Prototypical Network"):
            images = images.to(device)
            class_indices = class_indices.to(device)

            scores, prototype_class_ids = proto_net(images)
            _, top5_indices = torch.topk(scores, 5, dim=1)
            top1_pred_indices = top5_indices[:, 0]
            
            prototype_map = {proto_net.class_to_idx[cid]: i for i, cid in enumerate(prototype_class_ids)}
            target_proto_indices = torch.tensor([prototype_map.get(ci.item(), -1) for ci in class_indices], device=device)

            top1_correct += (top1_pred_indices == target_proto_indices).sum().item()

            for i in range(images.shape[0]):
                if target_proto_indices[i] in top5_indices[i]:
                    top5_correct += 1
            
            total_samples += images.shape[0]

    top1_accuracy = (top1_correct / total_samples) * 100
    top5_accuracy = (top5_correct / total_samples) * 100

    print("\n--- Prototypical Evaluation Finished ---")
    print(f"Top-1 Accuracy: {top1_accuracy:.2f}%")
    print(f"Top-5 Accuracy: {top5_accuracy:.2f}%")

def load_and_preprocess_image(image_path, image_size):
    """
    Loads and preprocesses a single image from a file path.

    Args:
        image_path (str or Path): The path to the image file.
        image_size (tuple): The target size (height, width) for the image.

    Returns:
        torch.Tensor or None: The preprocessed image tensor with a batch dimension,
                              or None if the file is not found.
    """
    preprocess = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    try:
        img = Image.open(image_path)
        img_tensor = preprocess(img)
        return img_tensor.unsqueeze(0)
    except FileNotFoundError:
        print(f"Error: Query image not found at {image_path}")
        return None

def run_single_image_prediction(config):
    """
    Loads a model, builds prototypes, and classifies a single query image,
    displaying the top 5 predictions.

    Args:
        config (dict): A configuration dictionary with paths and parameters.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading trained HybridSSN model from: {config['model_save_path']}")
    trained_model = HybridSSN()
    trained_model.load_state_dict(torch.load(config['model_save_path'], map_location=device))
    
    proto_net = PrototypicalHybridSSN(trained_model)

    print("\nLoading training data to build prototype gallery...")
    train_dataset = InferenceJsonDataset(
        json_path=config['json_path'],
        dataset_name=config['dataset_name'],
        split='train',
        image_size=config['img_size']
    )
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)

    proto_net.create_prototype_gallery(train_loader, device)
    print(f"\nProcessing query image: {config['query_img_path']}")
    query_tensor = load_and_preprocess_image(config['query_img_path'], config['img_size'])
    
    if query_tensor is None:
        return

    with torch.no_grad():
        scores, prototype_class_ids = proto_net(query_tensor)
        top5_scores, top5_indices = torch.topk(scores.squeeze(), 5)

    print("\n--- Top 5 Predictions ---")
    for i in range(5):
        score = top5_scores[i].item()
        proto_index = top5_indices[i].item()
        predicted_class_id = prototype_class_ids[proto_index]
        
        print(f"{i+1}. Class: {predicted_class_id:<15} | Similarity Score: {score:.4f}")

if __name__ == "__main__":
    """
    This script provides two modes for using a trained prototypical network:
    1. 'evaluate': Performs a full evaluation on the test set, reporting Top-1 and Top-5 accuracy.
    2. 'predict': Classifies a single query image and prints the top 5 most similar classes.
    """
    parser = argparse.ArgumentParser(description="Run prototypical evaluation on a trained HybridSSN model.")
    parser.add_argument(
        '--mode',
        type=str,
        default='evaluate',
        choices=['evaluate', 'predict'],
        help="Choose 'evaluate' for full test set evaluation or 'predict' for single image prediction."
    )
    parser.add_argument(
        '--model_path', 
        type=str, 
        default="output/hybrid_ssn_model.pth",
        help="Path to the trained .pth model file."
    )
    parser.add_argument(
        '--query_img_path', 
        type=str, 
        default="data/processed/jgw_hust_obc_deciphered/0001/Y_0001_60BB6.jpg",
        help="Path to the query image."
    )
    args = parser.parse_args()

    root = Path(args.model_path).resolve().parents[1]

    config = {
        "json_path": root / "reproducibility" / "data_split.json",
        "dataset_name": ["jgw_hust_obc_deciphered", "cuneiform_cdli"],
        "img_size": (105, 105),
        "batch_size": 64,
        "model_save_path": args.model_path,
        "query_img_path": args.query_img_path
    }

    if args.mode == 'evaluate':
        run_prototypical_evaluation(config)
    elif args.mode == 'predict':
        run_single_image_prediction(config)