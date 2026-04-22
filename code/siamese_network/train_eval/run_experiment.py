import argparse
from pathlib import Path
from code.siamese_network.train_eval.train_framework import TripletTrainer, SSNTrainer, ContrastiveTrainer, HybridSSNTrainer

def find_project_root(marker='code'):
    """
    Robustly finds the project root directory by searching upwards for a marker folder.

    Args:
        marker (str): The name of a folder that indicates the project root.

    Returns:
        Path: The path to the project root directory.

    Raises:
        FileNotFoundError: If the project root cannot be located.
    """
    current_path = Path.cwd()
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(f"Could not find project root containing '{marker}' folder.")

def get_config(model_choice):
    """
    Generates and returns the configuration dictionary for a given model choice.

    This function centralizes all hyperparameters and paths for different
    training experiments, making them easy to manage and reproduce.

    Args:
        model_choice (str): The name of the model experiment to configure.

    Returns:
        dict: A dictionary containing all necessary configuration parameters.

    Raises:
        ValueError: If the model_choice is not recognized.
    """
    root = find_project_root()
    config = {
        "exp_name": model_choice,
        "model_name": model_choice,
        "data": {
            "json_path": root / "reproducibility" / "data_split.json",
            "dataset_name": ["jgw_hust_obc_deciphered", "cuneiform_cdli"],
            "img_size": (105, 105)
        },
        "output": {
            "model_save_path": root / "output" / f"{model_choice}_model.pth"
        }
    }

    if model_choice == 'ssn' or model_choice == 'hybrid_ssn':
        config['training'] = {
            "epochs": 80, "batch_size": 16, "learning_rate": 1e-5,
            "loss_a": 0.95, "loss_b": 0.05, "weight_decay": 5e-5,
            "grad_clip": 1.0, "hard_mining_start_epoch": 20, "patience": 10,
            "warmup_epochs": 5
        }
        if model_choice == 'hybrid_ssn':
            config['training']['batch_size'] = 12
            config['pretrained_visual_path'] = root / "models" / "ssn" / "ssn_model.pth" 

    elif model_choice in ['msb_triplet', 'cnn_triplet', 'resnet_triplet']:
        config['training'] = {
            "epochs": 40, "batch_size": 16, "learning_rate": 1e-4,
            "loss_margin": 1.5, "weight_decay": 5e-5,
            "grad_clip": 1.0, "patience": 10
        }
        if model_choice == 'resnet_triplet':
            config['data']['img_size'] = (224, 224)
            
    elif model_choice in ['cnn_contrastive', 'resnet_contrastive']:
        config['training'] = {
            "epochs": 40, "batch_size": 16, "learning_rate": 1e-4,
            "loss_margin": 2.0, 
            "weight_decay": 5e-5,
            "grad_clip": 1.0, "patience": 10
        }
        if model_choice == 'resnet_contrastive':
            config['data']['img_size'] = (224, 224)
    else:
        raise ValueError(f"Invalid model choice: {model_choice}")
    return config

if __name__ == "__main__":
    """
    This script serves as the main entry point for running various Siamese network
    training experiments. It uses a command-line argument to select a model,
    retrieves its corresponding configuration, and launches the appropriate trainer.
    """
    parser = argparse.ArgumentParser(description="Train a Siamese Network model.")
    parser.add_argument(
        '--model', 
        type=str, 
        required=True, 
        choices=[
            'ssn', 'msb_triplet', 'cnn_triplet', 'resnet_triplet',
            'cnn_contrastive', 'resnet_contrastive', 'hybrid_ssn'
        ],
        help="The model architecture to train."
    )
    args = parser.parse_args()

    config = get_config(args.model)

    if args.model == 'ssn':
        trainer = SSNTrainer(config)
    elif args.model == 'hybrid_ssn':
        trainer = HybridSSNTrainer(config)
    elif args.model in ['msb_triplet', 'cnn_triplet', 'resnet_triplet']:
        trainer = TripletTrainer(config)
    elif args.model in ['cnn_contrastive', 'resnet_contrastive']:
        trainer = ContrastiveTrainer(config)
    else:
        raise ValueError("Trainer for the selected model is not implemented.")

    trainer.run()