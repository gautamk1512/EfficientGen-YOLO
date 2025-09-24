#!/usr/bin/env python3
"""
YOLO Custom Model Training Script
Trains a custom YOLOv11 model for license plate recognition
"""

import os
import sys
import yaml
import torch
import argparse
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import matplotlib.pyplot as plt
import pandas as pd

def load_config(config_path="config/training_config.yaml"):
    """Load training configuration from YAML file"""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def setup_directories(config):
    """Create necessary directories for training"""
    paths = config['paths']
    
    directories = [
        paths['project_dir'],
        paths['weights_dir'],
        paths['results_dir'],
        paths['logs_dir']
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Directory created/verified: {directory}")

def check_dataset(data_yaml_path):
    """Verify dataset exists and is properly formatted"""
    if not Path(data_yaml_path).exists():
        print(f"Error: Dataset configuration file not found: {data_yaml_path}")
        print("Please run 'python scripts/download_data.py' first to download the dataset.")
        sys.exit(1)
    
    with open(data_yaml_path, 'r') as file:
        data_config = yaml.safe_load(file)
    
    # Check if required paths exist
    dataset_path = Path(data_config['path'])
    train_path = dataset_path / data_config['train']
    val_path = dataset_path / data_config['val']
    
    if not train_path.exists():
        print(f"Error: Training images directory not found: {train_path}")
        sys.exit(1)
    
    if not val_path.exists():
        print(f"Error: Validation images directory not found: {val_path}")
        sys.exit(1)
    
    # Count images
    train_images = len(list(train_path.glob("*")))
    val_images = len(list(val_path.glob("*")))
    
    print(f"Dataset verification successful:")
    print(f"  Training images: {train_images}")
    print(f"  Validation images: {val_images}")
    print(f"  Classes: {data_config['nc']}")
    
    return data_config

def setup_model(config):
    """Initialize YOLO model"""
    model_name = config['model']['name']
    pretrained = config['model']['pretrained']
    
    print(f"Model: {model_name}")
    print(f"Pretrained: {pretrained}")
    
    if pretrained:
        print(f"Loading pretrained {model_name} model...")
        print(f"This will automatically download the model if not found locally...")
        # Use the model name with .pt extension - YOLO will automatically download if needed
        model = YOLO(f"{model_name}.pt")
    else:
        print(f"Creating {model_name} model from scratch...")
        model = YOLO(f"{model_name}.yaml")
    
    return model

def train_model(model, config, data_yaml_path, experiment_name=None):
    """Train the YOLO model"""
    if experiment_name is None:
        experiment_name = f"license_plate_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Training parameters
    train_params = {
        'data': data_yaml_path,
        'epochs': config['training']['epochs'],
        'imgsz': config['data']['img_size'],
        'batch': config['data']['batch_size'],
        'workers': config['data']['workers'],
        'project': config['paths']['project_dir'],
        'name': experiment_name,
        'patience': config['training']['patience'],
        'save_period': config['training']['save_period'],
        
        # Optimizer settings
        'optimizer': config['training']['optimizer'],
        'lr0': config['training']['lr0'],
        'lrf': config['training']['lrf'],
        'momentum': config['training']['momentum'],
        'weight_decay': config['training']['weight_decay'],
        'warmup_epochs': config['training']['warmup_epochs'],
        'warmup_momentum': config['training']['warmup_momentum'],
        'warmup_bias_lr': config['training']['warmup_bias_lr'],
        
        # Loss weights
        'box': config['training']['box'],
        'cls': config['training']['cls'],
        'dfl': config['training']['dfl'],
        
        # Augmentation
        'hsv_h': config['augmentation']['hsv_h'],
        'hsv_s': config['augmentation']['hsv_s'],
        'hsv_v': config['augmentation']['hsv_v'],
        'degrees': config['augmentation']['degrees'],
        'translate': config['augmentation']['translate'],
        'scale': config['augmentation']['scale'],
        'shear': config['augmentation']['shear'],
        'perspective': config['augmentation']['perspective'],
        'flipud': config['augmentation']['flipud'],
        'fliplr': config['augmentation']['fliplr'],
        'mosaic': config['augmentation']['mosaic'],
        'mixup': config['augmentation']['mixup'],
        'copy_paste': config['augmentation']['copy_paste'],
        
        # Hardware
        'device': config['hardware']['device'],
        'amp': config['hardware']['amp'],
        
        # Logging
        'plots': config['logging']['plots'],
        'save_txt': config['logging']['save_txt'],
        'save_conf': config['logging']['save_conf']
    }
    
    print(f"\nStarting training with parameters:")
    for key, value in train_params.items():
        print(f"  {key}: {value}")
    
    print(f"\nTraining started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Start training
    results = model.train(**train_params)
    
    print("=" * 80)
    print(f"Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return results, experiment_name

def save_training_summary(results, config, experiment_name, data_config):
    """Save training summary and results"""
    try:
        # Create results directory
        results_dir = Path(config['paths']['results_dir']) / experiment_name
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save training configuration
        config_path = results_dir / "training_config.yaml"
        with open(config_path, 'w') as file:
            yaml.dump(config, file, default_flow_style=False)
        
        # Save dataset configuration
        data_config_path = results_dir / "data_config.yaml"
        with open(data_config_path, 'w') as file:
            yaml.dump(data_config, file, default_flow_style=False)
        
        # Save training summary
        summary = {
            'experiment_name': experiment_name,
            'training_completed': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_name': config['model']['name'],
            'epochs_trained': config['training']['epochs'],
            'dataset_classes': data_config['nc'],
            'image_size': config['data']['img_size'],
            'batch_size': config['data']['batch_size']
        }
        
        summary_path = results_dir / "training_summary.yaml"
        with open(summary_path, 'w') as file:
            yaml.dump(summary, file, default_flow_style=False)
        
        print(f"\nTraining summary saved to: {results_dir}")
        print(f"  Configuration: {config_path}")
        print(f"  Dataset config: {data_config_path}")
        print(f"  Summary: {summary_path}")
        
    except Exception as e:
        print(f"Warning: Could not save training summary: {str(e)}")

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train YOLO Custom Model')
    parser.add_argument('--config', type=str, default='config/training_config.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--data', type=str, default='data/data.yaml',
                       help='Path to dataset configuration file')
    parser.add_argument('--name', type=str, default=None,
                       help='Experiment name (default: auto-generated)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume training from checkpoint')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("YOLO Custom Model Training")
    print("License Plate Recognition")
    print("=" * 80)
    
    # Load configuration
    try:
        config = load_config(args.config)
        print(f"Configuration loaded from: {args.config}")
    except Exception as e:
        print(f"Error loading configuration: {str(e)}")
        sys.exit(1)
    
    # Setup directories
    print("\nSetting up directories...")
    setup_directories(config)
    
    # Check dataset
    print("\nVerifying dataset...")
    data_config = check_dataset(args.data)
    
    # Setup model
    print("\nInitializing model...")
    model = setup_model(config)
    
    # Display system information
    print(f"\nSystem Information:")
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device: {torch.cuda.get_device_name()}")
        print(f"  CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Resume training if specified
    if args.resume:
        print(f"\nResuming training from: {args.resume}")
        model = YOLO(args.resume)
    
    # Start training
    print("\nStarting training...")
    results, experiment_name = train_model(model, config, args.data, args.name)
    
    # Save training summary
    print("\nSaving training summary...")
    save_training_summary(results, config, experiment_name, data_config)
    
    # Final model path
    final_model_path = Path(config['paths']['project_dir']) / experiment_name / "weights" / "best.pt"
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"Experiment name: {experiment_name}")
    print(f"Best model saved to: {final_model_path}")
    print(f"Results directory: {Path(config['paths']['project_dir']) / experiment_name}")
    print("\nNext steps:")
    print("1. Evaluate the model: python scripts/evaluate_model.py")
    print("2. Run inference: python scripts/inference.py")
    print("=" * 80)

if __name__ == "__main__":
    main()