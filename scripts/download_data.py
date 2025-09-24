#!/usr/bin/env python3
"""
Data Download Script for YOLO Custom Model Training
Downloads license plate recognition dataset from Roboflow
"""

import os
import sys
import yaml
from pathlib import Path
from roboflow import Roboflow
import shutil

def load_config(config_path="config/training_config.yaml"):
    """Load training configuration from YAML file"""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def download_roboflow_dataset(api_key, workspace, project, version, format_type="yolov11"):
    """
    Download dataset from Roboflow
    
    Args:
        api_key (str): Roboflow API key
        workspace (str): Roboflow workspace name
        project (str): Project name
        version (int): Dataset version
        format_type (str): Export format (default: yolov11)
    
    Returns:
        str: Path to downloaded dataset
    """
    try:
        print(f"Initializing Roboflow with API key...")
        rf = Roboflow(api_key=api_key)
        
        print(f"Accessing workspace: {workspace}")
        project_obj = rf.workspace(workspace).project(project)
        
        print(f"Getting version {version} of the dataset...")
        version_obj = project_obj.version(version)
        
        print(f"Downloading dataset in {format_type} format...")
        dataset = version_obj.download(format_type)
        
        print(f"Dataset downloaded successfully to: {dataset.location}")
        return dataset.location
        
    except Exception as e:
        print(f"Error downloading dataset: {str(e)}")
        sys.exit(1)

def organize_dataset(dataset_path, target_dir="data"):
    """
    Organize downloaded dataset into proper structure
    
    Args:
        dataset_path (str): Path to downloaded dataset
        target_dir (str): Target directory for organized dataset
    """
    try:
        # Create target directory structure
        target_path = Path(target_dir)
        target_path.mkdir(exist_ok=True)
        
        # Create subdirectories
        (target_path / "images" / "train").mkdir(parents=True, exist_ok=True)
        (target_path / "images" / "val").mkdir(parents=True, exist_ok=True)
        (target_path / "images" / "test").mkdir(parents=True, exist_ok=True)
        (target_path / "labels" / "train").mkdir(parents=True, exist_ok=True)
        (target_path / "labels" / "val").mkdir(parents=True, exist_ok=True)
        (target_path / "labels" / "test").mkdir(parents=True, exist_ok=True)
        
        dataset_source = Path(dataset_path)
        
        # Copy files to organized structure
        for split in ['train', 'valid', 'test']:
            split_dir = dataset_source / split
            if split_dir.exists():
                target_split = 'val' if split == 'valid' else split
                
                # Copy images
                images_source = split_dir / "images"
                if images_source.exists():
                    for img_file in images_source.glob("*"):
                        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                            shutil.copy2(img_file, target_path / "images" / target_split / img_file.name)
                
                # Copy labels
                labels_source = split_dir / "labels"
                if labels_source.exists():
                    for label_file in labels_source.glob("*.txt"):
                        shutil.copy2(label_file, target_path / "labels" / target_split / label_file.name)
        
        # Copy data.yaml if it exists
        data_yaml = dataset_source / "data.yaml"
        if data_yaml.exists():
            shutil.copy2(data_yaml, target_path / "data.yaml")
        
        print(f"Dataset organized successfully in: {target_path.absolute()}")
        return str(target_path.absolute())
        
    except Exception as e:
        print(f"Error organizing dataset: {str(e)}")
        sys.exit(1)

def create_dataset_yaml(dataset_path, config):
    """
    Create or update data.yaml file for YOLO training
    
    Args:
        dataset_path (str): Path to organized dataset
        config (dict): Training configuration
    """
    try:
        dataset_config = {
            'path': str(Path(dataset_path).absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': config['model']['nc'],
            'names': config['class_names']
        }
        
        yaml_path = Path(dataset_path) / "data.yaml"
        with open(yaml_path, 'w') as file:
            yaml.dump(dataset_config, file, default_flow_style=False)
        
        print(f"Dataset configuration saved to: {yaml_path}")
        return str(yaml_path)
        
    except Exception as e:
        print(f"Error creating dataset YAML: {str(e)}")
        sys.exit(1)

def main():
    """Main function to download and organize dataset"""
    print("=" * 60)
    print("YOLO Custom Model - Dataset Download Script")
    print("=" * 60)
    
    # Load configuration
    try:
        config = load_config()
        print("Configuration loaded successfully")
    except Exception as e:
        print(f"Error loading configuration: {str(e)}")
        sys.exit(1)
    
    # Roboflow dataset parameters
    API_KEY = "S2bCs3VCgokdjo4RgDir"
    WORKSPACE = "roboflow-universe-projects"
    PROJECT = "license-plate-recognition-rxg4e"
    VERSION = 11
    
    print(f"\nDownloading dataset:")
    print(f"  Workspace: {WORKSPACE}")
    print(f"  Project: {PROJECT}")
    print(f"  Version: {VERSION}")
    print(f"  Format: yolov11")
    
    # Download dataset
    dataset_path = download_roboflow_dataset(
        api_key=API_KEY,
        workspace=WORKSPACE,
        project=PROJECT,
        version=VERSION,
        format_type="yolov11"
    )
    
    # Organize dataset
    print("\nOrganizing dataset...")
    organized_path = organize_dataset(dataset_path, "data")
    
    # Create dataset YAML
    print("\nCreating dataset configuration...")
    yaml_path = create_dataset_yaml(organized_path, config)
    
    print("\n" + "=" * 60)
    print("Dataset download and organization completed successfully!")
    print(f"Dataset location: {organized_path}")
    print(f"Dataset config: {yaml_path}")
    print("=" * 60)
    
    # Display dataset statistics
    try:
        data_path = Path(organized_path)
        train_images = len(list((data_path / "images" / "train").glob("*")))
        val_images = len(list((data_path / "images" / "val").glob("*")))
        test_images = len(list((data_path / "images" / "test").glob("*")))
        
        print(f"\nDataset Statistics:")
        print(f"  Training images: {train_images}")
        print(f"  Validation images: {val_images}")
        print(f"  Test images: {test_images}")
        print(f"  Total images: {train_images + val_images + test_images}")
        
    except Exception as e:
        print(f"Could not calculate dataset statistics: {str(e)}")

if __name__ == "__main__":
    main()