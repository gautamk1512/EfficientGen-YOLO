#!/usr/bin/env python3
"""
YOLO Model Evaluation Script
Evaluates trained YOLO model performance on test dataset
"""

import os
import sys
import yaml
import torch
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report
import cv2
from tqdm import tqdm

def load_config(config_path="config/training_config.yaml"):
    """Load training configuration from YAML file"""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def load_model(model_path):
    """Load trained YOLO model"""
    if not Path(model_path).exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    return model

def evaluate_on_dataset(model, data_yaml_path, config):
    """Evaluate model on test dataset"""
    print("\nRunning model evaluation...")
    
    # Load dataset configuration
    with open(data_yaml_path, 'r') as file:
        data_config = yaml.safe_load(file)
    
    # Run validation
    val_config = config['validation']
    results = model.val(
        data=data_yaml_path,
        imgsz=config['data']['img_size'],
        batch=config['data']['batch_size'],
        conf=val_config['conf_threshold'],
        iou=val_config['iou_threshold'],
        max_det=val_config['max_det'],
        plots=True,
        save_txt=True,
        save_conf=True
    )
    
    return results

def calculate_detailed_metrics(model, test_images_path, test_labels_path, config):
    """Calculate detailed performance metrics"""
    print("\nCalculating detailed metrics...")
    
    test_images = list(Path(test_images_path).glob("*"))
    if not test_images:
        print(f"Warning: No test images found in {test_images_path}")
        return None
    
    val_config = config['validation']
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    total_predictions = 0
    total_ground_truth = 0
    
    confidence_scores = []
    iou_scores = []
    
    for img_path in tqdm(test_images, desc="Processing test images"):
        # Get corresponding label file
        label_path = Path(test_labels_path) / f"{img_path.stem}.txt"
        
        # Run inference
        results = model(str(img_path), conf=val_config['conf_threshold'], 
                       iou=val_config['iou_threshold'])
        
        # Get predictions
        predictions = []
        if len(results[0].boxes) > 0:
            for box in results[0].boxes:
                predictions.append({
                    'bbox': box.xyxy[0].cpu().numpy(),
                    'confidence': box.conf[0].cpu().numpy(),
                    'class': int(box.cls[0].cpu().numpy())
                })
                confidence_scores.append(float(box.conf[0].cpu().numpy()))
        
        # Get ground truth
        ground_truth = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # Convert YOLO format to absolute coordinates
                        img = cv2.imread(str(img_path))
                        h, w = img.shape[:2]
                        
                        class_id = int(parts[0])
                        x_center = float(parts[1]) * w
                        y_center = float(parts[2]) * h
                        width = float(parts[3]) * w
                        height = float(parts[4]) * h
                        
                        x1 = x_center - width / 2
                        y1 = y_center - height / 2
                        x2 = x_center + width / 2
                        y2 = y_center + height / 2
                        
                        ground_truth.append({
                            'bbox': np.array([x1, y1, x2, y2]),
                            'class': class_id
                        })
        
        total_predictions += len(predictions)
        total_ground_truth += len(ground_truth)
        
        # Calculate IoU and match predictions with ground truth
        matched_gt = set()
        for pred in predictions:
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(ground_truth):
                if gt_idx in matched_gt:
                    continue
                
                iou = calculate_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou and pred['class'] == gt['class']:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou > 0.5:  # IoU threshold for positive match
                true_positives += 1
                matched_gt.add(best_gt_idx)
                iou_scores.append(best_iou)
            else:
                false_positives += 1
        
        # Count unmatched ground truth as false negatives
        false_negatives += len(ground_truth) - len(matched_gt)
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    metrics = {
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'total_predictions': total_predictions,
        'total_ground_truth': total_ground_truth,
        'mean_confidence': np.mean(confidence_scores) if confidence_scores else 0,
        'mean_iou': np.mean(iou_scores) if iou_scores else 0,
        'confidence_scores': confidence_scores,
        'iou_scores': iou_scores
    }
    
    return metrics

def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two bounding boxes"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def create_evaluation_plots(metrics, results_dir):
    """Create evaluation plots and visualizations"""
    print("\nCreating evaluation plots...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create plots directory
    plots_dir = Path(results_dir) / "evaluation_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Confidence Score Distribution
    if metrics['confidence_scores']:
        plt.figure(figsize=(10, 6))
        plt.hist(metrics['confidence_scores'], bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title('Distribution of Confidence Scores')
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'confidence_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. IoU Score Distribution
    if metrics['iou_scores']:
        plt.figure(figsize=(10, 6))
        plt.hist(metrics['iou_scores'], bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('IoU Score')
        plt.ylabel('Frequency')
        plt.title('Distribution of IoU Scores')
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'iou_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Metrics Summary Bar Plot
    plt.figure(figsize=(12, 8))
    metrics_names = ['Precision', 'Recall', 'F1-Score', 'Mean IoU', 'Mean Confidence']
    metrics_values = [
        metrics['precision'],
        metrics['recall'],
        metrics['f1_score'],
        metrics['mean_iou'],
        metrics['mean_confidence']
    ]
    
    bars = plt.bar(metrics_names, metrics_values, alpha=0.7, edgecolor='black')
    plt.ylabel('Score')
    plt.title('Model Performance Metrics')
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, metrics_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plots_dir / 'metrics_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Confusion Matrix (simplified for object detection)
    plt.figure(figsize=(8, 6))
    cm_data = np.array([[metrics['true_positives'], metrics['false_negatives']],
                       [metrics['false_positives'], 0]])
    
    sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Positive', 'Predicted Negative'],
                yticklabels=['Actual Positive', 'Actual Negative'])
    plt.title('Detection Confusion Matrix')
    plt.tight_layout()
    plt.savefig(plots_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Evaluation plots saved to: {plots_dir}")

def save_evaluation_report(metrics, results_dir, model_path, data_config):
    """Save detailed evaluation report"""
    print("\nSaving evaluation report...")
    
    # Create evaluation report
    report = {
        'evaluation_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_path': str(model_path),
        'dataset_info': {
            'total_classes': data_config.get('nc', 1),
            'class_names': data_config.get('names', {})
        },
        'performance_metrics': {
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1_score': float(metrics['f1_score']),
            'mean_iou': float(metrics['mean_iou']),
            'mean_confidence': float(metrics['mean_confidence'])
        },
        'detection_counts': {
            'true_positives': int(metrics['true_positives']),
            'false_positives': int(metrics['false_positives']),
            'false_negatives': int(metrics['false_negatives']),
            'total_predictions': int(metrics['total_predictions']),
            'total_ground_truth': int(metrics['total_ground_truth'])
        }
    }
    
    # Save as YAML
    report_path = Path(results_dir) / "evaluation_report.yaml"
    with open(report_path, 'w') as file:
        yaml.dump(report, file, default_flow_style=False)
    
    # Save as CSV for easy analysis
    metrics_df = pd.DataFrame([
        {'Metric': 'Precision', 'Value': metrics['precision']},
        {'Metric': 'Recall', 'Value': metrics['recall']},
        {'Metric': 'F1-Score', 'Value': metrics['f1_score']},
        {'Metric': 'Mean IoU', 'Value': metrics['mean_iou']},
        {'Metric': 'Mean Confidence', 'Value': metrics['mean_confidence']}
    ])
    
    csv_path = Path(results_dir) / "evaluation_metrics.csv"
    metrics_df.to_csv(csv_path, index=False)
    
    print(f"Evaluation report saved to: {report_path}")
    print(f"Metrics CSV saved to: {csv_path}")
    
    return report

def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate YOLO Custom Model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model weights (.pt file)')
    parser.add_argument('--data', type=str, default='data/data.yaml',
                       help='Path to dataset configuration file')
    parser.add_argument('--config', type=str, default='config/training_config.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--output', type=str, default='results/evaluation',
                       help='Output directory for evaluation results')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("YOLO Model Evaluation")
    print("License Plate Recognition")
    print("=" * 80)
    
    # Load configuration
    try:
        config = load_config(args.config)
        print(f"Configuration loaded from: {args.config}")
    except Exception as e:
        print(f"Error loading configuration: {str(e)}")
        sys.exit(1)
    
    # Load dataset configuration
    try:
        with open(args.data, 'r') as file:
            data_config = yaml.safe_load(file)
        print(f"Dataset configuration loaded from: {args.data}")
    except Exception as e:
        print(f"Error loading dataset configuration: {str(e)}")
        sys.exit(1)
    
    # Load model
    model = load_model(args.model)
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run evaluation
    print("\nStarting model evaluation...")
    results = evaluate_on_dataset(model, args.data, config)
    
    # Calculate detailed metrics if test data is available
    test_images_path = Path(data_config['path']) / 'images' / 'test'
    test_labels_path = Path(data_config['path']) / 'labels' / 'test'
    
    detailed_metrics = None
    if test_images_path.exists() and test_labels_path.exists():
        detailed_metrics = calculate_detailed_metrics(
            model, test_images_path, test_labels_path, config
        )
    
    # Create visualizations
    if detailed_metrics:
        create_evaluation_plots(detailed_metrics, output_dir)
        
        # Save evaluation report
        report = save_evaluation_report(detailed_metrics, output_dir, args.model, data_config)
        
        # Print summary
        print("\n" + "=" * 80)
        print("EVALUATION COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Model: {args.model}")
        print(f"Results saved to: {output_dir}")
        print("\nPerformance Summary:")
        print(f"  Precision: {detailed_metrics['precision']:.3f}")
        print(f"  Recall: {detailed_metrics['recall']:.3f}")
        print(f"  F1-Score: {detailed_metrics['f1_score']:.3f}")
        print(f"  Mean IoU: {detailed_metrics['mean_iou']:.3f}")
        print(f"  Mean Confidence: {detailed_metrics['mean_confidence']:.3f}")
        print("\nDetection Counts:")
        print(f"  True Positives: {detailed_metrics['true_positives']}")
        print(f"  False Positives: {detailed_metrics['false_positives']}")
        print(f"  False Negatives: {detailed_metrics['false_negatives']}")
        print("=" * 80)
    else:
        print("\nBasic evaluation completed. For detailed metrics, ensure test data is available.")
        print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    main()