#!/usr/bin/env python3
"""
YOLO Model Inference Script
Runs inference on images using trained YOLO model for license plate detection
"""

import os
import sys
import yaml
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import json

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

def run_inference_single(model, image_path, config, save_results=True, output_dir="results/inference"):
    """Run inference on a single image"""
    if not Path(image_path).exists():
        print(f"Error: Image file not found: {image_path}")
        return None
    
    # Load validation config
    val_config = config['validation']
    
    # Run inference
    results = model(
        image_path,
        conf=val_config['conf_threshold'],
        iou=val_config['iou_threshold'],
        max_det=val_config['max_det']
    )
    
    # Process results
    result = results[0]
    detections = []
    
    if len(result.boxes) > 0:
        for box in result.boxes:
            detection = {
                'bbox': box.xyxy[0].cpu().numpy().tolist(),
                'confidence': float(box.conf[0].cpu().numpy()),
                'class': int(box.cls[0].cpu().numpy()),
                'class_name': result.names[int(box.cls[0].cpu().numpy())]
            }
            detections.append(detection)
    
    # Save results if requested
    if save_results:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save annotated image
        annotated_img = result.plot()
        img_name = Path(image_path).stem
        cv2.imwrite(str(output_path / f"{img_name}_detected.jpg"), annotated_img)
        
        # Save detection results as JSON
        detection_data = {
            'image_path': str(image_path),
            'timestamp': datetime.now().isoformat(),
            'model_config': {
                'conf_threshold': val_config['conf_threshold'],
                'iou_threshold': val_config['iou_threshold']
            },
            'detections': detections
        }
        
        with open(output_path / f"{img_name}_detections.json", 'w') as f:
            json.dump(detection_data, f, indent=2)
    
    return detections, result

def run_inference_batch(model, images_dir, config, output_dir="results/inference"):
    """Run inference on a batch of images"""
    images_path = Path(images_dir)
    if not images_path.exists():
        print(f"Error: Images directory not found: {images_dir}")
        return None
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_path.glob(f"*{ext}"))
        image_files.extend(images_path.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No image files found in: {images_dir}")
        return None
    
    print(f"Found {len(image_files)} images to process")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each image
    all_results = []
    val_config = config['validation']
    
    for i, img_path in enumerate(image_files, 1):
        print(f"Processing image {i}/{len(image_files)}: {img_path.name}")
        
        try:
            # Run inference
            results = model(
                str(img_path),
                conf=val_config['conf_threshold'],
                iou=val_config['iou_threshold'],
                max_det=val_config['max_det']
            )
            
            result = results[0]
            detections = []
            
            if len(result.boxes) > 0:
                for box in result.boxes:
                    detection = {
                        'bbox': box.xyxy[0].cpu().numpy().tolist(),
                        'confidence': float(box.conf[0].cpu().numpy()),
                        'class': int(box.cls[0].cpu().numpy()),
                        'class_name': result.names[int(box.cls[0].cpu().numpy())]
                    }
                    detections.append(detection)
            
            # Save annotated image
            annotated_img = result.plot()
            img_name = img_path.stem
            cv2.imwrite(str(output_path / f"{img_name}_detected.jpg"), annotated_img)
            
            # Store results
            image_result = {
                'image_path': str(img_path),
                'image_name': img_path.name,
                'detections_count': len(detections),
                'detections': detections
            }
            all_results.append(image_result)
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {str(e)}")
            continue
    
    # Save batch results
    batch_results = {
        'batch_info': {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(image_files),
            'processed_images': len(all_results),
            'model_config': {
                'conf_threshold': val_config['conf_threshold'],
                'iou_threshold': val_config['iou_threshold']
            }
        },
        'results': all_results
    }
    
    with open(output_path / "batch_results.json", 'w') as f:
        json.dump(batch_results, f, indent=2)
    
    # Create summary report
    create_batch_summary(batch_results, output_path)
    
    return batch_results

def create_batch_summary(batch_results, output_dir):
    """Create a summary report for batch inference"""
    results = batch_results['results']
    
    # Calculate statistics
    total_detections = sum(r['detections_count'] for r in results)
    images_with_detections = sum(1 for r in results if r['detections_count'] > 0)
    detection_rate = images_with_detections / len(results) if results else 0
    
    # Confidence statistics
    all_confidences = []
    for result in results:
        for detection in result['detections']:
            all_confidences.append(detection['confidence'])
    
    confidence_stats = {
        'mean': np.mean(all_confidences) if all_confidences else 0,
        'std': np.std(all_confidences) if all_confidences else 0,
        'min': np.min(all_confidences) if all_confidences else 0,
        'max': np.max(all_confidences) if all_confidences else 0
    }
    
    # Create summary
    summary = {
        'summary_statistics': {
            'total_images_processed': len(results),
            'total_detections': total_detections,
            'images_with_detections': images_with_detections,
            'detection_rate': detection_rate,
            'average_detections_per_image': total_detections / len(results) if results else 0
        },
        'confidence_statistics': confidence_stats,
        'processing_timestamp': datetime.now().isoformat()
    }
    
    # Save summary
    with open(output_dir / "inference_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Create visualization
    if all_confidences:
        plt.figure(figsize=(12, 8))
        
        # Subplot 1: Confidence distribution
        plt.subplot(2, 2, 1)
        plt.hist(all_confidences, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title('Distribution of Confidence Scores')
        plt.grid(True, alpha=0.3)
        
        # Subplot 2: Detections per image
        detections_per_image = [r['detections_count'] for r in results]
        plt.subplot(2, 2, 2)
        plt.hist(detections_per_image, bins=max(1, max(detections_per_image)), 
                alpha=0.7, edgecolor='black')
        plt.xlabel('Number of Detections')
        plt.ylabel('Number of Images')
        plt.title('Detections per Image Distribution')
        plt.grid(True, alpha=0.3)
        
        # Subplot 3: Detection rate pie chart
        plt.subplot(2, 2, 3)
        labels = ['Images with Detections', 'Images without Detections']
        sizes = [images_with_detections, len(results) - images_with_detections]
        colors = ['lightgreen', 'lightcoral']
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('Detection Rate')
        
        # Subplot 4: Summary statistics text
        plt.subplot(2, 2, 4)
        plt.axis('off')
        summary_text = f"""
        Summary Statistics:
        
        Total Images: {len(results)}
        Total Detections: {total_detections}
        Detection Rate: {detection_rate:.1%}
        
        Confidence Statistics:
        Mean: {confidence_stats['mean']:.3f}
        Std: {confidence_stats['std']:.3f}
        Min: {confidence_stats['min']:.3f}
        Max: {confidence_stats['max']:.3f}
        """
        plt.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center')
        
        plt.tight_layout()
        plt.savefig(output_dir / "inference_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"\nBatch Summary:")
    print(f"  Total images processed: {len(results)}")
    print(f"  Total detections: {total_detections}")
    print(f"  Images with detections: {images_with_detections}")
    print(f"  Detection rate: {detection_rate:.1%}")
    if all_confidences:
        print(f"  Mean confidence: {confidence_stats['mean']:.3f}")

def run_inference_video(model, video_path, config, output_dir="results/inference"):
    """Run inference on a video file"""
    if not Path(video_path).exists():
        print(f"Error: Video file not found: {video_path}")
        return None
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return None
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Setup video writer
    video_name = Path(video_path).stem
    output_video_path = output_path / f"{video_name}_detected.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    # Process video frame by frame
    val_config = config['validation']
    frame_results = []
    frame_count = 0
    
    print(f"Processing video frames...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        if frame_count % 30 == 0:  # Print progress every 30 frames
            print(f"Processed {frame_count}/{total_frames} frames")
        
        # Run inference on frame
        results = model(
            frame,
            conf=val_config['conf_threshold'],
            iou=val_config['iou_threshold'],
            max_det=val_config['max_det']
        )
        
        # Get annotated frame
        annotated_frame = results[0].plot()
        
        # Write frame to output video
        out.write(annotated_frame)
        
        # Store frame results
        detections = []
        if len(results[0].boxes) > 0:
            for box in results[0].boxes:
                detection = {
                    'bbox': box.xyxy[0].cpu().numpy().tolist(),
                    'confidence': float(box.conf[0].cpu().numpy()),
                    'class': int(box.cls[0].cpu().numpy())
                }
                detections.append(detection)
        
        frame_results.append({
            'frame_number': frame_count,
            'detections_count': len(detections),
            'detections': detections
        })
    
    # Clean up
    cap.release()
    out.release()
    
    # Save frame results
    video_results = {
        'video_info': {
            'input_path': str(video_path),
            'output_path': str(output_video_path),
            'fps': fps,
            'resolution': f"{width}x{height}",
            'total_frames': total_frames,
            'processing_timestamp': datetime.now().isoformat()
        },
        'frame_results': frame_results
    }
    
    with open(output_path / f"{video_name}_video_results.json", 'w') as f:
        json.dump(video_results, f, indent=2)
    
    print(f"\nVideo processing completed!")
    print(f"Output video saved to: {output_video_path}")
    print(f"Results saved to: {output_path / f'{video_name}_video_results.json'}")
    
    return video_results

def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description='Run YOLO Model Inference')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model weights (.pt file)')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to image, directory of images, or video file')
    parser.add_argument('--config', type=str, default='config/training_config.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--output', type=str, default='results/inference',
                       help='Output directory for results')
    parser.add_argument('--conf', type=float, default=None,
                       help='Confidence threshold (overrides config)')
    parser.add_argument('--iou', type=float, default=None,
                       help='IoU threshold (overrides config)')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("YOLO Model Inference")
    print("License Plate Recognition")
    print("=" * 80)
    
    # Load configuration
    try:
        config = load_config(args.config)
        print(f"Configuration loaded from: {args.config}")
        
        # Override thresholds if provided
        if args.conf is not None:
            config['validation']['conf_threshold'] = args.conf
            print(f"Confidence threshold overridden to: {args.conf}")
        
        if args.iou is not None:
            config['validation']['iou_threshold'] = args.iou
            print(f"IoU threshold overridden to: {args.iou}")
            
    except Exception as e:
        print(f"Error loading configuration: {str(e)}")
        sys.exit(1)
    
    # Load model
    model = load_model(args.model)
    
    # Determine source type and run appropriate inference
    source_path = Path(args.source)
    
    if source_path.is_file():
        # Check if it's a video file
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
        if source_path.suffix.lower() in video_extensions:
            print(f"\nRunning inference on video: {source_path}")
            results = run_inference_video(model, source_path, config, args.output)
        else:
            print(f"\nRunning inference on single image: {source_path}")
            detections, result = run_inference_single(model, source_path, config, 
                                                    save_results=True, output_dir=args.output)
            
            print(f"\nDetection Results:")
            if detections:
                for i, detection in enumerate(detections, 1):
                    print(f"  Detection {i}:")
                    print(f"    Class: {detection['class_name']}")
                    print(f"    Confidence: {detection['confidence']:.3f}")
                    print(f"    Bbox: {detection['bbox']}")
            else:
                print("  No detections found")
    
    elif source_path.is_dir():
        print(f"\nRunning batch inference on directory: {source_path}")
        results = run_inference_batch(model, source_path, config, args.output)
    
    else:
        print(f"Error: Source path not found or invalid: {source_path}")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("INFERENCE COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"Results saved to: {args.output}")
    print("=" * 80)

if __name__ == "__main__":
    main()