#!/usr/bin/env python3
"""
Real-time Camera Inference for License Plate Detection
This script connects to your camera and performs real-time license plate detection.
"""

import cv2
import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import argparse
import json

def load_config(config_path="config/training_config.yaml"):
    """Load training configuration"""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def load_model(model_path):
    """Load trained YOLO model"""
    try:
        model = YOLO(model_path)
        print(f"Model loaded successfully from: {model_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def initialize_camera(camera_index=0):
    """Initialize camera connection"""
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        return None
    
    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print(f"Camera {camera_index} initialized successfully")
    return cap

def draw_detections(frame, results, confidence_threshold=0.5):
    """Draw detection boxes and labels on frame"""
    detections = []
    
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().numpy()
                
                if confidence >= confidence_threshold:
                    # Convert to integers
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw label
                    label = f"License Plate: {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                                (x1 + label_size[0], y1), (0, 255, 0), -1)
                    cv2.putText(frame, label, (x1, y1 - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                    
                    # Store detection info
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': float(confidence),
                        'timestamp': datetime.now().isoformat()
                    })
    
    return frame, detections

def save_detection(frame, detections, save_dir="results/camera_detections"):
    """Save frame with detections"""
    if not detections:
        return
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    
    # Save image
    image_path = save_path / f"detection_{timestamp}.jpg"
    cv2.imwrite(str(image_path), frame)
    
    # Save detection data
    json_path = save_path / f"detection_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump({
            'timestamp': timestamp,
            'detections': detections,
            'image_path': str(image_path)
        }, f, indent=2)
    
    print(f"Detection saved: {len(detections)} license plate(s) found")

def main():
    parser = argparse.ArgumentParser(description='Real-time License Plate Detection')
    parser.add_argument('--model', type=str, default='weights/best.pt',
                       help='Path to trained model weights')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0)')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for detections')
    parser.add_argument('--save-detections', action='store_true',
                       help='Save frames with detections')
    parser.add_argument('--no-display', action='store_true',
                       help='Run without displaying video (headless mode)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Real-time License Plate Detection")
    print("=" * 60)
    
    # Load model
    model = load_model(args.model)
    if model is None:
        print("Failed to load model. Please check the model path.")
        return
    
    # Initialize camera
    cap = initialize_camera(args.camera)
    if cap is None:
        print("Failed to initialize camera.")
        return
    
    print(f"\nStarting real-time detection...")
    print(f"Model: {args.model}")
    print(f"Camera: {args.camera}")
    print(f"Confidence threshold: {args.confidence}")
    print(f"Save detections: {args.save_detections}")
    print("\nPress 'q' to quit, 's' to save current detection")
    print("=" * 60)
    
    frame_count = 0
    detection_count = 0
    
    try:
        while True:
            # Read frame from camera
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera")
                break
            
            frame_count += 1
            
            # Run inference
            results = model(frame, verbose=False)
            
            # Draw detections
            annotated_frame, detections = draw_detections(frame, results, args.confidence)
            
            if detections:
                detection_count += len(detections)
            
            # Add frame info
            info_text = f"Frame: {frame_count} | Detections: {detection_count}"
            cv2.putText(annotated_frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display frame info (headless mode due to OpenCV GUI limitations)
            if detections:
                print(f"\r[Frame {frame_count}] {len(detections)} license plate(s) detected!", end="", flush=True)
            elif frame_count % 30 == 0:  # Print status every 30 frames
                print(f"\r[Frame {frame_count}] Monitoring...", end="", flush=True)
            
            # Check for keyboard interrupt (Ctrl+C to quit)
            # Auto-save detections if enabled
            if args.save_detections and detections:
                save_detection(annotated_frame, detections)
            
            # Auto-save detections if enabled
            if args.save_detections and detections:
                save_detection(annotated_frame, detections)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        
        print(f"\nSession Summary:")
        print(f"Total frames processed: {frame_count}")
        print(f"Total detections: {detection_count}")
        print("Camera connection closed.")

if __name__ == "__main__":
    main()