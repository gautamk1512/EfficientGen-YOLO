# 🎥 Real-time License Plate Detection with Camera

This guide will help you set up real-time license plate detection using your camera.

## 📋 Prerequisites

- Python environment with required packages installed
- Working camera (webcam, USB camera, etc.)
- Trained YOLO model (or use pretrained model for testing)

## 🚀 Quick Start

### Step 1: Test Camera Connectivity

First, test if your camera is working:

```bash
# Test default camera (index 0)
python scripts/test_camera.py

# Test specific camera index
python scripts/test_camera.py 1
```

### Step 2: Run Real-time Detection

#### Option A: Using Trained Model (Recommended)
```bash
# Wait for training to complete, then use:
python scripts/camera_inference.py --model runs/train/license_plate_XXXXXX/weights/best.pt
```

#### Option B: Using Pretrained Model (For Testing)
```bash
# Use general YOLO model for testing
python scripts/camera_inference.py --model yolov8n.pt --confidence 0.3
```

## 🎛️ Camera Inference Options

### Basic Usage
```bash
python scripts/camera_inference.py
```

### Advanced Options
```bash
python scripts/camera_inference.py \
    --model weights/best.pt \
    --camera 0 \
    --confidence 0.5 \
    --save-detections
```

### Parameters:
- `--model`: Path to model weights (default: weights/best.pt)
- `--camera`: Camera index (default: 0)
- `--confidence`: Detection confidence threshold (default: 0.5)
- `--save-detections`: Automatically save detected frames
- `--no-display`: Run without video display (headless mode)

## 🎮 Controls During Detection

- **'q'**: Quit the application
- **'s'**: Save current frame with detections
- **Ctrl+C**: Emergency stop

## 📁 Output Files

When detections are saved, files are stored in:
```
results/camera_detections/
├── detection_20250923_143022_123.jpg  # Image with bounding boxes
└── detection_20250923_143022_123.json # Detection metadata
```

## 🔧 Troubleshooting

### Camera Issues
1. **Camera not found**: Try different camera indices (0, 1, 2, etc.)
2. **Permission denied**: Close other applications using the camera
3. **Poor performance**: Reduce camera resolution or FPS

### Detection Issues
1. **No detections**: Lower confidence threshold (--confidence 0.3)
2. **Too many false positives**: Increase confidence threshold
3. **Model not found**: Check model path or wait for training to complete

### Performance Tips
1. Use GPU if available (CUDA)
2. Reduce camera resolution for faster processing
3. Use smaller YOLO model (yolov8n vs yolov8l)

## 📊 Expected Performance

- **FPS**: 15-30 FPS (depending on hardware)
- **Latency**: 30-100ms per frame
- **Accuracy**: Depends on trained model quality

## 🎯 Training Status

Your model is currently training. You can:
1. **Wait for completion**: Best accuracy with custom model
2. **Use pretrained model**: Quick testing with general object detection
3. **Monitor training**: Check terminal for progress updates

## 📝 Next Steps

1. Test camera connectivity
2. Run inference with pretrained model
3. Wait for training completion
4. Use trained model for license plate detection
5. Fine-tune parameters for your specific use case

---

**Happy detecting! 🚗📷**