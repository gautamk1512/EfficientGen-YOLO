# YOLO Custom Model Training Pipeline

A comprehensive pipeline for training custom YOLOv11 models for license plate recognition using Roboflow datasets.

## Project Structure

```
EfficientGen-YOLO/
├── config/
│   └── training_config.yaml      # Training configuration
├── scripts/
│   ├── download_data.py          # Dataset download from Roboflow
│   ├── train_model.py            # Model training script
│   ├── evaluate_model.py         # Model evaluation script
│   └── inference.py              # Inference script
├── data/                         # Dataset directory (auto-created)
├── runs/                         # Training outputs (auto-created)
├── results/                      # Evaluation and inference results
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
python scripts/download_data.py
```

This will:
- Download the license plate recognition dataset from Roboflow
- Organize data into YOLO format (train/val/test splits)
- Generate `data.yaml` configuration file

### 3. Train Model

```bash
python scripts/train_model.py
```

Training features:
- YOLOv11 architecture optimized for license plate detection
- Automatic data augmentation
- Validation monitoring
- Model checkpointing
- Training visualization

### 4. Evaluate Model

```bash
python scripts/evaluate_model.py --model runs/detect/train/weights/best.pt
```

Evaluation includes:
- Precision, Recall, F1-score metrics
- IoU analysis
- Confidence distribution plots
- Confusion matrix
- Detailed performance reports

### 5. Run Inference

#### Single Image
```bash
python scripts/inference.py --model runs/detect/train/weights/best.pt --source path/to/image.jpg
```

#### Batch Processing
```bash
python scripts/inference.py --model runs/detect/train/weights/best.pt --source path/to/images/
```

#### Video Processing
```bash
python scripts/inference.py --model runs/detect/train/weights/best.pt --source path/to/video.mp4
```

## Configuration

### Training Configuration (`config/training_config.yaml`)

Key parameters you can modify:

```yaml
model:
  architecture: "yolo11n.pt"  # Model size: n, s, m, l, x
  classes: 1                  # Number of classes

training:
  epochs: 100                 # Training epochs
  batch_size: 16             # Batch size
  learning_rate: 0.01        # Initial learning rate
  optimizer: "SGD"           # Optimizer type

validation:
  conf_threshold: 0.25       # Confidence threshold
  iou_threshold: 0.45        # IoU threshold for NMS
  max_det: 300              # Maximum detections per image

augmentation:
  hsv_h: 0.015              # Hue augmentation
  hsv_s: 0.7                # Saturation augmentation
  hsv_v: 0.4                # Value augmentation
  degrees: 0.0              # Rotation degrees
  translate: 0.1            # Translation fraction
  scale: 0.5                # Scaling factor
  shear: 0.0                # Shear degrees
  perspective: 0.0          # Perspective transformation
  flipud: 0.0               # Vertical flip probability
  fliplr: 0.5               # Horizontal flip probability
  mosaic: 1.0               # Mosaic augmentation probability
  mixup: 0.0                # Mixup augmentation probability
```

## Dataset Information

- **Source**: Roboflow Universe - License Plate Recognition
- **Classes**: 1 (license-plate)
- **Format**: YOLOv11 compatible
- **Splits**: Train/Validation/Test
- **Annotations**: Bounding boxes in YOLO format

## Model Architecture

- **Base Model**: YOLOv11n (nano version for efficiency)
- **Input Size**: 640x640 pixels
- **Output**: Bounding boxes with confidence scores
- **Optimization**: Optimized for license plate detection

## Training Features

### Data Augmentation
- HSV color space augmentation
- Geometric transformations
- Mosaic augmentation
- Random horizontal flipping
- Configurable augmentation parameters

### Training Monitoring
- Real-time loss tracking
- Validation metrics monitoring
- Automatic best model saving
- Training visualization plots
- Early stopping (optional)

### Model Optimization
- SGD optimizer with momentum
- Cosine learning rate scheduling
- Gradient clipping
- Mixed precision training support

## Evaluation Metrics

### Detection Metrics
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
- **mAP@0.5:0.95**: Mean Average Precision across IoU thresholds 0.5-0.95

### Analysis Tools
- Confidence score distribution
- IoU distribution analysis
- Per-class performance breakdown
- Confusion matrix visualization
- Detection examples with annotations

## Inference Capabilities

### Supported Input Types
- **Images**: JPG, PNG, BMP, TIFF, WEBP
- **Videos**: MP4, AVI, MOV, MKV, WMV, FLV, WEBM
- **Batch Processing**: Directory of images

### Output Formats
- **Annotated Images**: Visual results with bounding boxes
- **JSON Results**: Structured detection data
- **Summary Reports**: Batch processing statistics
- **Video Output**: Annotated video files

### Inference Options
```bash
# Custom confidence threshold
python scripts/inference.py --model best.pt --source image.jpg --conf 0.5

# Custom IoU threshold
python scripts/inference.py --model best.pt --source image.jpg --iou 0.4

# Custom output directory
python scripts/inference.py --model best.pt --source image.jpg --output custom_results/
```

## Advanced Usage

### Custom Dataset

To use your own dataset:

1. Organize data in YOLO format:
   ```
   dataset/
   ├── images/
   │   ├── train/
   │   ├── val/
   │   └── test/
   └── labels/
       ├── train/
       ├── val/
       └── test/
   ```

2. Create `data.yaml`:
   ```yaml
   path: /path/to/dataset
   train: images/train
   val: images/val
   test: images/test
   nc: 1
   names: ['license-plate']
   ```

3. Update `training_config.yaml` with your dataset path

### Model Customization

#### Different Model Sizes
```yaml
# In training_config.yaml
model:
  architecture: "yolo11s.pt"  # Small model
  # architecture: "yolo11m.pt"  # Medium model
  # architecture: "yolo11l.pt"  # Large model
  # architecture: "yolo11x.pt"  # Extra large model
```

#### Multi-Class Detection
```yaml
# For multiple classes
model:
  classes: 3  # Number of classes

# Update class names in data.yaml
names: ['license-plate', 'car', 'truck']
```

### Performance Optimization

#### GPU Training
- Automatic GPU detection and usage
- Mixed precision training for faster training
- Optimized batch sizes for different GPU memory

#### CPU Inference
- Optimized for CPU inference
- Batch processing for efficiency
- Memory-efficient video processing

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in `training_config.yaml`
   - Use smaller model architecture (yolo11n instead of yolo11l)

2. **Low Detection Accuracy**
   - Increase training epochs
   - Adjust confidence threshold
   - Add more training data
   - Tune augmentation parameters

3. **Slow Training**
   - Ensure GPU is being used
   - Increase batch size if memory allows
   - Use mixed precision training

4. **Dataset Download Issues**
   - Check internet connection
   - Verify Roboflow API key
   - Ensure sufficient disk space

### Performance Tips

1. **Training Speed**
   - Use GPU for training
   - Optimize batch size for your hardware
   - Enable mixed precision training

2. **Inference Speed**
   - Use smaller model for faster inference
   - Optimize confidence threshold
   - Use batch processing for multiple images

3. **Memory Usage**
   - Monitor GPU memory usage
   - Adjust batch size accordingly
   - Use gradient checkpointing for large models

## Results and Outputs

### Training Outputs
- `runs/detect/train/weights/best.pt`: Best model weights
- `runs/detect/train/weights/last.pt`: Last epoch weights
- `runs/detect/train/results.png`: Training curves
- `runs/detect/train/confusion_matrix.png`: Confusion matrix
- `runs/detect/train/val_batch*.jpg`: Validation examples

### Evaluation Outputs
- `results/evaluation/evaluation_report.yaml`: Detailed metrics
- `results/evaluation/metrics_summary.csv`: CSV format metrics
- `results/evaluation/confidence_distribution.png`: Confidence plots
- `results/evaluation/iou_distribution.png`: IoU analysis
- `results/evaluation/confusion_matrix.png`: Confusion matrix

### Inference Outputs
- `results/inference/*_detected.jpg`: Annotated images
- `results/inference/*_detections.json`: Detection data
- `results/inference/batch_results.json`: Batch processing results
- `results/inference/inference_summary.png`: Summary visualizations

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit issues and enhancement requests.

## Support

For questions and support:
1. Check the troubleshooting section
2. Review the configuration options
3. Examine the example outputs
4. Create an issue with detailed information about your problem

---

**Happy Training! 🚀**