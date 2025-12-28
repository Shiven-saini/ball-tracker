"""
YOLOv11-n Cricket Ball Detection Training Script
Dataset: Cricket-Ball-2 (~5k images, 640x640)
Hardware: 8GB VRAM
Early stopping: 10 epochs without improvement
"""

from ultralytics import YOLO
import torch
import yaml
import os
from pathlib import Path

# Configurations
DATASET_DIR = "Cricket-Ball-2"  # Your dataset folder
EPOCHS = 300  # Maximum epochs (will stop early if no improvement)
BATCH_SIZE = 8  # Optimized for 8GB VRAM at 640x640
IMG_SIZE = 640
PATIENCE = 10  # Stop if no improvement for 10 epochs
WORKERS = 4  # Data loading workers

# Create dataset.yaml if it doesn't exist
def create_dataset_yaml():
    """
    Creates a data.yaml file for the dataset.
    """
    dataset_path = Path(DATASET_DIR)
    yaml_path = dataset_path / "data.yaml"
    
    # Check if yaml already exists
    if yaml_path.exists():
        print(f"✓ Found existing data.yaml at {yaml_path}")
        return str(yaml_path)
    
    # Detect directory structure
    if (dataset_path / "train" / "images").exists():
        train_path = "train/images"
        val_path = "valid/images" if (dataset_path / "valid").exists() else "val/images"
    elif (dataset_path / "images" / "train").exists():
        train_path = "images/train"
        val_path = "images/valid" if (dataset_path / "images" / "valid").exists() else "images/val"
    else:
        raise FileNotFoundError(
            f"Could not find standard YOLO directory structure in {DATASET_DIR}. "
            "Expected train/images/ or images/train/"
        )
    
    # Create data.yaml
    data_config = {
        'path': str(dataset_path.absolute()),
        'train': train_path,
        'val': val_path,
        'names': {
            0: 'cricket-ball'  # Modify if you have different class names
        },
        'nc': 1  # Number of classes (change if needed)
    }
    
    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)
    
    print(f"Created data.yaml at {yaml_path}")
    print(f"  - Train: {train_path}")
    print(f"  - Val: {val_path}")
    print(f"  - Classes: {data_config['names']}")
    
    return str(yaml_path)


# Main Training logic
def main():
    print("=" * 60)
    print("YOLOv11-n Cricket Ball Detection Training")
    print("=" * 60)
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("Warning: CUDA not available. Training will be slow on CPU(fallback).")
    
    # Setup dataset
    print("\n" + "=" * 60)
    print("Setting up dataset...")
    print("=" * 60)
    data_yaml = create_dataset_yaml()
    
    # Load YOLOv11-n model (pretrained)
    print("\n" + "=" * 60)
    print("Loading YOLOv11-n model...")
    print("=" * 60)
    model = YOLO("yolo11n.pt")  # Downloads pretrained weights automatically
    print("Model loaded successfully")
    
    # Training configuration
    print("\n" + "=" * 60)
    print("Training Configuration:")
    print("=" * 60)
    print(f"  - Epochs: {EPOCHS} (max)")
    print(f"  - Batch Size: {BATCH_SIZE}")
    print(f"  - Image Size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"  - Early Stopping Patience: {PATIENCE} epochs")
    print(f"  - Workers: {WORKERS}")
    print(f"  - Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    # Start training
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("=" * 60)
    
    results = model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,  # Early stopping after 10 epochs without improvement
        
        # Optimization settings for 8GB VRAM
        cache=False,  # Don't cache images in RAM (can enable if you have 32GB+ RAM, I have 24 GiB on my RIG)
        workers=WORKERS,
        device=0 if torch.cuda.is_available() else 'cpu',
        
        # Training hyperparameters (optimized for small object detection)
        optimizer='AdamW',  # AdamW optim I think is good enough in here.
        lr0=0.001,  # Initial learning rate
        lrf=0.01,  # Final learning rate (lr0 * lrf)
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Augmentation (moderate for cricket ball detection)
        hsv_h=0.015,  # HSV-Hue augmentation
        hsv_s=0.7,    # HSV-Saturation augmentation
        hsv_v=0.4,    # HSV-Value augmentation
        degrees=5.0,  # Rotation (+/- deg)
        translate=0.1,  # Translation (+/- fraction)
        scale=0.5,    # Scale (+/- gain)
        shear=0.0,    # Shear (+/- deg)
        perspective=0.0,  # Perspective (+/- fraction)
        flipud=0.0,   # Vertical flip (probability)
        fliplr=0.5,   # Horizontal flip (probability)
        mosaic=1.0,   # Mosaic augmentation (probability)
        mixup=0.0,    # Mixup augmentation (probability)
        
        # Validation and saving
        val=True,
        save=True,
        save_period=-1,  # Save checkpoint every epoch (-1 for last only)
        plots=True,  # Save training plots
        
        # Project organization
        project='runs/train',
        name='cricket-ball-yolo11n',
        exist_ok=False,  # Don't overwrite existing runs
        
        # Performance
        amp=True,  # Automatic Mixed Precision (reduces VRAM usage)
        close_mosaic=10,  # Disable mosaic augmentation in final 10 epochs
    )
    
    # Training complete
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best weights: runs/train/cricket-ball-yolo11n/weights/best.pt")
    print(f"Last weights: runs/train/cricket-ball-yolo11n/weights/last.pt")
    print(f"Results saved to: runs/train/cricket-ball-yolo11n/")
    
    # Display metrics
    print("\n" + "=" * 60)
    print("Final Metrics:")
    print("=" * 60)
    metrics = model.val()  # Run validation on best model
    print(f"  - mAP50: {metrics.box.map50:.4f}")
    print(f"  - mAP50-95: {metrics.box.map:.4f}")
    print(f"  - Precision: {metrics.box.mp:.4f}")
    print(f"  - Recall: {metrics.box.mr:.4f}")
    
    print("\n" + "=" * 60)
    print("To use your trained model:")
    print("=" * 60)
    print("from ultralytics import YOLO")
    print("model = YOLO('runs/train/cricket-ball-yolo11n/weights/best.pt')")
    print("results = model.predict('image.jpg')")
    print("=" * 60)


if __name__ == "__main__":
    main()
