"""
YOLOv8-m Batch Inference Script for Ball Detection
Processes all .png images in a directory and saves annotated results
"""

import os
from pathlib import Path
from ultralytics import YOLO
import cv2
from tqdm import tqdm
import time

# ============= CONFIGURATION =============
MODEL_PATH = "best.pt"  # Your trained model
INPUT_DIR = "/home/davinci/track-commbox/data/input"  # Directory containing .png images to process
OUTPUT_DIR = "/home/davinci/track-commbox/data/input/annotated"  # Directory to save annotated images
BATCH_SIZE = 16  # Batch size for inference (adjust based on VRAM)
CONFIDENCE_THRESHOLD = 0.4  # Minimum confidence for detections
TARGET_CLASS_ID = 0  # Class ID for 'ball'
IMG_SIZE = 640  # Inference image size

# ============= MAIN SCRIPT =============
def get_image_paths(directory, extension=".png"):
    """Get all image paths with specified extension from directory."""
    image_dir = Path(directory)
    if not image_dir.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    image_paths = list(image_dir.glob(f"*{extension}"))
    
    # Also check for uppercase extension
    if extension.lower() != extension.upper():
        image_paths.extend(list(image_dir.glob(f"*{extension.upper()}")))
    
    return sorted(image_paths)


def filter_by_class(results, target_class_id):
    """
    Filter detection results to only include specific class.
    Returns list of filtered result objects and detection counts.
    """
    filtered_results = []
    detection_counts = []
    
    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            # Get indices where class matches target
            class_ids = result.boxes.cls.cpu().numpy()
            mask = class_ids == target_class_id
            count = mask.sum()
            detection_counts.append(count)
            
            # Filter boxes to only include target class
            if count > 0:
                result.boxes.data = result.boxes.data[mask]
        else:
            detection_counts.append(0)
        
        filtered_results.append(result)
    
    return filtered_results, detection_counts


def batch_inference():
    """Run batch inference on all PNG images in input directory."""
    
    print("=" * 70)
    print("YOLOv8-m Batch Inference - Ball Detection")
    print("=" * 70)
    
    # Load model
    print(f"\n📦 Loading model from: {MODEL_PATH}")
    if not Path(MODEL_PATH).exists():
        print(f"❌ Model not found at {MODEL_PATH}")
        print("Please train the model first or update MODEL_PATH")
        return
    
    model = YOLO(MODEL_PATH)
    print(f"✓ Model loaded successfully")
    
    # Get all image paths
    print(f"\n🔍 Scanning for .png images in: {INPUT_DIR}")
    image_paths = get_image_paths(INPUT_DIR, ".png")
    
    if len(image_paths) == 0:
        print(f"❌ No .png images found in {INPUT_DIR}")
        return
    
    print(f"✓ Found {len(image_paths)} images")
    
    # Create output directory
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory: {OUTPUT_DIR}")
    
    # Display configuration
    print(f"\n⚙️  Configuration:")
    print(f"  - Batch Size: {BATCH_SIZE}")
    print(f"  - Image Size: {IMG_SIZE}")
    print(f"  - Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"  - Target Class: {TARGET_CLASS_ID} (ball)")
    
    # Run inference
    print(f"\n🚀 Running inference...")
    print("=" * 70)
    
    start_time = time.time()
    total_detections = 0
    images_with_detections = 0
    
    # Process images in batches
    for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Processing batches"):
        batch_paths = image_paths[i:i + BATCH_SIZE]
        batch_paths_str = [str(p) for p in batch_paths]
        
        # Run batch inference
        results = model.predict(
            source=batch_paths_str,
            imgsz=IMG_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            batch=len(batch_paths),  # Actual batch size
            verbose=False,  # Suppress per-image output
            device=0,  # Use GPU
        )
        
        # Filter results for target class (ball)
        filtered_results, detection_counts = filter_by_class(results, TARGET_CLASS_ID)
        
        # Save annotated images
        for j, (result, path, det_count) in enumerate(
            zip(filtered_results, batch_paths, detection_counts)
        ):
            # Update statistics
            total_detections += det_count
            if det_count > 0:
                images_with_detections += 1
            
            # Plot annotations on image
            annotated_img = result.plot(
                conf=True,  # Show confidence scores
                labels=True,  # Show class labels
                boxes=True,  # Show bounding boxes
                line_width=2,  # Box line width
            )
            
            # Save annotated image
            output_filename = output_path / path.name
            cv2.imwrite(str(output_filename), annotated_img)
    
    # Calculate metrics
    elapsed_time = time.time() - start_time
    fps = len(image_paths) / elapsed_time
    avg_time_per_image = elapsed_time / len(image_paths) * 1000  # ms
    
    # Display results
    print("\n" + "=" * 70)
    print("✅ Inference Complete!")
    print("=" * 70)
    print(f"\n📊 Statistics:")
    print(f"  - Total Images Processed: {len(image_paths)}")
    print(f"  - Images with Ball Detections: {images_with_detections} "
          f"({images_with_detections/len(image_paths)*100:.1f}%)")
    print(f"  - Total Ball Detections: {total_detections}")
    print(f"  - Average Detections per Image: {total_detections/len(image_paths):.2f}")
    
    print(f"\n⏱️  Performance:")
    print(f"  - Total Time: {elapsed_time:.2f}s")
    print(f"  - Average Time per Image: {avg_time_per_image:.2f}ms")
    print(f"  - Throughput: {fps:.2f} FPS")
    
    print(f"\n💾 Output:")
    print(f"  - Annotated images saved to: {OUTPUT_DIR}/")
    print(f"  - Format: Same filename as input")
    
    print("\n" + "=" * 70)


def inference_single_test(image_path):
    """
    Test inference on a single image (for debugging).
    Usage: inference_single_test("test_images/sample.png")
    """
    print(f"Running single image test on: {image_path}")
    
    model = YOLO(MODEL_PATH)
    results = model.predict(
        source=image_path,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        save=False,
        verbose=True,
    )
    
    result = results[0]
    
    # Display detections
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            
            if cls_id == TARGET_CLASS_ID:
                print(f"  Ball detected: confidence={conf:.3f}, "
                      f"bbox=[{xyxy[0]:.0f}, {xyxy[1]:.0f}, "
                      f"{xyxy[2]:.0f}, {xyxy[3]:.0f}]")
    else:
        print("  No detections found")
    
    # Save annotated image
    annotated_img = result.plot()
    output_path = Path(OUTPUT_DIR) / f"test_{Path(image_path).name}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated_img)
    print(f"  Saved to: {output_path}")


if __name__ == "__main__":
    # Run batch inference on all images
    batch_inference()
    
    # Optional: Uncomment to test single image
    # inference_single_test("test_images/sample.png")
