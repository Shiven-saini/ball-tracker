import cv2
import yaml
import numpy as np
from tqdm import tqdm
from src.calibration import InteractiveCalibrator
from src.detection import BallDetector
from src.physics import TrajectorySolver
from src.visualization import TrajectoryVisualizer

def load_video_frames(video_path, max_frames=None):
    """Load video into frame buffer"""
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if max_frames and len(frames) >= max_frames:
            break
    
    cap.release()
    return frames

def save_annotated_video(frames, output_path, fps=120):
    """Save frames as video file"""
    if len(frames) == 0:
        return
    
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    for frame in tqdm(frames, desc="Writing video"):
        out.write(frame)
    
    out.release()
    print(f"Saved output to {output_path}")

def main():
    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Get input video
    video_path = input("Enter path to input video: ").strip()
    
    print("\n=== Step 1: Loading Video ===")
    frames = load_video_frames(video_path, max_frames=120)
    print(f"Loaded {len(frames)} frames")
    
    if len(frames) == 0:
        print("Error: No frames loaded!")
        return
    
    # Calibration
    print("\n=== Step 2: Calibration ===")
    calibrator = InteractiveCalibrator(config['pitch'])
    success = calibrator.calibrate_interactive(frames[0])
    
    if not success:
        print("Calibration failed or cancelled!")
        return
    
    # Detection
    print("\n=== Step 3: Ball Detection ===")
    detector = BallDetector(config['detection']['model_path'],
                           config['detection']['confidence_threshold'])
    detections = detector.detect_in_frames(frames, 
                                          config['detection']['batch_size'])
    
    print(f"Detected ball in {len(detections)}/{len(frames)} frames")
    
    if len(detections) < 10:
        print("Error: Insufficient detections!")
        return
    
    # Format track data: [(frame_idx, u, v, confidence)]
    track_data = [(k, v[0], v[1], v[2]) for k, v in sorted(detections.items())]
    
    # Physics solving
    print("\n=== Step 4: 3D Trajectory Reconstruction ===")
    solver = TrajectorySolver(config['physics']['gravity'],
                             config['physics']['cor'])
    
    try:
        solution = solver.solve_trajectory(track_data, calibrator, 
                                          config['camera']['fps'])
        
        print(f"Bounce Point: {solution['bounce_point']}")
        print(f"Bounce Velocity: {solution['bounce_velocity']}")
        
        # Predict at stumps
        stumps_point = solver.predict_at_stumps(solution)
        print(f"Stumps Impact: X={stumps_point[0]:.3f}m, "
              f"Y={stumps_point[1]:.3f}m, Z={stumps_point[2]:.3f}m")
        
        # LBW Decision
        is_out = (0 < stumps_point[2] < config['pitch']['stump_height_m'] and
                 abs(stumps_point[0]) < config['pitch']['stump_width_m'] / 2)
        verdict = "OUT" if is_out else "NOT OUT"
        print(f"\n{'='*40}")
        print(f"DECISION: {verdict}")
        print(f"{'='*40}\n")
        
    except Exception as e:
        print(f"Error in physics solver: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Visualization
    print("\n=== Step 5: Generating Output Video ===")
    visualizer = TrajectoryVisualizer(calibrator, config)
    annotated_frames = visualizer.draw_trajectory_on_frames(
        frames, track_data, solution, config['camera']['fps']
    )
    
    # Save
    output_path = video_path.replace('.mp4', '_annotated.mp4')
    save_annotated_video(annotated_frames, output_path, config['camera']['fps'])
    
    print("\nProcessing complete!")

if __name__ == "__main__":
    main()
