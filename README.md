# Cricket Ball Tracking and Trajectory Analysis System

A computer vision and physics-based system for tracking cricket ball trajectories from video footage. This project uses YOLOv11 for ball detection, camera calibration for 3D reconstruction, and physics simulation to analyze ball movement including bounce behavior.

## Overview

This system processes cricket match videos to:
- Detect and track the cricket ball frame-by-frame
- Calibrate camera perspective using pitch corner markers
- Reconstruct 3D ball trajectory with physics modeling
- Analyze bounce dynamics and velocity changes
- Generate annotated videos with trajectory visualization

## Core Architecture

### 1. Ball Detection Module (`src/detection.py`)

**Technology**: YOLOv11-nano object detection model

**Key Features**:
- Batch processing of video frames for efficiency
- Sub-pixel accuracy using weighted centroid refinement
- Confidence-based filtering to eliminate false positives
- Optimized for real-time cricket ball detection

**Core Logic**:
```python
detect_in_frames() → Returns {frame_idx: (x, y, confidence)}
_refine_center() → Improves detection accuracy using image moments
```

### 2. Camera Calibration Module (`src/calibration.py`)

**Method**: Interactive Perspective-n-Point (PnP) calibration

**Key Features**:
- Interactive GUI for manual pitch corner marking
- Computes camera intrinsic (focal length, principal point) and extrinsic (rotation, translation) parameters
- Projects 2D pixel coordinates to 3D camera rays
- Handles perspective distortion correction

**Core Logic**:
```python
calibrate_interactive() → User clicks 4 pitch corners
_solve_pnp() → Computes camera projection matrix
pixel_to_ray() → Converts 2D pixel → 3D ray in world space
project_3d_to_2d() → Projects 3D world coordinates back to image
```

**World Coordinate System**:
- Origin: Bowler's end center
- Y-axis: Along pitch length (22 yards / 20.12m)
- X-axis: Across pitch width (3.05m)
- Z-axis: Vertical height above ground

### 3. Physics Solver Module (`src/physics.py`)

**Method**: Dual-parabola trajectory fitting with bounce detection

**Key Features**:
- Fits separate trajectories for pre-bounce and post-bounce phases
- Implements physics-based constraints (gravity, coefficient of restitution)
- Uses scipy optimization to minimize ray-to-trajectory distance
- Handles ground collision dynamics

**Core Logic**:
```python
solve_trajectory() → Main solver pipeline
  ├── find_bounce_frame() → Detects bounce using motion analysis
  ├── _convert_to_rays() → Maps detections to 3D rays
  ├── _optimize_trajectory() → Fits parabola using least-squares
  └── Applies bounce physics (vertical velocity reversal with COR)
```

**Physics Model**:
- Pre-bounce: `z(t) = z0 + vz*t - 0.5*g*t²`
- Bounce impact: `vz_after = -vz_before * coefficient_of_restitution`
- Horizontal velocity conserved through bounce

### 4. Visualization Module (`src/visualization.py`)

**Features**:
- Overlays predicted trajectory on original video frames
- Marks detected ball positions with confidence indicators
- Displays bounce point and velocity vectors
- Generates annotated output videos for analysis

### 5. Geometry Utilities (`src/geometry_utils.py`)

**Core Functions**:
- `point_to_ray_distance()`: Computes 3D point-to-ray distance for optimization
- `find_bounce_frame()`: Detects bounce using vertical acceleration analysis
- Vector operations for 3D geometry calculations

## Pipeline Workflow

```
Video Input
    ↓
[1] Load Frames → Memory buffer of video frames
    ↓
[2] Interactive Calibration → User marks pitch corners
    ↓ 
[3] Camera Matrix Computation → PnP solver computes projection
    ↓
[4] Ball Detection (YOLO) → Frame-by-frame ball localization
    ↓
[5] 2D-to-3D Ray Conversion → Each detection → camera ray
    ↓
[6] Bounce Detection → Identify bounce frame from motion
    ↓
[7] Split Pre/Post Bounce → Two trajectory segments
    ↓
[8] Physics-Based Optimization → Fit parabolic trajectories
    ↓
[9] Trajectory Reconstruction → Complete 3D ball path
    ↓
[10] Visualization → Annotate frames with trajectory
    ↓
Output Video with Analysis
```

## Installation

### Requirements

- Python >= 3.11
- Uv Package Manager
- CUDA-capable GPU (recommended for YOLO inference)

### Setup

```bash
# Clone the repository
git clone https://github.com/Shiven-saini/ball-tracker.git
cd ball-tracker

# Install dependencies
pip install -r requirements.txt

# Or using uv
uv pip install -e .
```

### Key Dependencies

- **ultralytics**: YOLOv11 model implementation
- **opencv-python**: Video processing and GUI
- **numpy**: Numerical computations
- **scipy**: Trajectory optimization
- **roboflow**: Dataset management

## Usage

### Basic Usage

```bash
python main.py
```

The system will prompt for:
1. Video file path
2. Interactive calibration (click 4 pitch corners in order):
   - Bowler's end off-side (left)
   - Bowler's end leg-side (right)
   - Batsman's end leg-side (far right)
   - Batsman's end off-side (far left)

### Configuration

Edit `config.yaml` to adjust:
```yaml
pitch:
  length_m: 20.12    # Standard cricket pitch length
  width_m: 3.05      # Standard pitch width

detection:
  model_path: "data/input/best.pt"
  confidence: 0.5
  batch_size: 8

physics:
  gravity: 9.81
  coefficient_of_restitution: 0.75  # Ball bounce elasticity
  fps: 120
```

## Project Structure

```
track-commbox/
├── src/
│   ├── calibration.py      # Camera calibration logic
│   ├── detection.py        # YOLO-based ball detection
│   ├── physics.py          # Trajectory physics solver
│   ├── visualization.py    # Video annotation
│   └── geometry_utils.py   # 3D geometry helpers
├── data/
│   ├── input/              # Input videos and model weights
│   └── output/             # Annotated output videos
├── model/
│   └── weights/            # Trained YOLO model checkpoints
├── config/
│   └── config.yaml         # System configuration
├── main.py                 # Main execution script
└── requirements.txt        # Python dependencies
```

## Model Training

The system uses a custom-trained YOLOv11 model on cricket ball datasets:

- **Dataset**: RoboFlow cricket ball detection datasets
- **Classes**: Cricket ball (single class)
- **Training**: Fine-tuned from YOLOv11-nano pretrained weights

Training scripts:
- `train.py`: Model training pipeline
- `download_dataset.py`: Dataset acquisition from RoboFlow

## Technical Details

### Camera Calibration Mathematics

The system uses PnP (Perspective-n-Point) to solve:
```
s * [u, v, 1]ᵀ = K * [R | t] * [X, Y, Z, 1]ᵀ

Where:
- K: 3×3 camera intrinsic matrix
- [R | t]: 3×4 extrinsic matrix (rotation + translation)
- (u, v): pixel coordinates
- (X, Y, Z): 3D world coordinates
- s: scale factor
```

### Trajectory Optimization

Minimizes reprojection error using scipy:
```
min Σ distance(predicted_point, camera_ray)²
subject to: z(t) = z₀ + vz*t - 0.5*g*t²
```

Parameters optimized: `[vx, vy, vz, x0, y0, z0]`

### Bounce Detection Algorithm

Analyzes vertical motion patterns:
1. Computes vertical velocity changes between frames
2. Identifies sharp directional reversal in Z-component
3. Validates with horizontal motion continuity

## Output

The system generates:
- **Annotated video**: Original footage with trajectory overlay
- **Trajectory parameters**: Release velocity, bounce point, flight time
- **Physics analysis**: Speed, angle, bounce characteristics

Example output:
```
Detected bounce at frame 45/120
Pre-bounce velocity: [12.3, 18.7, -8.4] m/s
Bounce point: [0.15, 18.2, 0.0] m
Release height: 2.1 m
```

## Limitations

- Requires clear camera view of the pitch
- Optimal for high-speed cameras (120+ fps recommended)
- Manual calibration needed for each video
- Performance depends on lighting conditions
- Best results with minimal camera motion

## Future Enhancements

- Automatic pitch detection and calibration
- Multi-camera trajectory fusion
- Spin rate estimation from ball rotation
- Real-time processing pipeline
- Automatic bounce point validation
- Swing/seam movement analysis

## License

This project is provided for educational and research purposes.

## Contact

For questions, bug reports, or collaboration inquiries:

**Shiven Saini**  
Email: shiven.career@proton.me
