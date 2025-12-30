import yaml
import cv2
from src.calibration import PitchCalibrator
from src.detection import BallDetector
from src.physics import TrajectorySolver

# 1. Load Config
with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

# 2. Init Modules
calib = PitchCalibrator(cfg['pitch'])
detector = BallDetector()
solver = TrajectorySolver()

# 3. Dummy Calibration (User would click points in GUI)
# These are pixel coordinates of the 4 pitch corners
user_points = [(100, 200), (500, 200), (550, 800), (50, 800)] 
calib.calibrate(user_points, (1920, 1080))

# 4. Load & Process Video
frames = [] # Load your video frames here using cv2
# TODO: Link the collected users points from cv2 window.

# 5. Detect Ball
# Returns {frame_idx: (x, y)}
detections = detector.process_video_batch(frames) 
track_list = [(k, v[0], v[1]) for k,v in detections.items()]
track_list.sort() # Ensure time order

# 6. Solve Physics
# Returns [vx, vy, vz, x0, y0, z0]
trajectory_params = solver.solve(track_list, calib)

print(f"Ball Release Velocity: {trajectory_params[:3]}")
print(f"Solved Release Height: {trajectory_params[5]} meters")
