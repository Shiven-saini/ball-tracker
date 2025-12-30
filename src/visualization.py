import cv2
import numpy as np
from .geometry_utils import calculate_parabola_points

class TrajectoryVisualizer:
    """Draw trajectory overlays on video"""
    
    def __init__(self, calibrator, config):
        self.calibrator = calibrator
        self.stump_height = config['pitch']['stump_height_m']
        self.stump_width = config['pitch']['stump_width_m']
        
    def draw_trajectory_on_frames(self, frames, track_data, solution, fps=120):
        """
        Draw animated trajectory on all frames
        Returns: list of annotated frames
        """
        annotated_frames = []
        bounce_frame = solution['bounce_frame']
        
        for i, frame in enumerate(frames):
            canvas = frame.copy()
            
            # Draw detected points up to current frame
            for frame_idx, u, v, conf in track_data:
                if frame_idx <= i:
                    cv2.circle(canvas, (int(u), int(v)), 3, (0, 255, 0), -1)
            
            # Draw trajectory curve
            if i >= bounce_frame:
                self._draw_3d_trajectory(canvas, solution, fps, current_frame=i)
            
            # Draw bounce marker
            if i >= bounce_frame:
                bounce_2d = self.calibrator.project_3d_to_2d(solution['bounce_point'])
                cv2.circle(canvas, tuple(bounce_2d), 10, (0, 0, 255), 2)
                cv2.putText(canvas, "BOUNCE", (bounce_2d[0]+15, bounce_2d[1]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Draw prediction to stumps
            if i >= len(frames) - 5:
                self._draw_stumps_prediction(canvas, solution)
            
            # Status text
            status = f"Frame: {i}/{len(frames)}"
            cv2.putText(canvas, status, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            annotated_frames.append(canvas)
        
        return annotated_frames
    
    def _draw_3d_trajectory(self, canvas, solution, fps, current_frame):
        """Draw the 3D trajectory curve"""
        # Generate dense points along post-bounce path
        time_points = np.linspace(0, 1, 50)
        points_3d = calculate_parabola_points(solution['post_params'], time_points)
        
        # Project to 2D
        points_2d = []
        for pt3d in points_3d:
            if pt3d[2] >= 0:  # Only above ground
                pt2d = self.calibrator.project_3d_to_2d(pt3d)
                points_2d.append(pt2d)
        
        # Draw curve
        if len(points_2d) > 1:
            points_2d = np.array(points_2d, dtype=np.int32)
            cv2.polylines(canvas, [points_2d], False, (255, 0, 255), 2)
    
    def _draw_stumps_prediction(self, canvas, solution):
        """Draw prediction at stumps with verdict"""
        stumps_point = self.predict_stumps_impact(solution)
        stumps_2d = self.calibrator.project_3d_to_2d(stumps_point)
        
        # Check LBW
        x, y, z = stumps_point
        is_hitting = (0 < z < self.stump_height and 
                     abs(x) < self.stump_width / 2)
        
        color = (0, 0, 255) if is_hitting else (0, 255, 0)
        verdict = "OUT" if is_hitting else "NOT OUT"
        
        # Draw impact point
        cv2.circle(canvas, tuple(stumps_2d), 15, color, 3)
        cv2.putText(canvas, verdict, (stumps_2d[0]-40, stumps_2d[1]-20),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        
        # Draw text info
        info = f"Height: {z:.2f}m | Offset: {x:.2f}m"
        cv2.putText(canvas, info, (10, canvas.shape[0]-20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def predict_stumps_impact(self, solution):
        """Calculate 3D point at stumps"""
        post_params = solution['post_params']
        bounce_point = solution['bounce_point']
        
        vy = post_params[1]
        distance = 20.12 - bounce_point[1]
        t_stumps = distance / vy if vy > 0 else 0
        
        vx, vy, vz, x0, y0, z0 = post_params
        x = x0 + vx * t_stumps
        y = 20.12
        z = max(0, z0 + vz * t_stumps - 0.5 * 9.81 * t_stumps**2)
        
        return np.array([x, y, z])
