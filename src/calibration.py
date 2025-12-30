import cv2
import numpy as np

class InteractiveCalibrator:
    """Interactive pitch calibration using mouse clicks in an OpenCV Window for the first frame."""
    
    def __init__(self, pitch_config):
        self.pitch_len = pitch_config['length_m']
        self.pitch_width = pitch_config['width_m']
        self.clicked_points = []
        self.window_name = "Calibration - Click 4 Pitch Corners"
        
        # Define 3D World Points (Bowler's end at origin)
        # Order: Bowler-Off, Bowler-Leg, Batsman-Leg, Batsman-Off
        self.world_points = np.array([
            [-self.pitch_width/2, 0, 0],
            [self.pitch_width/2, 0, 0],
            [self.pitch_width/2, self.pitch_len, 0],
            [-self.pitch_width/2, self.pitch_len, 0]
        ], dtype=np.float32)
        
        self.K = None
        self.rvec = None
        self.tvec = None
        self.P = None
        
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks for corner selection"""
        if event == cv2.EVENT_LBUTTONDOWN and len(self.clicked_points) < 4:
            self.clicked_points.append((x, y))

            # Draw on the display image
            cv2.circle(param['img'], (x, y), 5, (0, 255, 0), -1)
            cv2.putText(param['img'], f"P{len(self.clicked_points)}", 
                       (x+10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 255, 0), 2)
            cv2.imshow(self.window_name, param['img'])
            
    def calibrate_interactive(self, first_frame):
        """
        Interactive calibration UI
        Returns: True if successful
        """
        display_frame = first_frame.copy()
        h, w = first_frame.shape[:2]
        
        # Instructions
        instructions = [
            "Click 4 corners in order:",
            "1. Bowler-Off (Left)",
            "2. Bowler-Leg (Right)",
            "3. Batsman-Leg (Far Right)",
            "4. Batsman-Off (Far Left)",
            "Press SPACE when done, ESC to cancel"
        ]
        
        for i, text in enumerate(instructions):
            cv2.putText(display_frame, text, (10, 30 + i*30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.mouse_callback, 
                            {'img': display_frame})
        cv2.imshow(self.window_name, display_frame)
        
        # Wait for user input
        while len(self.clicked_points) < 4:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                cv2.destroyAllWindows()
                return False
                
        cv2.waitKey(100)
        cv2.destroyAllWindows()
        
        # Solve PnP
        return self._solve_pnp(np.array(self.clicked_points, dtype=np.float32), 
                               (h, w))
    
    def _solve_pnp(self, image_points, frame_size):
        """Compute camera projection matrix"""
        h, w = frame_size
        
        # Estimate camera intrinsics
        focal_length = w * 1.2  # Typical smartphone
        self.K = np.array([
            [focal_length, 0, w/2],
            [0, focal_length, h/2],
            [0, 0, 1]
        ], dtype=np.float32)
        
        success, self.rvec, self.tvec = cv2.solvePnP(
            self.world_points,
            image_points,
            self.K,
            None,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if success:
            R, _ = cv2.Rodrigues(self.rvec)
            self.P = self.K @ np.hstack((R, self.tvec))
            print("Done-Calibration successful!")
            return True
        
        print("Fail-Calibration failed!")
        return False
    
    def pixel_to_ray(self, u, v):
        """Convert 2D pixel to 3D ray (origin, direction)"""
        R, _ = cv2.Rodrigues(self.rvec)
        cam_center = -R.T @ self.tvec.flatten()
        
        # Ray direction in camera coordinates
        uv_homo = np.array([u, v, 1.0])
        ray_cam = np.linalg.inv(self.K) @ uv_homo
        
        # Transform to world coordinates
        ray_world = R.T @ ray_cam
        ray_world = ray_world / np.linalg.norm(ray_world)
        
        return cam_center, ray_world
    
    def project_3d_to_2d(self, point_3d):
        """Project 3D world point to 2D pixel"""
        point_homo = np.append(point_3d, 1.0)
        pixel_homo = self.P @ point_homo
        pixel = pixel_homo[:2] / pixel_homo[2]
        return pixel.astype(int)
