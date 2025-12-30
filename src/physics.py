import numpy as np
from scipy.optimize import minimize
from .geometry_utils import point_to_ray_distance, find_bounce_frame

class TrajectorySolver:
    """Physics-based 3D trajectory reconstruction"""
    
    def __init__(self, gravity=9.81, cor=0.75):
        self.g = gravity
        self.cor = cor  # Coefficient of restitution
        
    def solve_trajectory(self, track_data, calibrator, fps=120):
        """
        Main solver: fits two parabolas (pre/post bounce)
        Returns: dict with bounce_point, pre_params, post_params
        """
        if len(track_data) < 10:
            raise ValueError("Insufficient tracking data")
        
        # 1. Find bounce frame
        bounce_idx = find_bounce_frame(track_data, fps)
        print(f"Detected bounce at frame {bounce_idx}/{len(track_data)}")
        
        # 2. Split data
        pre_bounce = track_data[:bounce_idx]
        post_bounce = track_data[bounce_idx:]
        
        # 3. Convert to rays
        pre_rays = self._convert_to_rays(pre_bounce, calibrator)
        post_rays = self._convert_to_rays(post_bounce, calibrator)
        
        # 4. Optimize pre-bounce trajectory
        print("Solving pre-bounce trajectory...")
        pre_params = self._optimize_trajectory(
            pre_rays, 
            initial_guess=[0, 20, 0, 0, 0, 2.0],  # Typical release height
            fps=fps
        )
        
        # 5. Calculate bounce point (intersection with ground)
        bounce_time = bounce_idx / fps
        bounce_point = self._calculate_point_at_time(pre_params, bounce_time)
        bounce_point[2] = 0  # Force ground level
        
        # 6. Calculate post-bounce velocity
        pre_velocity = np.array([pre_params[0], pre_params[1], pre_params[2]])
        vz_pre_impact = pre_params[2] - self.g * bounce_time
        
        # Apply physics: reverse Z, reduce by COR
        post_velocity = pre_velocity.copy()
        post_velocity[2] = -vz_pre_impact * self.cor
        
        # 7. Optimize post-bounce trajectory
        print("Solving post-bounce trajectory...")
        post_initial = list(post_velocity) + list(bounce_point)
        post_params = self._optimize_trajectory(
            post_rays,
            initial_guess=post_initial,
            fps=fps,
            start_time=bounce_time
        )
        
        return {
            'bounce_point': bounce_point,
            'bounce_frame': bounce_idx,
            'pre_params': pre_params,
            'post_params': post_params,
            'bounce_velocity': post_velocity
        }
    
    def _convert_to_rays(self, track_subset, calibrator):
        """Convert track data to list of (time, ray_origin, ray_dir)"""
        rays = []
        for frame_idx, u, v, _ in track_subset:
            origin, direction = calibrator.pixel_to_ray(u, v)
            rays.append((frame_idx, origin, direction))
        return rays
    
    def _optimize_trajectory(self, rays, initial_guess, fps, start_time=0):
        """Scipy optimization to fit parabola to rays"""
        
        def loss_function(params):
            vx, vy, vz, x0, y0, z0 = params
            total_error = 0
            
            for frame_idx, ray_origin, ray_dir in rays:
                t = (frame_idx / fps) - start_time
                
                # Predict 3D position
                px = x0 + vx * t
                py = y0 + vy * t
                pz = max(0, z0 + vz * t - 0.5 * self.g * t**2)  # Can't go below ground
                predicted_point = np.array([px, py, pz])
                
                # Calculate distance to ray
                dist = point_to_ray_distance(predicted_point, ray_origin, ray_dir)
                total_error += dist**2
            
            return total_error
        
        result = minimize(loss_function, initial_guess, 
                         method='Nelder-Mead',
                         options={'maxiter': 1000})
        
        return result.x
    
    def _calculate_point_at_time(self, params, t):
        """Calculate 3D position at given time"""
        vx, vy, vz, x0, y0, z0 = params
        x = x0 + vx * t
        y = y0 + vy * t
        z = z0 + vz * t - 0.5 * self.g * t**2
        return np.array([x, y, z])
    
    def predict_at_stumps(self, result, stumps_y=20.12):
        """Extrapolate post-bounce trajectory to stumps"""
        bounce_point = result['bounce_point']
        post_params = result['post_params']
        
        # Time to reach stumps
        vy = post_params[1]
        distance = stumps_y - bounce_point[1]
        time_to_stumps = distance / vy if vy > 0 else 0
        
        # Calculate position
        stumps_point = self._calculate_point_at_time(post_params, time_to_stumps)
        
        return stumps_point
