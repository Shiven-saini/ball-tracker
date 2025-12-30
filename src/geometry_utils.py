import numpy as np

def point_to_ray_distance(point, ray_origin, ray_direction):
    """Calculate perpendicular distance from point to ray"""
    w = point - ray_origin
    proj_length = np.dot(w, ray_direction)
    closest_point = ray_origin + proj_length * ray_direction
    distance = np.linalg.norm(point - closest_point)
    return distance

def find_bounce_frame(track_data, fps=120):
    """
    Detect bounce frame using vertical velocity sign flip
    Returns: index of bounce frame
    """
    if len(track_data) < 5:
        return len(track_data) // 2  # Fallback
    
    # Extract y-coordinates (pixel space)
    ys = np.array([t[2] for t in track_data])
    
    # Calculate velocity (dy/dt)
    vy = np.diff(ys)
    
    # Calculate acceleration (d2y/dt2)
    ay = np.diff(vy)
    
    # Find maximum acceleration spike (indicates impact)
    bounce_idx = np.argmax(np.abs(ay)) + 1
    
    # Validate: bounce should be in middle 60% of trajectory
    min_idx = int(len(track_data) * 0.2)
    max_idx = int(len(track_data) * 0.8)
    
    if bounce_idx < min_idx or bounce_idx > max_idx:
        bounce_idx = len(track_data) // 2
    
    return bounce_idx

def calculate_parabola_points(params, time_array, gravity=9.81):
    """Generate 3D points from trajectory parameters"""
    vx, vy, vz, x0, y0, z0 = params
    
    points = []
    for t in time_array:
        x = x0 + vx * t
        y = y0 + vy * t
        z = z0 + vz * t - 0.5 * gravity * t**2
        points.append([x, y, z])
    
    return np.array(points)
