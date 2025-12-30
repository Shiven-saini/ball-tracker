from ultralytics import YOLO
import numpy as np
import cv2

class BallDetector:
    """YOLOv11-nano based ball detection with sub-pixel refinement"""
    
    def __init__(self, model_path, confidence_threshold=0.5):
        self.model = YOLO(model_path)
        self.conf_thresh = confidence_threshold
        
    def detect_in_frames(self, frames, batch_size=8):
        """
        Batch detection on list of frames
        Returns: dict {frame_idx: (x_center, y_center, confidence)}
        """
        detections = {}
        
        # Run YOLO in batches
        results = self.model(frames, batch=batch_size, 
                            conf=self.conf_thresh, verbose=False)
        
        for i, r in enumerate(results):
            boxes = r.boxes
            
            if len(boxes) > 0:
                # Get highest confidence detection
                best_idx = boxes.conf.argmax()
                box = boxes[best_idx]
                
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                
                # Sub-pixel refinement using weighted centroid
                cx, cy = self._refine_center(frames[i], 
                                            int(x1), int(y1), 
                                            int(x2), int(y2))
                
                detections[i] = (cx, cy, float(conf))
                
        return detections
    
    def _refine_center(self, frame, x1, y1, x2, y2):
        """Calculate weighted centroid for sub-pixel accuracy"""
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return (x1 + x2) / 2, (y1 + y2) / 2
        
        # Convert to grayscale and threshold
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, 
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Calculate moments
        M = cv2.moments(thresh)
        
        if M['m00'] != 0:
            cx_local = M['m10'] / M['m00']
            cy_local = M['m01'] / M['m00']
            return x1 + cx_local, y1 + cy_local
        else:
            return (x1 + x2) / 2, (y1 + y2) / 2
