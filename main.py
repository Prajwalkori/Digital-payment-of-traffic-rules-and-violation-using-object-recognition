import cv2
import torch
import requests
import math
import re
from collections import defaultdict
from ultralytics import YOLO
from paddleocr import PaddleOCR
from deep_sort_realtime.deepsort_tracker import DeepSort
import sys
from filterpy.kalman import KalmanFilter
import numpy as np
from sklearn.cluster import DBSCAN
from datetime import datetime
import os
import time
from multiprocessing import Process, Queue
import cv2.img_hash as img_hash
import gc

# Configuration Constants
METER_PER_PIXEL = 0.1
MIN_SPEED_SAMPLES = 5
SPEED_AVG_WINDOW = 10
VEHICLE_CLASSES = [1, 2, 3, 5, 7]  # bicycle=1, car=2, motorcycle=3, bus=5, truck=7
MOTORCYCLE_CLASS = 3
BICYCLE_CLASS = 1
MIN_ROI_SIZE = 20
HELMET_ROI_EXPANSION = 0.3
OUTPUT_DIR = "detected_vehicles"
LICENSE_PLATE_DIR = "licence_image"
PROCESSED_VIDEO_DIR = "processed"
MIN_TRACK_SECONDS = 2    # Minimum tracking duration
MIN_VISIBILITY = 0.7     # 70% of vehicle must be visible
MIN_CONFIDENCE = 0.6     # Minimum detection confidence
TRIPLE_RIDING_FRAME_THRESHOLD = 0.3  # 30% of frames must detect triple riding
MIN_RIDER_HEIGHT_RATIO = 0.4  # Minimum height ratio for rider detection
PROCESS_EVERY_N_FRAMES = 2  # Process every Nth frame for detailed analysis

# CUDA-specific optimizations
USE_CUDA = torch.cuda.is_available()
if USE_CUDA:
    BATCH_SIZE = 8  # Increased batch size for GPU
    PROCESS_EVERY_N_FRAMES = 1  # Process every frame with GPU
    MIN_CONFIDENCE = 0.5  # Slightly lower confidence threshold for GPU
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, 'allow_tf32'):
        torch.backends.cudnn.allow_tf32 = True
else:
    BATCH_SIZE = 4  # Fixed batch size of 4 for CPU
    PROCESS_EVERY_N_FRAMES = 2  # Process every other frame on CPU
    MIN_CONFIDENCE = 0.6  # Higher confidence threshold for CPU

MIN_PLATE_SIZE = (20, 40)  # Minimum width and height for license plates
STATIONARY_THRESHOLD = 3.0  # Pixels of movement to be considered stationary
STATIONARY_FRAMES_THRESHOLD = 30  # Number of frames to consider an object stationary

# Vehicle detection constraints
VEHICLE_ASPECT_RATIO_RANGE = {
    1: (0.4, 1.7),  # Bicycles
    2: (0.8, 2.5),  # Cars
    3: (0.5, 1.8),  # Motorcycles
    5: (1.5, 3.5),  # Buses
    7: (1.2, 3.0)   # Trucks
}

MIN_AREA = {
    1: 1500,       # Bicycles
    2: 5000,
    3: 2000,
    5: 15000,
    7: 10000
}

POSTER_ASPECT_RATIO = 3.0  # Minimum aspect ratio to consider as poster
MAX_POSTER_AREA = 100000    # Maximum area for poster-like objects

# OCR cache
ocr_cache = {}

def predict_number_plate(img, ocr):
    """Improved plate text recognition with multi-line support and caching"""
    # Skip small images that are unlikely to be readable plates
    if img.shape[0] < MIN_PLATE_SIZE[0] or img.shape[1] < MIN_PLATE_SIZE[1]:
        return None, None
    
    # Calculate image hash for OCR caching
    img_hash_value = img_hash.pHash(img)[0].tobytes()
    if img_hash_value in ocr_cache:
        return ocr_cache[img_hash_value], None
    
    # Convert to color if grayscale
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Enhance image quality
    img = cv2.detailEnhance(img, sigma_s=10, sigma_r=0.15)
    
    # Process with OCR (keeping color image)
    result = ocr.ocr(img, cls=True)
    
    # Handle multi-line plates
    lines = []
    for line in result:
        for detection in line:
            text = detection[1][0]
            confidence = detection[1][1]
            if confidence >= 0.8:  # Only consider high confidence detections
                # Sort lines by vertical position (y-coordinate)
                bbox = detection[0]
                y_center = sum(point[1] for point in bbox) / 4
                lines.append((y_center, text))
    
    # Sort lines from top to bottom
    lines.sort(key=lambda x: x[0])
    combined_text = ''.join([re.sub(r'[^a-zA-Z0-9]', '', text) for _, text in lines])
    
    # Cache the result if text was found
    if combined_text:
        ocr_cache[img_hash_value] = combined_text
    
    return combined_text if combined_text else None, None

def calculate_speed(prev_pos, current_pos, fps, meter_per_pixel):
    if not prev_pos or len(prev_pos) < 2:
        return 0.0
    
    time_diff = (current_pos[0] - prev_pos[0][0]) / fps
    if time_diff <= 0:
        return 0.0
    
    dx = current_pos[1][0] - prev_pos[0][1][0]
    dy = current_pos[1][1] - prev_pos[0][1][1]
    distance_pixels = math.sqrt(dx**2 + dy**2)
    distance_meters = distance_pixels * meter_per_pixel
    return (distance_meters / time_diff) * 3.6

def get_consensus(counts, min_confidence=0.6):
    total = sum(counts.values())
    if not total:
        return None, 0
    
    sorted_items = sorted(counts.items(), key=lambda x: -x[1])
    top_value, top_count = sorted_items[0]
    confidence = top_count / total
    return (top_value, confidence) if confidence >= min_confidence else (None, 0)

def create_kalman_filter():
    kf = KalmanFilter(dim_x=4, dim_z=2)
    kf.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
    kf.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    kf.P *= 1000
    kf.R = np.eye(2) * 10
    kf.Q = np.eye(4) * 0.1
    return kf

def detect_triple_riding(riders, motorcycle_width):
    if len(riders) < 3:
        return False
    
    try:
        centroids = np.array([[(box[0] + box[2])/2, (box[1] + box[3])/2] for box in riders])
        if centroids.size == 0:
            return False
            
        eps = max(30, motorcycle_width * 0.25)  # 25% of motorcycle width or 30px min
        clustering = DBSCAN(eps=eps, min_samples=1).fit(centroids)
        labels = clustering.labels_

        rider_groups = defaultdict(list)
        for i, label in enumerate(labels):
            rider_groups[label].append(riders[i])

        for group_id, riders_in_group in rider_groups.items():
            if len(riders_in_group) > 2:
                return True
    except Exception as e:
        print(f"Triple riding error: {e}")
    return False

def validate_roi(x1, y1, x2, y2, img_width, img_height):
    x1 = max(0, min(x1, img_width-1))
    y1 = max(0, min(y1, img_height-1))
    x2 = max(x1+1, min(x2, img_width))
    y2 = max(y1+1, min(y2, img_height))
    return x1, y1, x2, y2

def apply_nms(boxes, scores, iou_threshold=0.5):
    """Apply non-maximum suppression only when there are sufficient boxes"""
    if len(boxes) == 0:
        return []
    
    # Skip NMS for very small numbers of boxes (direct return)
    if len(boxes) <= 3:
        return boxes
    
    boxes_np = np.array(boxes)
    scores_np = np.array(scores)
    
    indices = cv2.dnn.NMSBoxes(boxes_np, scores_np, 0.5, iou_threshold)
    
    if isinstance(indices, np.ndarray):
        indices = indices.flatten()
    else:
        indices = indices.flatten() if indices else []
    
    return [boxes[i] for i in indices]

def extract_plate_region_from_image(image):
    """Optimized plate detection with quick size check"""
    try:
        # Quick size check
        height, width = image.shape[:2]
        if height < 40 or width < 80:  # Too small for a license plate
            return None
            
        # Keep color image but enhance contrast
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge((l,a,b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Focus on lower half for plates
        search_area = enhanced[height//2:, :]
        
        # Find bright regions (typical for plates)
        gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find all potential plate regions - more efficient contour retrieval mode
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Early exit if no contours found
        if not contours:
            return None
            
        plate_regions = []
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            y += height//2  # Adjust for cropped region
            
            # Validate aspect ratio and size
            aspect_ratio = w / float(h)
            if 2.0 < aspect_ratio < 5.0 and w*h > 1000:
                plate_regions.append((x, y, w, h))
        
        if not plate_regions:
            return None
            
        # Combine nearby regions
        plate_regions.sort(key=lambda r: r[0])  # Sort by x position
        combined = []
        current = list(plate_regions[0])
        
        for region in plate_regions[1:]:
            if region[0] < current[0] + current[2] + 50:  # If regions overlap or are close
                # Expand current region to include this one
                new_x = min(current[0], region[0])
                new_y = min(current[1], region[1])
                new_w = max(current[0]+current[2], region[0]+region[2]) - new_x
                new_h = max(current[1]+current[3], region[1]+region[3]) - new_y
                current = [new_x, new_y, new_w, new_h]
            else:
                combined.append(current)
                current = list(region)
        
        combined.append(current)
        
        # Get the largest combined region
        largest = max(combined, key=lambda r: r[2]*r[3])
        x, y, w, h = largest
        
        # Add padding
        pad_x = int(w * 0.2)
        pad_y = int(h * 0.2)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image.shape[1], x + w + pad_x)
        y2 = min(image.shape[0], y + h + pad_y)
        
        return image[y1:y2, x1:x2]
    
    except Exception as e:
        print(f"Plate extraction error: {e}")
    return None

def preprocess_and_crop_plate(plate_img, save_intermediates=False):
    """Final processing to find and crop around text regions"""
    try:
        # Keep color image but enhance contrast
        lab = cv2.cvtColor(plate_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge((l,a,b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Convert to grayscale for thresholding
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        
        # Adaptive thresholding
        thresh = cv2.adaptiveThreshold(gray, 255, 
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 11, 4)

        # Find contours of potential characters
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, 
                                     cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter and combine character contours
        text_regions = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)
            area = w * h
            
            # Character size constraints
            if 0.1 < aspect_ratio < 1.5 and 20 < area < 2000:
                text_regions.append((x, y, x+w, y+h))

        if not text_regions:
            return plate_img

        # Combine text regions into single bounding box
        x_coords = [r[0] for r in text_regions] + [r[2] for r in text_regions]
        y_coords = [r[1] for r in text_regions] + [r[3] for r in text_regions]
        x1, y1 = min(x_coords), min(y_coords)
        x2, y2 = max(x_coords), max(y_coords)

        # Add padding (15% of text region size)
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(plate_img.shape[1], x2 + pad_x)
        y2 = min(plate_img.shape[0], y2 + pad_y)

        # Crop final region
        cropped = plate_img[y1:y2, x1:x2]

        return cropped

    except Exception as e:
        print(f"Final crop error: {e}")
        return plate_img

def db_worker(queue):
    """Worker process for database operations"""
    while True:
        db_payload = queue.get()
        if db_payload is None:  # Sentinel value to exit
            break
            
        try:
            # Make sure we have a timeout to avoid hanging
            response = requests.post(
                "http://localhost/Real-Time-Detection-of-Helmet-Violations-and-Capturing-Bike-Numbers-from-Number-Plates-main/php/save_results.php",
                data=db_payload,
                timeout=5  # 5 second timeout for the request
            )
            
            if response.status_code == 200:
                print(f"  ✅ Vehicle {db_payload.get('vehicle_id', 'unknown')} data saved to database")
            else:
                print(f"  ❌ Database error: {response.text}")
        except requests.RequestException as e:
            print(f"  ❌ Database request error: {str(e)}")
        except Exception as e:
            print(f"  ❌ Failed to send data to database: {str(e)}")
            
        # Small delay to prevent overwhelming the server
        time.sleep(0.1)

def main():
    if len(sys.argv) < 2:
        print("Error: No video filename provided.")
        sys.exit(1)

    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LICENSE_PLATE_DIR, exist_ok=True)

    video_filename = sys.argv[1]

    # Check if this is a project directory video (has directory parameter)
    if len(sys.argv) >= 3:
        video_directory = sys.argv[2]
        video_path = video_filename  # Full relative path from project root
        print(f"Processing project directory video:")
        print(f"  Video path: {video_path}")
        print(f"  Directory: {video_directory}")
    else:
        # Traditional upload folder video
        video_path = f"uploads/{video_filename}"
        video_directory = None
        print(f"Processing uploaded video: {video_path}")

    # Verify file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file {video_path} not found.")
        sys.exit(1)

    # Use FFMPEG backend for better performance with fallback to regular capture
    try:
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise Exception("Failed to open with FFMPEG")
    except Exception as e:
        print(f"Warning: Failed to use FFMPEG backend ({str(e)}), using default backend")
        cap = cv2.VideoCapture(video_path)
        
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        sys.exit(1)
        
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 10)  # Increase buffer size
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Set device for inference (GPU if available)
    device = "cuda" if USE_CUDA else "cpu"
    print(f"Using device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Processing every {PROCESS_EVERY_N_FRAMES} frames")
    print(f"Minimum confidence: {MIN_CONFIDENCE}")

    # Load models
    try:
        print("Loading vehicle detection model...")
        vehicle_model = YOLO("yolo-weights/yolov8l.pt")
        
        print("Loading helmet detection model...")
        helmet_model = YOLO("runs/detect/train2/weights/best.pt")
        
        print("Initializing OCR...")
        ocr = PaddleOCR(use_angle_cls=True, lang='en')
        
        print("Setting up tracker...")
        tracker = DeepSort(max_age=50)
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        sys.exit(1)

    # Create a database worker queue
    db_queue = Queue()
    db_process = Process(target=db_worker, args=(db_queue,))
    db_process.start()

    vehicle_data = defaultdict(lambda: {
        "type": None,
        "license_plate": defaultdict(int),
        "license_plate_images": [],
        "license_plate_detected": False,
        "position_history": [],
        "speed_history": [],
        "kalman_filter": create_kalman_filter(),
        "rider_info": {
            "counts": defaultdict(int),
            "helmet_counts": defaultdict(int),
            "triple_riding_frames": 0,
            "total_rider_frames": 0,
            "last_rider_count": 0
        },
        "max_confidence": 0.0,
        "best_roi": None,
        "saved_image": None,
        "first_frame": None,
        "last_frame": None,
        "visibility_history": [],
        "last_processed": 0,  # Track when this vehicle was last fully processed
        "stationary_frames": 0,  # Count of frames where the object didn't move significantly
        "is_stationary": False  # Flag to indicate if object is considered stationary
    })

    frame_count = 0
    batch_frames = []
    batch_timestamps = []

    print("Starting video processing...")
    start_time = time.time()

    while True:
        try:
            success, img = cap.read()
            if not success:
                break
                
            current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
            frame_count += 1
            
            # Add frame to batch
            batch_frames.append(img)
            batch_timestamps.append(current_frame)
            
            # Process when batch is full or at end of video
            if len(batch_frames) >= BATCH_SIZE or not success:
                if not batch_frames:
                    break
                    
                # Periodic status update
                if frame_count % 100 == 0:
                    elapsed = time.time() - start_time
                    fps_rate = frame_count / elapsed if elapsed > 0 else 0
                    print(f"\nProcessed {frame_count} frames ({fps_rate:.2f} FPS)")
                    # Perform memory cleanup
                    if frame_count % 500 == 0:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                
                # Process batch of frames
                try:
                    # Run vehicle detection on batch
                    batch_results = vehicle_model.predict(batch_frames, device=device, verbose=False)
                    
                    # Process each frame's results
                    for idx, (img, current_frame, results) in enumerate(zip(batch_frames, batch_timestamps, batch_results)):
                        process_details = (frame_count % PROCESS_EVERY_N_FRAMES == 0)
                        
                        # Process vehicle detections
                        raw_vehicle_detections = []
                        for box in results.boxes:
                            cls = int(box.cls[0])
                            if cls not in VEHICLE_CLASSES:
                                continue
                                
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            raw_vehicle_detections.append(([x1, y1, x2-x1, y2-y1], float(box.conf[0]), cls))
                        
                        # Apply filtering
                        vehicle_detections = []
                        for det in raw_vehicle_detections:
                            bbox, conf, cls = det
                            x1, y1, w, h = bbox
                            aspect_ratio = w / h
                            area = w * h
                            
                            if (aspect_ratio < VEHICLE_ASPECT_RATIO_RANGE[cls][0] or 
                                aspect_ratio > VEHICLE_ASPECT_RATIO_RANGE[cls][1] or
                                area < MIN_AREA[cls]):
                                continue
                                
                            if aspect_ratio > POSTER_ASPECT_RATIO and area < MAX_POSTER_AREA:
                                continue
                                
                            vehicle_detections.append(det)
                        
                        # Update tracks
                        tracks = tracker.update_tracks(vehicle_detections, frame=img)
                        
                        # Clean up old data periodically
                        if frame_count % 100 == 0:
                            current_ids = set(track.track_id for track in tracks if track.is_confirmed())
                            for vid in list(vehicle_data.keys()):
                                if vid not in current_ids and vehicle_data[vid]["saved_image"] is not None:
                                    del vehicle_data[vid]
                        
                        # Process each tracked vehicle
                        for track in tracks:
                            if not track.is_confirmed():
                                continue

                            try:
                                track_id = track.track_id
                                bbox = track.to_ltrb()
                                x1, y1, x2, y2 = map(int, bbox)
                                centroid = ((x1 + x2) // 2, (y1 + y2) // 2)

                                vehicle_cls = track.det_class
                                x1, y1, x2, y2 = validate_roi(x1, y1, x2, y2, frame_width, frame_height)
                                
                                if (x2 - x1) < MIN_ROI_SIZE or (y2 - y1) < MIN_ROI_SIZE:
                                    continue

                                # Update vehicle data
                                vehicle = vehicle_data[track_id]
                                if vehicle["first_frame"] is None:
                                    vehicle["first_frame"] = current_frame
                                vehicle["last_frame"] = current_frame

                                # Calculate visibility
                                visible_width = min(x2, frame_width) - max(x1, 0)
                                visible_height = min(y2, frame_height) - max(y1, 0)
                                visibility = (visible_width * visible_height) / ((x2-x1)*(y2-y1))
                                vehicle["visibility_history"].append(visibility)
                                
                                # Update position and check for stationary objects
                                prev_positions = vehicle["position_history"]
                                
                                # Update position and calculate speed
                                kf = vehicle["kalman_filter"]
                                kf.predict()
                                kf.update(np.array([centroid[0], centroid[1]]))
                                smoothed_centroid = kf.x[:2]

                                # Check if object is stationary
                                if len(prev_positions) > 0:
                                    prev_centroid = prev_positions[-1][1]
                                    # Calculate distance moved
                                    dist_moved = np.sqrt(
                                        (smoothed_centroid[0] - prev_centroid[0])**2 + 
                                        (smoothed_centroid[1] - prev_centroid[1])**2
                                    )
                                    
                                    if dist_moved < STATIONARY_THRESHOLD:
                                        vehicle["stationary_frames"] += 1
                                    else:
                                        # Reset counter if there's significant movement
                                        vehicle["stationary_frames"] = 0
                                        vehicle["is_stationary"] = False
                                    
                                    # Mark as stationary if threshold reached
                                    if vehicle["stationary_frames"] >= STATIONARY_FRAMES_THRESHOLD:
                                        vehicle["is_stationary"] = True
                                
                                # Skip further processing if object is stationary
                                if vehicle["is_stationary"]:
                                    continue
                                
                                # Add position to history after stationary check
                                vehicle["position_history"].append((current_frame, smoothed_centroid))
                                if len(vehicle["position_history"]) > SPEED_AVG_WINDOW:
                                    vehicle["position_history"].pop(0)

                                # Update best ROI if needed
                                current_conf = track.detection_conf if hasattr(track, 'detection_conf') else 1.0
                                if (current_conf >= MIN_CONFIDENCE and 
                                    visibility >= MIN_VISIBILITY and 
                                    (vehicle["last_frame"] - vehicle["first_frame"])/fps >= MIN_TRACK_SECONDS):
                                    
                                    try:
                                        if current_conf > vehicle["max_confidence"]:
                                            vehicle_roi = img[y1:y2, x1:x2].copy()
                                            if vehicle_roi.size > 0:
                                                vehicle["max_confidence"] = current_conf
                                                vehicle["best_roi"] = vehicle_roi
                                    except Exception as e:
                                        print(f"Error capturing ROI: {str(e)}")

                                # Set vehicle type if not set
                                if vehicle["type"] is None:
                                    if vehicle_cls == MOTORCYCLE_CLASS:
                                        vehicle["type"] = "motorcycle"
                                    elif vehicle_cls == BICYCLE_CLASS:
                                        vehicle["type"] = "bicycle"
                                    else:
                                        vehicle["type"] = "other"

                                if len(vehicle["position_history"]) >= MIN_SPEED_SAMPLES:
                                    speed = calculate_speed(
                                        vehicle["position_history"][:-1],
                                        vehicle["position_history"][-1],
                                        fps,
                                        METER_PER_PIXEL
                                    )
                                    vehicle["speed_history"].append(speed)
                                    if len(vehicle["speed_history"]) > SPEED_AVG_WINDOW:
                                        vehicle["speed_history"].pop(0)

                                # Process detailed information less frequently
                                if process_details and (current_frame - vehicle["last_processed"] >= PROCESS_EVERY_N_FRAMES):
                                    vehicle["last_processed"] = current_frame
                                    
                                    if vehicle["type"] == "motorcycle" or vehicle["type"] == "bicycle":
                                        # Process motorcycle/bicycle details
                                        try:
                                            # Expand ROI for helmet detection
                                            orig_x1, orig_y1, orig_x2, orig_y2 = x1, y1, x2, y2
                                            vehicle_width = orig_x2 - orig_x1
                                            vehicle_height = orig_y2 - orig_y1
                                            
                                            expand_height = int((orig_y2 - orig_y1) * HELMET_ROI_EXPANSION)
                                            new_y1 = max(0, orig_y1 - expand_height)
                                            expanded_roi = img[new_y1:orig_y2, orig_x1:orig_x2]

                                            if expanded_roi.size == 0:
                                                continue

                                            # Detect helmets, riders, and plates
                                            helmet_results = helmet_model.predict(expanded_roi, device=device, verbose=False)

                                            riders = []
                                            rider_boxes = []
                                            rider_scores = []
                                            frame_helmets = {"with": 0, "without": 0}
                                            
                                            for r in helmet_results:
                                                for box in r.boxes:
                                                    cls = int(box.cls[0])
                                                    label = ["with helmet", "without helmet", "rider", "number plate"][cls]
                                                    
                                                    if label == "rider":
                                                        box_coords = box.xyxy[0].cpu().numpy()
                                                        rider_height = box_coords[3] - box_coords[1]
                                                        if rider_height >= vehicle_height * MIN_RIDER_HEIGHT_RATIO:
                                                            rider_boxes.append(box_coords)
                                                            rider_scores.append(box.conf.item())
                                                    elif label in ["with helmet", "without helmet"]:
                                                        frame_helmets[label.split()[0]] += 1
                                                    elif label == "number plate" and not vehicle["license_plate_detected"]:
                                                        # Process license plate
                                                        try:
                                                            bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                                                            
                                                            # Convert to absolute coordinates
                                                            abs_x1 = orig_x1 + bx1
                                                            abs_y1 = new_y1 + by1 
                                                            abs_x2 = orig_x1 + bx2
                                                            abs_y2 = new_y1 + by2
                                                            
                                                            # Validate coordinates
                                                            abs_x1, abs_y1, abs_x2, abs_y2 = validate_roi(
                                                                abs_x1, abs_y1, abs_x2, abs_y2,
                                                                frame_width, frame_height
                                                            )
                                                            
                                                            plate_img = img[abs_y1:abs_y2, abs_x1:abs_x2]
                                                            
                                                            if plate_img.size == 0 or plate_img.shape[0] < MIN_PLATE_SIZE[0] or plate_img.shape[1] < MIN_PLATE_SIZE[1]:
                                                                continue
                                                                
                                                            # OCR the plate
                                                            plate, _ = predict_number_plate(plate_img, ocr)
                                                            if plate:
                                                                vehicle["license_plate"][plate] += 1
                                                                timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
                                                                plate_filename = f"plate_{timestamp}_vid{track_id}.jpg"
                                                                plate_path = os.path.join(LICENSE_PLATE_DIR, plate_filename)
                                                                
                                                                cv2.imwrite(plate_path, plate_img)
                                                                
                                                                vehicle["license_plate_images"].append((plate, plate_filename))
                                                                vehicle["license_plate_detected"] = True
                                                        except Exception as e:
                                                            print(f"Plate processing error: {str(e)}")

                                            # Process rider information
                                            if rider_boxes:
                                                riders = apply_nms(rider_boxes, rider_scores)
                                            
                                            total_riders = len(riders)
                                            
                                            if total_riders > 0:
                                                vehicle["rider_info"]["counts"][total_riders] += 1
                                                vehicle["rider_info"]["helmet_counts"]["with"] += frame_helmets["with"]
                                                vehicle["rider_info"]["helmet_counts"]["without"] += frame_helmets["without"]
                                                vehicle["rider_info"]["total_rider_frames"] += 1
                                                
                                                # Check for multiple riding violations - only for motorcycles
                                                if vehicle["type"] == "motorcycle" and total_riders >= 3:  
                                                    # For motorcycles, 3+ riders (triple riding) is a violation
                                                    triple_riding_detected = detect_triple_riding(riders, vehicle_width)
                                                    if triple_riding_detected:
                                                        vehicle["rider_info"]["triple_riding_frames"] += 1
                                        except Exception as e:
                                            print(f"Error processing motorcycle {track_id}: {str(e)}")
                                    
                                    elif vehicle["type"] == "other" and not vehicle["license_plate_detected"]:
                                        # Process other vehicle types
                                        try:
                                            vehicle_roi = img[y1:y2, x1:x2]
                                            if vehicle_roi.size == 0:
                                                continue
                                            
                                            # Detect license plate
                                            plate_results = helmet_model.predict(vehicle_roi, device=device, verbose=False)
                                            plate_detected = False
                                            
                                            for r in plate_results:
                                                for box in r.boxes:
                                                    cls = int(box.cls[0])
                                                    if ["with helmet", "without helmet", "rider", "number plate"][cls] == "number plate":
                                                        try:
                                                            bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                                                            
                                                            abs_x1 = x1 + bx1
                                                            abs_y1 = y1 + by1
                                                            abs_x2 = x1 + bx2
                                                            abs_y2 = y1 + by2
                                                            
                                                            abs_x1, abs_y1, abs_x2, abs_y2 = validate_roi(
                                                                abs_x1, abs_y1, abs_x2, abs_y2,
                                                                frame_width, frame_height
                                                            )
                                                            
                                                            plate_img = img[abs_y1:abs_y2, abs_x1:abs_x2]
                                                            
                                                            if plate_img.size == 0 or plate_img.shape[0] < MIN_PLATE_SIZE[0] or plate_img.shape[1] < MIN_PLATE_SIZE[1]:
                                                                continue
                                                                
                                                            plate, _ = predict_number_plate(plate_img, ocr)
                                                            if plate:
                                                                vehicle["license_plate"][plate] += 1
                                                                timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
                                                                plate_filename = f"plate_{timestamp}_vid{track_id}.jpg"
                                                                plate_path = os.path.join(LICENSE_PLATE_DIR, plate_filename)
                                                                
                                                                cv2.imwrite(plate_path, plate_img)
                                                                
                                                                vehicle["license_plate_images"].append((plate, plate_filename))
                                                                vehicle["license_plate_detected"] = True
                                                                plate_detected = True
                                                                break
                                                        except Exception:
                                                            pass
                                        except Exception:
                                            pass
                            except Exception as e:
                                print(f"Error processing vehicle {track_id}: {str(e)}")
                                
                except Exception as e:
                    print(f"Error processing batch at frame {frame_count}: {str(e)}")
                
                # Clear batch after processing
                batch_frames = []
                batch_timestamps = []
        except Exception as e:
            print(f"Error in main loop: {str(e)}")
            # Try to continue with next frame
            frame_count += 1

    # Finalize processing
    print(f"\nVideo processing completed: {frame_count} frames processed in {time.time() - start_time:.2f} seconds")

    print("\nSaving best vehicle ROIs...")
    for vid, data in vehicle_data.items():
        if data["best_roi"] is not None and not data["is_stationary"]:
            tracked_frames = data["last_frame"] - data["first_frame"]
            tracked_seconds = tracked_frames / fps
            avg_visibility = np.mean(data["visibility_history"]) if data["visibility_history"] else 0
            
            if (tracked_seconds >= MIN_TRACK_SECONDS and 
                avg_visibility >= MIN_VISIBILITY and 
                data["max_confidence"] >= MIN_CONFIDENCE):
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                output_filename = f"vehicle_{vid}_{timestamp}_best.jpg"
                output_path = os.path.join(OUTPUT_DIR, output_filename)
                cv2.imwrite(output_path, data["best_roi"])
                data["saved_image"] = output_filename
                print(f"Saved vehicle {vid} (tracked {tracked_seconds:.1f}s, visibility {avg_visibility:.0%}, conf {data['max_confidence']:.2f})")
            else:
                print(f"Skipping vehicle {vid} - insufficient quality")
        elif data["is_stationary"]:
            print(f"Skipping vehicle {vid} - detected as stationary object")

    print("\nFinal Vehicle Report:")
    for vid, data in vehicle_data.items():
        # Skip stationary objects in report
        if data["is_stationary"]:
            print(f"\nVehicle {vid}: STATIONARY OBJECT (skipped)")
            continue
            
        if data["best_roi"] is None:
            print(f"\nVehicle {vid}: NOT DETECTED")
            continue

        if data["license_plate_detected"]:
            plate_text, plate_count = max(data["license_plate"].items(), key=lambda x: x[1], default=("not detected", 0))
            plate_images = [img for (text, img) in data["license_plate_images"] if text == plate_text]
            plate_filename = plate_images[0] if plate_images else "not detected"
        else:
            plate_text = "not detected"
            plate_filename = "not detected"

        avg_speed = sum(data["speed_history"])/len(data["speed_history"]) if data["speed_history"] else 0
        
        report = {
            "type": data["type"],
            "license_plate": plate_text,
            "license_plate_image": plate_filename,
            "vehicle_image": data.get("saved_image", ""),
            "average_speed": round(avg_speed, 1),
            "multiple_riding": "No",
            "helmet_violation": "No",
            "fine": 0,
            "detection_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "video_name": video_filename,
            "is_stationary": "No"
        }

        if data["type"] == "motorcycle" or data["type"] == "bicycle":
            rider_count, rider_conf = get_consensus(data["rider_info"]["counts"])
            total_helmet = data["rider_info"]["helmet_counts"]["with"] + \
                          data["rider_info"]["helmet_counts"]["without"]
            helmet_ratio = data["rider_info"]["helmet_counts"]["without"] / total_helmet if total_helmet else 0
            
            total_rider_frames = data["rider_info"]["total_rider_frames"]
            triple_frames = data["rider_info"]["triple_riding_frames"]
            triple_ratio = triple_frames / total_rider_frames if total_rider_frames > 0 else 0
            
            # Only consider triple riding violations for motorcycles
            multiple_riding_violation = (data["type"] == "motorcycle" and triple_ratio >= TRIPLE_RIDING_FRAME_THRESHOLD)
            
            # Calculate realistic fines
            computed_fine = 0
            if helmet_ratio > 0.5:
                computed_fine += 500
            if multiple_riding_violation:
                computed_fine += 1000

            report.update({
                "riders": rider_count or 0,
                "helmet_violation": "Yes" if helmet_ratio > 0.5 else "No",
                "multiple_riding": "Yes" if multiple_riding_violation else "No", 
                "fine": computed_fine
            })
        
        print(f"\nVehicle {vid} ({report['type'].upper()})")
        print(f"  License Plate: {report['license_plate']}")
        print(f"  License Plate Image: {report['license_plate_image']}")
        print(f"  Vehicle Image: {report['vehicle_image']}")
        print(f"  Average Speed: {report['average_speed']} km/h")
        
        if report['type'] == "motorcycle" or report['type'] == "bicycle":
            print(f"  Riders: {report['riders']}")
            print(f"  Helmet Violation: {report['helmet_violation']}")
            
            # Different label based on vehicle type
            if report['type'] == "bicycle":
                multiple_label = "Multiple Riding"
            else:
                multiple_label = "Triple Riding"
                
            print(f"  {multiple_label}: {'Yes' if report['multiple_riding'] == 'Yes' else 'No'}")
            if report['fine'] > 0:
                print(f"  🚨 FINE APPLICABLE: ₹{report['fine']}")

        db_payload = {
            'vehicle_id': vid,
            'vehicle_type': report['type'].upper(),
            'license_plate': report['license_plate'],
            'license_plate_image': report['license_plate_image'],
            'vehicle_image': report['vehicle_image'],
            'multiple_riding': report['multiple_riding'],
            'helmet_violation': report['helmet_violation'],
            'speed': report['average_speed'],
            'fine': report['fine'],
            'detection_time': report['detection_time'],
            'video_name': report['video_name']
        }

        # Send to database worker process (non-blocking)
        db_queue.put(db_payload)
        
        # Direct database posting (as requested, in addition to queue-based approach)
        try:
            response = requests.post(
                "http://localhost/Real-Time-Detection-of-Helmet-Violations-and-Capturing-Bike-Numbers-from-Number-Plates-main/php/save_results.php",
                data=db_payload,
                timeout=5
            )
            
            if response.status_code == 200:
                print(f"  ✅ Direct DB post successful for vehicle {vid}")
            else:
                print(f"  ❌ Direct DB post error: {response.text}")
        except Exception as e:
            print(f"  ❌ Direct DB post failed: {str(e)}")

    # Signal the database worker to finish and wait for completion
    db_queue.put(None)
    db_process.join()

    # Clean up
    cap.release()
    cv2.destroyAllWindows()

    # Final cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nProcessing complete. Total time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    # This is required for multiprocessing on Windows
    from multiprocessing import freeze_support
    freeze_support()
    main()