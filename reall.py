"""
Real-Time Vehicle & License Plate Recognition System
=====================================================
Features:
- Dual YOLO detection (vehicle type + license plates)
- Best frame selection based on detection quality
- OCR with Indian plate validation
- Real-time webcam processing
- Video output saving
"""

import cv2
import numpy as np
import pytesseract
from datetime import datetime
import argparse
import re
import csv
import os
from collections import defaultdict, deque
from ultralytics import YOLO
from scipy.spatial.distance import euclidean
import time
from pathlib import Path
from PIL import Image

# ============================================
# CONFIGURATION & CONSTANTS
# ============================================
INDIAN_STATE_CODES = {
    'AN': 'Andaman & Nicobar', 'AP': 'Andhra Pradesh', 'AR': 'Arunachal Pradesh',
    'AS': 'Assam', 'BR': 'Bihar', 'CG': 'Chhattisgarh', 'CH': 'Chandigarh',
    'DD': 'Daman & Diu', 'DL': 'Delhi', 'DN': 'Dadra & Nagar Haveli',
    'GA': 'Goa', 'GJ': 'Gujarat', 'HP': 'Himachal Pradesh', 'HR': 'Haryana',
    'JH': 'Jharkhand', 'JK': 'Jammu & Kashmir', 'KA': 'Karnataka', 'KL': 'Kerala',
    'LA': 'Ladakh', 'LD': 'Lakshadweep', 'MH': 'Maharashtra', 'ML': 'Meghalaya',
    'MN': 'Manipur', 'MP': 'Madhya Pradesh', 'MZ': 'Mizoram', 'NL': 'Nagaland',
    'OD': 'Odisha', 'OR': 'Odisha', 'PB': 'Punjab', 'PY': 'Puducherry',
    'RJ': 'Rajasthan', 'SK': 'Sikkim', 'TN': 'Tamil Nadu', 'TR': 'Tripura',
    'TS': 'Telangana', 'UK': 'Uttarakhand', 'UP': 'Uttar Pradesh', 'WB': 'West Bengal',
}

PLATE_PATTERNS = {
    "standard": r'^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}$',
    "old_format": r'^[A-Z]{2}\d{1,2}\d{4}$',
    "bharat_series": r'^\d{2}BH\d{4}[A-Z]{2}$',
    "diplomatic": r'^\d{2,3}(CD|CC|UN)\d{1,4}$',
    "military": r'^\d{2,3}[A-Z]\d{5,6}[A-Z]?$',
    "special_number": r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4,5}$',
}

DIGIT_TO_LETTER = {
    '0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', 
    '6': 'G', '8': 'B', '9': 'Q'
}

LETTER_TO_DIGIT = {
    'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'A': '4', 
    'S': '5', 'G': '6', 'B': '8', 'D': '0', 'T': '7',
    'Q': '9', 'U': '0', 'J': '1'
}

NOISE_PATTERNS = [
    r'\bIND\b', r'\bINDIA\b', r'\bHSRP\b',
    r'[®™©\*\#\@]',
    r'^\s+', r'\s+$',
]

REJECT_WORDS = [
    'TYPE', 'PLATE', 'NUMBER', 'VEHICLE', 'PRIVATE', 'COMMERCIAL',
    'REGISTRATION', 'CERTIFICATE', 'TEMPORARY', 'TRANSPORT',
]


class FrameCandidate:
    """Stores frame data for quality comparison"""
    
    def __init__(self, plate_number, vehicle_type, plate_conf, vehicle_conf, 
                 plate_roi, ocr_clarity):
        self.plate_number = plate_number
        self.vehicle_type = vehicle_type
        self.plate_conf = plate_conf
        self.vehicle_conf = vehicle_conf
        self.plate_roi = plate_roi
        self.ocr_clarity = ocr_clarity
        self.timestamp = datetime.now()
        
        # Calculate quality score
        self.quality_score = self._calculate_quality()
    
    def _calculate_quality(self):
        """
        Calculate overall quality score
        Factors: plate confidence, vehicle confidence, OCR clarity, plate size
        """
        score = 0.0
        
        # Plate detection confidence (40% weight)
        score += self.plate_conf * 0.4
        
        # Vehicle detection confidence (20% weight)
        score += self.vehicle_conf * 0.2
        
        # OCR clarity - based on text length matching expected format (30% weight)
        # Indian plates typically 9-10 characters
        expected_length = 10
        length_diff = abs(len(self.plate_number) - expected_length)
        clarity_score = max(0, 1 - (length_diff / expected_length))
        score += clarity_score * 0.3
        
        # Plate ROI size (10% weight) - larger is usually better
        if self.plate_roi.size > 0:
            h, w = self.plate_roi.shape[:2]
            area = h * w
            # Normalize to 0-1 range (assume max good area is 50000 pixels)
            size_score = min(1.0, area / 50000)
            score += size_score * 0.1
        
        return score


class VehicleTracker:
    """Simplified tracker for best frame selection"""
    
    def __init__(self, max_disappeared=30, max_distance=150, min_frames_before_log=3):
        self.next_object_id = 0
        self.objects = {}  # ID -> centroid
        self.disappeared = {}  # ID -> frames disappeared
        self.vehicle_info = {}  # ID -> {type, plate}
        
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_frames_before_log = min_frames_before_log
        
        # Store frame candidates for each vehicle
        self.frame_candidates = defaultdict(list)  # ID -> [FrameCandidate]
        self.frame_count = defaultdict(int)  # ID -> number of frames tracked
        
    def register(self, centroid, vehicle_type):
        """Register new vehicle"""
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.vehicle_info[self.next_object_id] = {
            'type': vehicle_type,
            'plate': None,
            'confidence': 0.0
        }
        self.frame_count[self.next_object_id] = 0
        self.next_object_id += 1
        
    def deregister(self, object_id):
        """Remove tracked vehicle and return best frame if available"""
        best_candidate = None
        
        # Get best frame candidate before removing
        if object_id in self.frame_candidates and len(self.frame_candidates[object_id]) > 0:
            # Check if we have enough frames
            if self.frame_count[object_id] >= self.min_frames_before_log:
                # Select best quality frame
                candidates = self.frame_candidates[object_id]
                best_candidate = max(candidates, key=lambda x: x.quality_score)
        
        # Clean up
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.vehicle_info[object_id]
        if object_id in self.frame_candidates:
            del self.frame_candidates[object_id]
        if object_id in self.frame_count:
            del self.frame_count[object_id]
        
        return best_candidate
        
    def update(self, detections):
        """
        Update tracker with new detections
        detections: list of (centroid, vehicle_type, bbox, confidence)
        Returns: dict of {object_id: (centroid, vehicle_type)} and list of deregistered candidates
        """
        # No detections
        if len(detections) == 0:
            deregistered_candidates = []
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    candidate = self.deregister(object_id)
                    if candidate:
                        deregistered_candidates.append((object_id, candidate))
            
            return self.get_tracked_objects(), deregistered_candidates
        
        deregistered_candidates = []
        
        # Initialize new objects if tracker is empty
        if len(self.objects) == 0:
            for centroid, vehicle_type, _, conf in detections:
                self.register(centroid, vehicle_type)
        else:
            # Match existing objects to new detections
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            
            detection_centroids = [d[0] for d in detections]
            
            # Compute distance matrix
            D = np.zeros((len(object_centroids), len(detection_centroids)))
            for i, oc in enumerate(object_centroids):
                for j, dc in enumerate(detection_centroids):
                    D[i, j] = euclidean(oc, dc)
            
            # Find minimum distance matches
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            
            used_rows = set()
            used_cols = set()
            
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                    
                if D[row, col] > self.max_distance:
                    continue
                
                object_id = object_ids[row]
                self.objects[object_id] = detection_centroids[col]
                self.disappeared[object_id] = 0
                
                # Update vehicle type and confidence
                self.vehicle_info[object_id]['type'] = detections[col][1]
                self.vehicle_info[object_id]['confidence'] = detections[col][3]
                
                # Increment frame count
                self.frame_count[object_id] += 1
                
                used_rows.add(row)
                used_cols.add(col)
            
            # Handle disappeared objects
            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    candidate = self.deregister(object_id)
                    if candidate:
                        deregistered_candidates.append((object_id, candidate))
            
            # Register new detections
            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                self.register(detection_centroids[col], detections[col][1])
        
        return self.get_tracked_objects(), deregistered_candidates
    
    def get_tracked_objects(self):
        """Get all tracked objects"""
        result = {}
        
        for object_id, centroid in self.objects.items():
            result[object_id] = {
                'centroid': centroid,
                'type': self.vehicle_info[object_id]['type'],
                'plate': self.vehicle_info[object_id]['plate'],
                'confidence': self.vehicle_info[object_id]['confidence'],
                'frames_tracked': self.frame_count[object_id]
            }
        
        return result
    
    def add_frame_candidate(self, object_id, plate_number, vehicle_type,
                           plate_conf, vehicle_conf, plate_roi, ocr_clarity):
        """Add a frame candidate for this vehicle"""
        if object_id not in self.objects:
            return
        
        candidate = FrameCandidate(
            plate_number, vehicle_type,
            plate_conf, vehicle_conf, plate_roi, ocr_clarity
        )
        
        self.frame_candidates[object_id].append(candidate)
        
        # Update current plate info (will be overwritten by better candidates)
        self.vehicle_info[object_id]['plate'] = plate_number


# ============================================
# HELPER FUNCTIONS (PREPROCESSING)
# ============================================
def preprocess_plate(image, debug=False):
    """Enhanced preprocessing pipeline"""
    processed = {"original": image.copy()}
    
    h, w = image.shape[:2]
    
    # Upscale small images
    if w < 300:
        scale = 300 / w
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    processed["resized"] = image.copy()
    
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    processed["gray"] = gray
    
    # Denoise
    denoised = cv2.bilateralFilter(gray, 11, 17, 17)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    processed["enhanced"] = enhanced
    
    # Otsu threshold
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed["otsu"] = otsu
    
    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 31, 10)
    processed["adaptive"] = adaptive
    
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel)
    processed["morph"] = morph
    
    # Sharpening
    kernel_sharp = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel_sharp)
    processed["sharpened"] = sharpened
    
    # Gamma correction (Day/Night handling)
    # Brighten dark images (Night mode)
    if np.mean(gray) < 100:
        gamma = 1.5
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gamma_corrected = cv2.LUT(gray, table)
        # Apply CLAHE to gamma corrected
        gamma_enhanced = clahe.apply(gamma_corrected)
        processed["gamma"] = gamma_enhanced
    
    # Invert if dark background
    if np.mean(enhanced) < 127:
        processed["inverted"] = cv2.bitwise_not(enhanced)
    
    return processed

def deskew_plate(image):
    """Correct skewed plates"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,
                            minLineLength=image.shape[1]//4, maxLineGap=10)
    
    if lines is None:
        return image
    
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 45:
            angles.append(angle)
    
    if not angles:
        return image
    
    median_angle = np.median(angles)
    
    if abs(median_angle) > 1.0:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), 
                                  flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        return rotated
    
    return image

def is_two_line_plate(image):
    """Detect if plate is two-line format"""
    h, w = image.shape[:2]
    aspect = w / h if h > 0 else 0
    
    # Two-line: aspect ratio 1.5-2.5
    # Single-line: aspect ratio 3.5-5.5
    return aspect < 3.0

def split_two_line_plate(image):
    """Split two-line plate into top and bottom halves using robust projection"""
    h, w = image.shape[:2]
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Use Otsu's thresholding to separate text and background
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Determine massive background color (White or Black)
    # Count white pixels
    white_pixels = cv2.countNonZero(binary)
    total_pixels = h * w
    
    # Horizontal projection
    horizontal_proj = np.sum(binary, axis=1)
    
    # Define search region (middle 40%)
    start = int(h * 0.30)
    end = int(h * 0.70)
    mid_proj = horizontal_proj[start:end]
    
    if len(mid_proj) == 0:
        return image[:h//2], image[h//2:]
        
    split_index = 0
    
    # If majority is White (>50%), then Background is White. Text is Black.
    # We want to cut at the GAP (Background).
    # Gap will be mostly White (High Sum).
    # So we look for ARGMAX (Maximum White pixels).
    if white_pixels > total_pixels / 2:
        split_index = np.argmax(mid_proj)
    else:
        # Background is Black. Text is White.
        # Gap is Black (Low Sum).
        # We look for ARGMIN (Minimum White pixels).
        split_index = np.argmin(mid_proj)
    
    split_point = start + split_index
    
    # If split point is too close to edges of search area, fallback to center
    if split_index == 0 or split_index == len(mid_proj) - 1:
        split_point = h // 2
    
    # Add overlap to ensure characters aren't cut
    overlap = 5
    # Ensure bounds
    split_point = max(overlap, min(h - overlap, split_point))
    
    top = image[:split_point + overlap, :]
    bottom = image[split_point - overlap:, :]
    
    return top, bottom


# ============================================
# OCR ENGINES
# ============================================
class EasyOCREngine:
    """EasyOCR-based text recognition"""
    def __init__(self, use_gpu=True):
        import easyocr
        print("Loading EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=use_gpu, verbose=False)
        print("EasyOCR ready!")
    
    def read(self, image, detail=False):
        """Read text from image"""
        try:
            results = self.reader.readtext(image, detail=1)
            if results:
                if detail:
                    return results
                texts = [r[1] for r in results]
                confs = [r[2] for r in results]
                return " ".join(texts), float(np.mean(confs))
        except Exception as e:
            print(f"EasyOCR Error: {e}")
        return ("", 0.0) if not detail else []

class TrOCREngine:
    """TrOCR (Transformer-based) text recognition"""
    def __init__(self, use_gpu=True, model_name="microsoft/trocr-base-printed"):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        import torch
        
        print(f"Loading TrOCR: {model_name}...")
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        print(f"TrOCR ready on {self.device}!")
    
    def read(self, image, detail=False):
        import torch
        try:
            if isinstance(image, np.ndarray):
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                elif image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image)
            else:
                pil_image = image
            
            pixel_values = self.processor(images=pil_image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values, max_length=32, num_beams=4)
            
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            return (text.strip(), 0.85) if not detail else [(None, text.strip(), 0.85)]
        except Exception as e:
            print(f"TrOCR Error: {e}")
        return ("", 0.0) if not detail else []


class TesseractEngine:
    """Tesseract-based text recognition"""
    def __init__(self, config='--psm 7'):
        print("Loading Tesseract OCR...")
        self.config = config
        print("Tesseract ready!")
    
    def read(self, image, detail=False):
        """Read text from image"""
        try:
            # Ensure image is in correct format (RGB for Tesseract)
            if len(image.shape) == 2:
                rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 3:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb = image
            
            # Get data including confidence
            data = pytesseract.image_to_data(rgb, config=self.config, output_type=pytesseract.Output.DICT)
            
            texts = []
            confs = []
            
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                conf = float(data['conf'][i])
                
                if text and conf > 0:
                    texts.append(text)
                    confs.append(conf / 100.0)  # Tesseract uses 0-100, normalize to 0-1
            
            if texts:
                return " ".join(texts), float(np.mean(confs)) if confs else 0.0
                
        except Exception as e:
            print(f"Tesseract Error: {e}")
        return ("", 0.0) if not detail else []


class IndianPlateValidator:
    """Enhanced validator for Indian license plates"""
    
    @staticmethod
    def clean(text):
        """Remove noise and clean text"""
        if not text:
            return ""
        
        text = text.upper().strip()
        
        # Remove noise patterns
        for pattern in NOISE_PATTERNS:
            text = re.sub(pattern, '', text)
        
        # Remove all non-alphanumeric
        text = re.sub(r'[^A-Z0-9]', '', text)
        
        return text
    
    @staticmethod
    def should_reject(text):
        """Check if text should be rejected"""
        clean = IndianPlateValidator.clean(text)
        
        if len(clean) < 6:
            return True, f"Too short ({len(clean)} chars)"
        if len(clean) > 13:
            return True, f"Too long ({len(clean)} chars)"
        
        letters = sum(1 for c in clean if c.isalpha())
        digits = sum(1 for c in clean if c.isdigit())
        
        if letters > 7:
            return True, f"Too many letters ({letters})"
        if digits < 2:
            return True, f"Too few digits ({digits})"
        if letters == len(clean) or digits == len(clean):
            return True, "All same type"
        
        for word in REJECT_WORDS:
            if word in clean and len(word) > 3:
                return True, f"Contains '{word}'"
        
        return False, ""
    
    @staticmethod
    def smart_correct(text):
        """
        Smart OCR correction using pattern-based structure analysis.
        """
        clean_text = IndianPlateValidator.clean(text)
        if len(clean_text) < 6:
            return clean_text
        
        to_letter = {'0': 'O', '8': 'B', '1': 'I', '5': 'S', '6': 'G'}
        to_digit = {'O': '0', 'B': '8', 'I': '1', 'S': '5', 'G': '6', 'D': '0', 'L': '1', 'Z': '2'}
        
        # Try different series lengths (1, 2, 3 letters) and find best match
        best_result = clean_text
        best_score = 0
        
        for series_len in [1, 2, 3]:
            if len(clean_text) < 4 + series_len + 1:
                continue
            
            state_raw = clean_text[0:2]
            district_raw = clean_text[2:4]
            series_raw = clean_text[4:4+series_len]
            number_raw = clean_text[4+series_len:]
            
            if not number_raw:
                continue
            
            # Convert each segment to expected type
            state = ''.join(to_letter.get(c, c) if c.isdigit() else c for c in state_raw)
            district = ''.join(to_digit.get(c, c) if c.isalpha() else c for c in district_raw)
            series = ''.join(to_letter.get(c, c) if c.isdigit() else c for c in series_raw)
            number = ''.join(to_digit.get(c, c) if c.isalpha() else c for c in number_raw)
            
            result = state + district + series + number
            
            # Score this interpretation
            score = 0
            
            if state in INDIAN_STATE_CODES:
                score += 10
            
            pattern = r'^[A-Z]{2}\d{2}[A-Z]{' + str(series_len) + r'}\d{' + str(len(number)) + r'}$'
            if re.match(pattern, result):
                score += 5
            
            for p in PLATE_PATTERNS.values():
                if re.match(p, result):
                    score += 5
                    break
            
            if len(number) == 4 and number.isdigit():
                score += 3
            
            if score > best_score:
                best_score = score
                best_result = result
        
        return best_result
    
    @staticmethod
    def correct_b8_advanced(text):
        """Advanced B/8 and similar character confusion correction."""
        clean_text = IndianPlateValidator.clean(text)
        if len(clean_text) < 6:
            return clean_text
        
        corrected = IndianPlateValidator.smart_correct(clean_text)
        
        for pattern in PLATE_PATTERNS.values():
            if re.match(pattern, corrected):
                if corrected[:2] in INDIAN_STATE_CODES:
                    return corrected
        
        # Try original
        original_corrected = IndianPlateValidator.smart_correct(clean_text)
        for pattern in PLATE_PATTERNS.values():
            if re.match(pattern, original_corrected):
                if original_corrected[:2] in INDIAN_STATE_CODES:
                    return original_corrected
        
        return corrected
    
    @staticmethod
    def get_state(text):
        """Get state from plate text with fuzzy matching"""
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 2:
            return None, None
        
        code = clean[:2]
        
        if code in INDIAN_STATE_CODES:
            return code, INDIAN_STATE_CODES[code]
        
        corrected_code = ""
        for c in code:
            if c.isdigit() and c in DIGIT_TO_LETTER:
                corrected_code += DIGIT_TO_LETTER[c]
            else:
                corrected_code += c
        
        if corrected_code in INDIAN_STATE_CODES:
            return corrected_code, INDIAN_STATE_CODES[corrected_code]
        
        for state in INDIAN_STATE_CODES:
            diff = sum(c1 != c2 for c1, c2 in zip(code, state))
            if diff == 1:
                return state, INDIAN_STATE_CODES[state]
        
        return None, None
    
    @staticmethod
    def extract_plate_from_noise(text):
        """Extract valid plate from noisy OCR output."""
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 8:
            return clean
        
        STATE_CHAR_FIXES = {
            'N': 'H', '0': 'O', '1': 'I', '8': 'B', '5': 'S', '6': 'G',
        }
        COMMON_STATES = {'MH', 'DL', 'KA', 'TN', 'GJ', 'RJ', 'UP', 'HR', 'MP', 'AP', 'TS', 'WB', 'PB'}
        
        candidates = []
        for start in range(min(4, len(clean) - 7)):
            potential = clean[start:]
            state_code = potential[:2]
            
            # Special Rule: Fix HH -> MH (User Request)
            if state_code == 'HH':
                fixed_state = 'MH'
                score = 15  # High priority fix
                candidates.append((fixed_state + potential[2:], score, fixed_state))
            
            if state_code in INDIAN_STATE_CODES:
                score = 10 if state_code in COMMON_STATES else 5
                candidates.append((potential, score, state_code))
            
            chars = list(state_code)
            for i in range(2):
                if chars[i] in STATE_CHAR_FIXES:
                    fixed = list(chars)
                    fixed[i] = STATE_CHAR_FIXES[chars[i]]
                    fixed_state = ''.join(fixed)
                    if fixed_state in INDIAN_STATE_CODES:
                        score = 12 if fixed_state in COMMON_STATES else 6
                        candidates.append((fixed_state + potential[2:], score, fixed_state))
            
            fixed_both = ''.join(STATE_CHAR_FIXES.get(c, c) for c in chars)
            if fixed_both != state_code and fixed_both in INDIAN_STATE_CODES:
                score = 11 if fixed_both in COMMON_STATES else 5
                candidates.append((fixed_both + potential[2:], score, fixed_both))
        
        if candidates:
            # Sort by score
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0]
        
        return clean
    
    @staticmethod
    def match_pattern(text):
        """Match against known plate patterns"""
        clean = IndianPlateValidator.clean(text)
        for name, pattern in PLATE_PATTERNS.items():
            if re.match(pattern, clean):
                return True, name
        return False, ""
    
    @staticmethod
    def format_plate(text):
        """Format plate for display: SS DD LLL NNNN"""
        clean = IndianPlateValidator.clean(text)
        if len(clean) < 6:
            return clean
        
        if 'BH' in clean:
            m = re.match(r'^(\d{2})(BH)(\d{4})([A-Z]{2})$', clean)
            if m:
                return f"{m.group(1)} {m.group(2)} {m.group(3)} {m.group(4)}"
        
        for code in ['CD', 'CC', 'UN']:
            if code in clean:
                m = re.match(rf'^(\d{{2,3}})({code})(\d{{1,4}})$', clean)
                if m:
                    return f"{m.group(1)} {m.group(2)} {m.group(3)}"
        
        state = clean[:2]
        rest = clean[2:]
        
        district = ""
        i = 0
        while i < len(rest) and i < 2 and rest[i].isdigit():
            district += rest[i]
            i += 1
        rest = rest[i:]
        
        series = ""
        i = 0
        while i < len(rest) and i < 3 and rest[i].isalpha():
            series += rest[i]
            i += 1
        number = rest[i:]
        
        parts = [p for p in [state, district, series, number] if p]
        return ' '.join(parts)
    
    @staticmethod
    def validate(text, debug=False):
        """Full validation pipeline"""
        result = {
            "is_valid": False,
            "original": text,
            "corrected": "",
            "formatted": "",
            "state_code": None,
            "state_name": None,
            "plate_type": None,
            "rejection_reason": None,
        }
        
        if not text:
            result["rejection_reason"] = "Empty"
            return result
        
        cleaned = IndianPlateValidator.clean(text)
        cleaned = IndianPlateValidator.extract_plate_from_noise(cleaned)
        
        reject, reason = IndianPlateValidator.should_reject(cleaned)
        if reject:
            result["rejection_reason"] = reason
            return result
        
        corrected = IndianPlateValidator.correct_b8_advanced(cleaned)
        result["corrected"] = corrected
        
        is_bharat = 'BH' in corrected and re.match(r'^\d{2}BH\d{4}[A-Z]{2}$', corrected)
        is_diplomatic = bool(re.match(r'^\d{2,3}(CD|CC|UN)\d{1,4}$', corrected))
        is_military = bool(re.match(r'^\d{2,3}[A-Z]\d{5,6}[A-Z]?$', corrected))
        is_special = is_bharat or is_diplomatic or is_military
        
        if not is_special:
            state_code, state_name = IndianPlateValidator.get_state(corrected)
            if not state_code:
                result["rejection_reason"] = f"Invalid state: {corrected[:2]}"
                return result
            result["state_code"] = state_code
            result["state_name"] = state_name
        
        matches, plate_type = IndianPlateValidator.match_pattern(corrected)
        if matches:
            result["is_valid"] = True
            result["plate_type"] = plate_type
            result["formatted"] = IndianPlateValidator.format_plate(corrected)
        else:
            if result.get("state_code"):
                digits = sum(1 for c in corrected if c.isdigit())
                letters = sum(1 for c in corrected if c.isalpha())
                if 3 <= digits <= 6 and 2 <= letters <= 5:
                    result["is_valid"] = True
                    result["plate_type"] = "non_standard"
                    result["formatted"] = IndianPlateValidator.format_plate(corrected)
                else:
                    result["rejection_reason"] = "Invalid format"
            else:
                result["rejection_reason"] = "Invalid format"
        
        return result

    @staticmethod
    def calculate_ocr_clarity(raw_text, validated_text):
        """Calculate OCR clarity score (compatibility with existing FrameCandidate)"""
        if not raw_text or not validated_text:
            return 1.0
        
        raw_clean = IndianPlateValidator.clean(raw_text)
        diff_count = sum(1 for a, b in zip(raw_clean, validated_text) if a != b)
        diff_count += abs(len(raw_clean) - len(validated_text))
        
        clarity = diff_count / max(len(validated_text), 1)
        return min(1.0, clarity)


class VehicleRecognitionSystem:
    """Main system integrating all components"""
    
    def __init__(self, plate_model_path, vehicle_model_path, ocr_engine="easyocr", use_gpu=True):
        print("Initializing Vehicle Recognition System...")
        
        # Automatic GPU Check
        import torch
        if use_gpu and torch.cuda.is_available():
            self.device = 'cuda'
            print("✓ GPU Found: using CUDA")
        else:
            self.device = 'cpu'
            if use_gpu:
                print("! GPU not found or unavailable. Falling back to CPU.")
            else:
                print("Using CPU as requested.")
        
        print(f"Active Device: {self.device}")

        # Load YOLO models
        print("Loading plate detection model...")
        self.plate_detector = YOLO(plate_model_path)
        
        print("Loading vehicle classification model...")
        self.vehicle_detector = YOLO(vehicle_model_path)
        
        # Initialize OCR
        use_ocr_gpu = (self.device == 'cuda')
        if ocr_engine.lower() == "trocr":
            self.ocr = TrOCREngine(use_gpu=use_ocr_gpu)
        elif ocr_engine.lower() == "tesseract":
            self.ocr = TesseractEngine()
        else:
            self.ocr = EasyOCREngine(use_gpu=use_ocr_gpu)
        
        # Initialize tracker
        self.tracker = VehicleTracker(
            max_disappeared=30,
            max_distance=150,
            min_frames_before_log=3
        )
        
        self.validator = IndianPlateValidator()
        self.detected_plates = set()
        
        print("✓ System ready!\n")
        print("Best Frame Selection Enabled:")
        print("  - Minimum frames before detection: 3")
        print("  - Quality factors: Conf, OCR clarity, ROI\n")
    
    def _read_single(self, plate_img, debug=False):
        """Read single plate region with multiple preprocessing attempts"""
        processed = preprocess_plate(plate_img)
        
        candidates = []
        
        versions_to_try = ["resized", "enhanced", "otsu", "adaptive", "morph", "sharpened"]
        if "gamma" in processed:
            versions_to_try.append("gamma")
        if "inverted" in processed:
            versions_to_try.append("inverted")
        
        for version in versions_to_try:
            if version not in processed:
                continue
            
            text, conf = self.ocr.read(processed[version])
            
            if text:
                clean_text = IndianPlateValidator.clean(text)
                validation = IndianPlateValidator.validate(text, debug=False)
                
                candidates.append({
                    "text": text,
                    "clean": clean_text,
                    "conf": conf,
                    "valid": validation["is_valid"],
                    "corrected": validation.get("corrected", clean_text),
                    "formatted": validation.get("formatted", clean_text),
                    "version": version
                })
        
        # Priority: valid plates first, then by confidence
        valid_candidates = [c for c in candidates if c["valid"]]
        
        if valid_candidates:
            best = max(valid_candidates, key=lambda x: x["conf"])
            return best["corrected"], best["conf"]
        
        # No valid - return highest confidence
        if candidates:
            best = max(candidates, key=lambda x: x["conf"])
            return best["clean"], best["conf"]
        
        return "", 0.0

    def read_plate_multipass(self, plate_img, debug=False):
        """Multi-pass OCR with preprocessing variants."""
        # Deskew first
        plate_img = deskew_plate(plate_img)
        
        # Check for two-line plate
        if is_two_line_plate(plate_img):
            top, bottom = split_two_line_plate(plate_img)
            
            # Read both halves
            top_text, top_conf = self._read_single(top, debug)
            bottom_text, bottom_conf = self._read_single(bottom, debug)
            
            # Combine
            combined = top_text + bottom_text
            avg_conf = (top_conf + bottom_conf) / 2 if (top_conf > 0 and bottom_conf > 0) else max(top_conf, bottom_conf)
            
            return combined, avg_conf
        
        return self._read_single(plate_img, debug)

    def process_frame(self, frame, run_ocr=True, imgsz=320):
        """Process single frame"""
        h, w = frame.shape[:2]
        
        # Detect vehicles
        # COCO IDs: 2=car, 3=motorcycle, 5=bus, 7=truck (often matches larger vehicles/autos)
        # User requested: car, Auto, motorbike, bus. 
        # We include 'truck' to catch larger vehicles or Autos misclassified as trucks.
        vehicle_results = self.vehicle_detector(frame, conf=0.3, verbose=False, device=self.device, imgsz=imgsz, classes=[2, 3, 5, 7])[0]
        
        detections = []
        vehicle_boxes = {}
        
        for box in vehicle_results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            vehicle_type = vehicle_results.names[cls]
            
            # Rename for user preference
            if vehicle_type == 'motorcycle':
                vehicle_type = 'motorbike'
            
            centroid = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            
            detections.append((centroid, vehicle_type, (x1, y1, x2, y2), conf))
            vehicle_boxes[centroid] = (x1, y1, x2, y2, conf)
        
    def log_to_csv(self, candidate):
        """Save detection to CSV file"""
        filename = 'detected_plates.csv'
        file_exists = os.path.isfile(filename)
        
        try:
            with open(filename, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(['Timestamp', 'Plate Number', 'Vehicle Type', 'Confidence', 'Quality Score'])
                
                writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    candidate.plate_number,
                    candidate.vehicle_type,
                    f"{candidate.plate_conf:.2f}",
                    f"{candidate.quality_score:.2f}"
                ])
        except Exception as e:
            print(f"Error saving to CSV: {e}")

    def process_frame(self, frame, run_ocr=True, imgsz=320):
        """Process single frame"""
        h, w = frame.shape[:2]
        
        # Detect vehicles
        # COCO IDs: 2=car, 3=motorcycle, 5=bus, 7=truck (often matches larger vehicles/autos)
        # User requested: car, Auto, motorbike, bus. 
        # We include 'truck' to catch larger vehicles or Autos misclassified as trucks.
        vehicle_results = self.vehicle_detector(frame, conf=0.3, verbose=False, device=self.device, imgsz=imgsz, classes=[2, 3, 5, 7])[0]
        
        detections = []
        vehicle_boxes = {}
        
        for box in vehicle_results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            vehicle_type = vehicle_results.names[cls]
            
            # Rename for user preference
            if vehicle_type == 'motorcycle':
                vehicle_type = 'motorbike'
            
            centroid = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            
            detections.append((centroid, vehicle_type, (x1, y1, x2, y2), conf))
            vehicle_boxes[centroid] = (x1, y1, x2, y2, conf)
        
        # Update tracker
        tracked_objects, deregistered_candidates = self.tracker.update(detections)
        
        # Process best candidates from deregistered vehicles
        for obj_id, candidate in deregistered_candidates:
            if candidate.plate_number not in self.detected_plates:
                self.detected_plates.add(candidate.plate_number)
                print(f"✓ DETECTED (Quality: {candidate.quality_score:.2f}): {candidate.plate_number} | {candidate.vehicle_type}")
                self.log_to_csv(candidate)
        
        # Detect license plates (Always detect boxes, but skip OCR text reading if run_ocr=False)
        plate_results = self.plate_detector(frame, conf=0.25, verbose=False, device=self.device, imgsz=imgsz)[0]
        plate_detections_for_display = []
        
        for box in plate_results.boxes:
            px1, py1, px2, py2 = map(int, box.xyxy[0])
            plate_conf = float(box.conf[0])
            
            # Extract plate region
            plate_roi = frame[py1:py2, px1:px2]
            
            if plate_roi.size > 0:
                # Add detection box to display list (initially without text)
                
                if run_ocr:
                    # NEW: Use multipass OCR with smart validation
                    raw_text, ocr_conf = self.read_plate_multipass(plate_roi)
                    
                    # Further validate using full pipeline
                    validation = self.validator.validate(raw_text)
                    
                    if validation["is_valid"]:
                        validated_plate = validation["formatted"]
                        # Add to display list
                        plate_detections_for_display.append(((px1, py1, px2, py2), validated_plate, plate_conf))
                        
                        # Calculate OCR clarity
                        ocr_clarity = self.validator.calculate_ocr_clarity(raw_text, validation["corrected"])
                        
                        # Find closest vehicle
                        plate_center = (int((px1 + px2) / 2), int((py1 + py2) / 2))
                        
                        min_dist = float('inf')
                        closest_id = None
                        
                        for obj_id, obj_data in tracked_objects.items():
                            dist = euclidean(plate_center, obj_data['centroid'])
                            if dist < min_dist:
                                min_dist = dist
                                closest_id = obj_id
                        
                        # Add frame candidate to tracker
                        if closest_id is not None and min_dist < 200:
                            obj_data = tracked_objects[closest_id]
                            
                            self.tracker.add_frame_candidate(
                                closest_id,
                                validated_plate,
                                obj_data['type'],
                                plate_conf,
                                obj_data['confidence'],
                                plate_roi,
                                ocr_clarity
                            )
                else:
                    # Just draw the box if we're not running OCR
                    plate_detections_for_display.append(((px1, py1, px2, py2), "", plate_conf))
        
        return tracked_objects, plate_detections_for_display
    
    def draw_annotations(self, frame, tracked_objects, plate_detections=None):
        """Draw tracking info on frame"""
        h, w = frame.shape[:2]
        
        # Draw tracked vehicles
        for obj_id, data in tracked_objects.items():
            cx, cy = data['centroid']
            vehicle_type = data['type']
            plate = data['plate']
            frames_tracked = data['frames_tracked']
            
            # Color: Blue for tracking
            color = (255, 128, 0)
            
            # Draw centroid
            cv2.circle(frame, (cx, cy), 5, color, -1)
            
            # Draw info with white background and black text
            label = f"ID:{obj_id} | {vehicle_type} | F:{frames_tracked}"
            if plate:
                label += f" | {plate}"
            
            # Get text size for background rectangle
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            
            # Draw white background rectangle
            cv2.rectangle(frame, 
                         (cx - 100, cy - 35), 
                         (cx - 100 + text_width + 10, cy - 35 + text_height + 10),
                         (255, 255, 255), -1)
            
            # Draw black text
            cv2.putText(frame, label, (cx - 95, cy - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Draw live plate detections (Green Boxes)
        if plate_detections:
            for (x1, y1, x2, y2), text, conf in plate_detections:
                # Draw green bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"{text} {conf:.0%}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Show stats with white background and black text
        stats_label = f"Tracked: {len(tracked_objects)} | Detected: {len(self.detected_plates)}"
        (stats_width, stats_height), baseline = cv2.getTextSize(
            stats_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )
        
        # Draw white background for stats
        cv2.rectangle(frame, (5, 5), (15 + stats_width, 15 + stats_height), (255, 255, 255), -1)
        
        # Draw black text for stats
        cv2.putText(frame, stats_label, 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        return frame
    
    def run_webcam(self, camera_id=0, video_path=None, display_width=1280, save_output=True, ocr_interval=5, imgsz=320):
        """Run real-time detection on webcam or video file"""
        if video_path:
            cap = cv2.VideoCapture(video_path)
            print(f"Loading video: {video_path}")
        else:
            cap = cv2.VideoCapture(camera_id)
            print(f"Opening camera: {camera_id}")
        
        if not cap.isOpened():
            print("✗ Cannot open camera")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30  # Default FPS if unable to get from source
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if saving output
        out = None
        if save_output:
            if video_path:
                # Extract filename and create output name
                import os
                filename = os.path.basename(video_path)
                name, ext = os.path.splitext(filename)
                output_path = f"output_{name}.mp4"
            else:
                # For webcam, create timestamped output
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"output_webcam_{timestamp}.mp4"
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
            print(f"Saving output to: {output_path}")
            
        print(f"Performance Optimization: OCR Interval = {ocr_interval} frames")
        print(f"Performance Optimization: Inference Size = {imgsz}")
        print("Press 'q' to quit")
        
        # Create named window with normal size
        cv2.namedWindow('Vehicle Recognition System - Best Frame Selection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Vehicle Recognition System - Best Frame Selection', display_width, int(display_width * 9/16))
        
        # Initialize FPS queue with 4.0 as requested to "start from 4"
        fps_queue = deque([4.0] * 30, maxlen=30)
        frame_count = 0
        
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Get frame dimensions
            h, w = frame.shape[:2]
            
            # Process frame
            run_ocr = (frame_count % ocr_interval == 0)
            tracked_objects, plate_detections = self.process_frame(frame, run_ocr=run_ocr, imgsz=imgsz)
            
            # Draw annotations
            annotated_frame = self.draw_annotations(frame, tracked_objects, plate_detections)
            
            # Calculate FPS
            fps = 1 / (time.time() - start_time)
            fps_queue.append(fps)
            avg_fps = sum(fps_queue) / len(fps_queue)
            
            # Draw FPS with white background and black text
            fps_label = f"FPS: {avg_fps:.1f}"
            (fps_width, fps_height), baseline = cv2.getTextSize(
                fps_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            
            # Draw white background for FPS
            cv2.rectangle(annotated_frame, 
                         (w - 160, 5), 
                         (w - 160 + fps_width + 10, 5 + fps_height + 10),
                         (255, 255, 255), -1)
            
            # Draw black text for FPS
            cv2.putText(annotated_frame, fps_label, (w - 155, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            # Save frame to output video
            if out is not None:
                out.write(annotated_frame)
            
            cv2.imshow('Vehicle Recognition System - Best Frame Selection', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if out is not None:
            out.release()
            print(f"\n✓ Output video saved successfully!")
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Real-Time Vehicle Recognition System')
    parser.add_argument('--plate-model', required=True, help='Path to plate detection model (.pt)')
    parser.add_argument('--vehicle-model', required=True, help='Path to vehicle classification model (.pt)')
    parser.add_argument('--camera', type=int, default=1, help='Camera ID (default: 1)')
    parser.add_argument('--video', type=str, help='Path to video file (overrides --camera)')
    parser.add_argument('--min-frames', type=int, default=3, help='Minimum frames before detection (default: 3)')
    parser.add_argument('--display-width', type=int, default=1280, help='Display window width (default: 1280)')
    parser.add_argument('--no-save', action='store_true', help='Do not save output video')
    parser.add_argument('--ocr', type=str, default='easyocr', choices=['easyocr', 'trocr', 'tesseract'], help='OCR engine to use (default: easyocr)')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage (fixes standard torch/GPU crashes)')
    parser.add_argument('--ocr-interval', type=int, default=5, help='Run OCR every N frames to improve FPS (default: 5)')
    parser.add_argument('--imgsz', type=int, default=320, help='Inference size (lower = faster, default: 320 for CPU)')
    parser.add_argument('--no-ocr', action='store_true', help='Disable OCR completely (detection only)')
    
    args = parser.parse_args()
    
    try:
        system = VehicleRecognitionSystem(
            args.plate_model,
            args.vehicle_model,
            ocr_engine=args.ocr,
            use_gpu=not args.cpu
        )
        
        # Update min frames setting if provided
        system.tracker.min_frames_before_log = args.min_frames
        
        system.run_webcam(
            args.camera, 
            args.video, 
            args.display_width, 
            save_output=not args.no_save, 
            ocr_interval=999999 if args.no_ocr else args.ocr_interval,
            imgsz=args.imgsz
        )
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("\nTry running with --cpu --imgsz 320 --no-ocr to debug.")


if __name__ == "__main__":
    main()