# Real-Time Vehicle & License Plate Recognition System

A sophisticated **Automatic Number Plate Recognition (ANPR)** system designed specifically for Indian license plates with real-time vehicle tracking and best frame selection.

## 🚀 Features

- **Dual YOLO Detection**: Vehicle classification + license plate detection
- **Best Frame Selection**: Automatically selects the best quality frame for each vehicle
- **Multi-Pass OCR**: Uses multiple preprocessing techniques for accurate text extraction
- **Indian Plate Validation**: Smart validation with state code correction
- **Real-Time Tracking**: Vehicle tracking with unique IDs
- **CSV Logging**: Saves all detections with timestamps and quality scores

## 📋 Requirements

Install all dependencies:

```bash
pip install ultralytics opencv-python numpy pytesseract easyocr scipy pillow
```

## 🎯 Quick Start

### Basic Usage (Webcam)
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt
```

### Run on Video File
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --video path/to/video.mp4
```

### High-Performance Mode (Faster FPS)
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --cpu --imgsz 320 --ocr-interval 10
```

## 🎚️ Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--plate-model` | **Required** | Path to license plate detection model (best.pt) |
| `--vehicle-model` | **Required** | Path to vehicle classification model (yolov8n.pt) |
| `--camera` | 1 | Camera ID for webcam |
| `--video` | None | Video file path (overrides camera) |
| `--ocr` | easyocr | OCR engine: 'easyocr' or 'tesseract' |
| `--ocr-interval` | 5 | Run OCR every N frames (higher = faster) |
| `--imgsz` | 320 | YOLO inference size (lower = faster) |
| `--min-frames` | 3 | Minimum frames before logging detection |
| `--display-width` | 1280 | Display window width |
| `--cpu` | False | Force CPU usage (disable GPU) |
| `--no-save` | False | Don't save output video |
| `--no-ocr` | False | Detection only (no text recognition) |

## 📊 How It Works

### 1. **Vehicle Detection**
- Detects vehicles (car, motorbike, bus, truck, auto)
- Tracks each vehicle with a unique ID
- Calculates centroid for tracking

### 2. **License Plate Detection**
- Uses your custom-trained `best.pt` model
- Detects license plate bounding boxes

### 3. **Best Frame Selection**
- Collects multiple frames for each vehicle
- Scores each frame based on:
  - Plate detection confidence (40%)
  - Vehicle detection confidence (20%)
  - OCR text clarity (30%)
  - Plate ROI size (10%)
- Selects the **best quality** frame when vehicle leaves

### 4. **OCR & Validation**
- Multi-pass preprocessing (deskewing, CLAHE, Otsu, adaptive threshold)
- Handles two-line plates automatically
- Smart character correction (B/8, O/0, I/1, etc.)
- Validates against Indian state codes
- Formats output (e.g., "MH 12 AB 1234")

## 📸 Output

### Screen Display
- Green boxes: Detected license plates with live OCR
- Blue dots: Tracked vehicle centroids with IDs
- White labels: Vehicle info, plate number, frame count
- Top-left: Tracking stats
- Top-right: Real-time FPS

### CSV Log (`detected_plates.csv`)
Each detection is logged with:
- Timestamp
- Plate Number (formatted)
- Vehicle Type
- Detection Confidence
- Quality Score

### Video Output
Saved as `output_webcam_<timestamp>.mp4` or `output_<videoname>.mp4`

## 🎨 Examples

### Test Camera Connection
```bash
python test_cameras.py
```

### Run with Tesseract OCR
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --ocr tesseract
```

### High FPS Mode (Detection Only)
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --no-ocr --imgsz 256
```

### Process Video Without Saving
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --video input.mp4 --no-save
```

## 🔧 Troubleshooting

### Low FPS
- Use `--cpu` mode
- Increase `--ocr-interval` (e.g., 10 or 15)
- Decrease `--imgsz` (e.g., 256)
- Use `--no-ocr` for detection-only mode

### Camera Not Opening
- Run `python test_cameras.py` to find correct camera ID
- Use `--camera 0` or `--camera 2` to try different IDs

### Poor OCR Results
- Ensure good lighting conditions
- Try different OCR engines (`--ocr tesseract` vs `--ocr easyocr`)
- Check if pytesseract is installed correctly

## 📖 Understanding the System

### Vehicle Types Detected
- **car** - Standard cars
- **motorbike** - Motorcycles and scooters
- **bus** - Buses
- **truck** - Trucks and auto-rickshaws

### Indian Plate Patterns Supported
- Standard: `MH 12 AB 1234`
- Old format: `MH 12 1234`
- Bharat series: `22 BH 1234 AB`
- Diplomatic: `123 CD 1234`
- Military plates

### State Codes
All 36 Indian states and UTs recognized (MH, DL, KA, TN, etc.)
Smart correction for common OCR errors (e.g., "HH" → "MH")

## 🚀 Performance Tips

1. **For Best Accuracy**: Use default settings with EasyOCR
2. **For Best Speed**: Use `--cpu --ocr-interval 15 --imgsz 256`
3. **For Balance**: Use `--ocr-interval 5 --imgsz 320` (default)

## 📝 Notes

- The system automatically handles day/night conditions
- Two-line plates are split and merged automatically
- Quality scoring ensures only the best detections are logged
- Duplicate plates are filtered automatically

## 🆕 Updates

- ✅ Updated to use new `best.pt` model
- ✅ Best frame selection algorithm
- ✅ Multi-pass OCR with intelligent preprocessing
- ✅ Smart Indian plate validation
- ✅ Real-time vehicle tracking
- ✅ CSV logging with quality metrics

---

**Enjoy your enhanced ANPR system! 🎉**
