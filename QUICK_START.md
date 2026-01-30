# Quick Reference Guide

## 🚀 Most Common Commands

### 1. Run with Webcam (Default)
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt
```

### 2. Run with Video File
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --video "path/to/video.mp4"
```

### 3. Fast Mode (Better FPS on CPU)
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --cpu --ocr-interval 10 --imgsz 320
```

### 4. Maximum Speed (Detection Only - No OCR)
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --no-ocr --imgsz 256
```

### 5. Test Which Camera Works
```bash
python test_cameras.py
```

## 🎯 One-Click Run

### Windows
```bash
run.bat
```

## 📊 Output Files

After running, you'll get:
- **detected_plates.csv** - All detections with timestamps
- **output_webcam_YYYYMMDD_HHMMSS.mp4** - Recorded video with annotations

## 🔑 Key Controls

- **Press 'q'** - Stop the program and save
- **Green boxes** - Real-time plate detections
- **Blue dots** - Tracked vehicles
- **White labels** - Vehicle info and plate numbers

## 💡 Pro Tips

1. **Better Accuracy**: Use default settings
2. **Better Speed**: Add `--cpu --ocr-interval 15`
3. **Save Bandwidth**: Use `--no-save` to skip video recording
4. **Different Camera**: Use `--camera 0` or `--camera 2`
5. **Check Results**: Open `detected_plates.csv` in Excel

## 🐛 If Something's Wrong

### Camera won't open?
```bash
python test_cameras.py
# Then use: --camera <working_id>
```

### Too slow?
```bash
# Add these flags:
--cpu --ocr-interval 15 --imgsz 256
```

### OCR not working?
```bash
# Try Tesseract instead:
--ocr tesseract
```

---
Need more help? Check **README.md**
