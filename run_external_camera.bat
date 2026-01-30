@echo off
echo ============================================================
echo  Real-Time Vehicle Recognition - EXTERNAL CAMERA
echo ============================================================
echo.
echo Starting system with:
echo - Plate Model: best.pt (NEW MODEL)
echo - Vehicle Model: yolov8n.pt  
echo - Camera: External Camera (ID: 1)
echo - OCR: EasyOCR
echo.
echo Controls:
echo   Press 'Q' to stop and save
echo.
echo Output:
echo   - detected_plates.csv (detection log)
echo   - output_webcam_[timestamp].mp4 (recorded video)
echo.
echo ============================================================
echo.

python main.py --plate-model best.pt --vehicle-model yolov8n.pt --camera 1

echo.
echo ============================================================
echo System stopped. Check the output files!
echo ============================================================
pause
