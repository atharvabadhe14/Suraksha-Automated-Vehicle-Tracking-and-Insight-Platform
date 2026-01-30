"""
Camera Connection Tester
Tests available camera devices and reports their capabilities
"""
import cv2
import sys

print("="*60)
print("Camera Connection Tester")
print("="*60)
print("\nScanning for available cameras (IDs 0-4)...\n")

working_cameras = []

for i in range(5):
    print(f"Testing Camera {i}...", end=" ")
    cap = cv2.VideoCapture(i)
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            height, width = frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            print(f"[OK] WORKING")
            print(f"  |-- Resolution: {width}x{height}")
            print(f"  |-- FPS: {fps:.1f}")
            
            working_cameras.append(i)
        else:
            print(f"[X] FAILED")
            print(f"  |-- Camera opened but cannot read frames")
        cap.release()
    else:
        print(f"[X] NOT AVAILABLE")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)

if working_cameras:
    print(f"\n[OK] Found {len(working_cameras)} working camera(s): {working_cameras}")
    print(f"\nRecommended camera ID: {working_cameras[0]}")
    print(f"\nTo use this camera, run:")
    print(f"  python main.py --plate-model best.pt --vehicle-model yolov8n.pt --camera {working_cameras[0]}")
else:
    print("\n[X] No working cameras found!")
    print("\nTroubleshooting:")
    print("  1. Check if camera is properly connected")
    print("  2. Check if camera is being used by another application")
    print("  3. Try restarting your computer")
    print("  4. Check camera permissions in Windows settings")

print("\n" + "="*60)

