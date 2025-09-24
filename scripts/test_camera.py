#!/usr/bin/env python3
"""
Camera Test Script
This script helps test camera connectivity before running inference.
"""

import cv2
import sys

def test_camera(camera_index=0):
    """Test camera connectivity"""
    print(f"Testing camera {camera_index}...")
    
    # Try to open camera
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"❌ Error: Could not open camera {camera_index}")
        return False
    
    # Get camera properties
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"✅ Camera {camera_index} opened successfully")
    print(f"   Resolution: {int(width)}x{int(height)}")
    print(f"   FPS: {fps}")
    
    # Test frame capture
    ret, frame = cap.read()
    if not ret:
        print("❌ Error: Could not read frame from camera")
        cap.release()
        return False
    
    print(f"✅ Frame capture successful")
    print(f"   Frame shape: {frame.shape}")
    
    print("\nTesting camera stream for 5 seconds...")
    
    # Test live feed without display
    frame_count = 0
    import time
    start_time = time.time()
    
    try:
        while time.time() - start_time < 5:  # Test for 5 seconds
            ret, frame = cap.read()
            if not ret:
                print("Error reading frame")
                break
            
            frame_count += 1
            
            # Print progress every 30 frames
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                print(f"   Frames captured: {frame_count}, FPS: {fps:.1f}")
                
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    
    finally:
        cap.release()
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\n✅ Camera test completed.")
        print(f"   Total frames: {frame_count}")
        print(f"   Duration: {elapsed:.1f}s")
        print(f"   Average FPS: {fps:.1f}")
    
    return True

def find_available_cameras():
    """Find all available cameras"""
    print("Scanning for available cameras...")
    available_cameras = []
    
    for i in range(10):  # Check first 10 camera indices
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_cameras.append(i)
                print(f"✅ Camera {i} is available")
            cap.release()
    
    if not available_cameras:
        print("❌ No cameras found")
    else:
        print(f"\nFound {len(available_cameras)} camera(s): {available_cameras}")
    
    return available_cameras

def main():
    print("=" * 50)
    print("Camera Connectivity Test")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        try:
            camera_index = int(sys.argv[1])
            print(f"Testing specific camera: {camera_index}")
            test_camera(camera_index)
        except ValueError:
            print("Invalid camera index. Please provide a number.")
    else:
        # Find available cameras
        available_cameras = find_available_cameras()
        
        if available_cameras:
            print(f"\nTesting default camera (index {available_cameras[0]})...")
            test_camera(available_cameras[0])
        else:
            print("\nNo cameras available for testing.")
            print("\nTroubleshooting tips:")
            print("1. Make sure your camera is connected")
            print("2. Check if other applications are using the camera")
            print("3. Try different camera indices (0, 1, 2, etc.)")
            print("4. Restart your computer if needed")

if __name__ == "__main__":
    main()