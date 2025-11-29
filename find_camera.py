import cv2

def list_cameras():
    """Test different camera indices to find which one works"""
    print("Searching for cameras...")
    
    # Test indices 0 through 9
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✅ Camera found at index {i}")
                # Try to get camera name if possible
                backend = cap.getBackendName()
                print(f"   Backend: {backend}")
            else:
                print(f"❌ Camera at index {i} opens but can't read frames")
            cap.release()
        else:
            print(f"❌ No camera at index {i}")
    
    print("\nCamera search completed.")

if __name__ == "__main__":
    list_cameras()