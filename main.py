import cv2
import numpy as np
import os
from collections import deque
from playsound import playsound


class SoccerBallJuggleCounter:
    def __init__(self):
        self.juggle_count = 0
        self.trajectory = deque(maxlen=30)
        self.state = "SEARCHING"
        self.min_juggle_height = 50
        self.ground_level = None
        self.frame_count = 0

    def detect_soccer_ball(self, frame):
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Soccer ball color ranges - ADJUST THESE BASED ON YOUR BALL'S COLOR
            # For white/black soccer ball:
            lower_white = np.array([0, 0, 150])    # Lower brightness threshold
            upper_white = np.array([180, 80, 255]) # Upper brightness threshold
            
            # For colored balls, you might need different ranges
            # Example for orange ball:
            # lower_orange = np.array([5, 150, 150])
            # upper_orange = np.array([15, 255, 255])
            
            mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Clean up the mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            ball_contour = None
            max_circularity = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                # Adjust area range based on your video
                if 50 < area < 3000:  # Ball size range
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        # Look for the most circular contour
                        if circularity > 0.5 and circularity > max_circularity:
                            max_circularity = circularity
                            ball_contour = contour
            
            return ball_contour
        except Exception as e:
            print(f"Error in ball detection: {e}")
            return None

    def update_state_machine(self, ball_position, frame_height):
        if self.ground_level is None:
            self.ground_level = frame_height - 50  # Ground is near bottom
        
        current_height = ball_position[1] if ball_position else frame_height
        
        if self.state == "SEARCHING" and ball_position:
            self.state = "TRACKING"
            self.trajectory.append(ball_position)
            print("🎯 Ball found! Starting tracking...")
            
        elif self.state == "TRACKING":
            if ball_position:
                self.trajectory.append(ball_position)
                # Detect juggle (ball moving upward after hitting foot)
                if len(self.trajectory) >= 5:
                    recent_heights = [pos[1] for pos in list(self.trajectory)[-5:]]
                    # Check for local minimum (ball was hit upward)
                    if (recent_heights[-3] > recent_heights[-2] and 
                        recent_heights[-2] < recent_heights[-1] and
                        abs(recent_heights[-2] - recent_heights[-1]) > 10):  # Significant upward movement
                        self.state = "JUGGLING"
                        self.juggle_count += 1
                        print(f"⚽ Juggle #{self.juggle_count} detected!")
            else:
                self.state = "SEARCHING"
                print("🔍 Lost ball... searching")
                
        elif self.state == "JUGGLING":
            if not ball_position or current_height >= self.ground_level:
                self.state = "DROPPED"
                print("💥 Ball dropped!")
            else:
                self.trajectory.append(ball_position)
                
        elif self.state == "DROPPED":
            if ball_position and current_height < self.ground_level - 30:
                self.state = "TRACKING"
                self.trajectory.append(ball_position)
                print("🔄 Ball picked up again!")
            else:
                self.state = "SEARCHING"

    def list_video_files(self):
        """Show available video files in current directory"""
        video_extensions = ['.mp4', '.avi', '.mov', '.wmv', '.mkv']
        video_files = []
        
        print("\n📁 Looking for video files in current directory...")
        for file in os.listdir('.'):
            if any(file.lower().endswith(ext) for ext in video_extensions):
                video_files.append(file)
                print(f"   ✅ Found: {file}")
        
        if not video_files:
            print("   ❌ No video files found. Please add a video file to this folder.")
            print("   Supported formats: MP4, AVI, MOV, WMV, MKV")
        
        return video_files

    def process_video_file(self, video_path):
        if not os.path.exists(video_path):
            print(f"❌ Error: Video file '{video_path}' not found!")
            return False
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open video file '{video_path}'")
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"🎥 Video loaded successfully!")
        print(f"   File: {video_path}")
        print(f"   FPS: {fps:.1f}")
        print(f"   Duration: {duration:.1f} seconds")
        print(f"   Total frames: {total_frames}")
        print("\n🎮 Controls:")
        print("   'q' = quit")
        print("   'r' = reset counter")
        print("   'p' = pause/resume")
        print("   's' = skip 30 frames forward")
        print("   'a' = skip 30 frames backward")
        
        paused = False
        self.frame_count = 0
        
        while cap.isOpened():
            if not paused:
                ret, frame = cap.read()
                self.frame_count += 1
                if not ret:
                    print("✅ End of video reached")
                    break
            
            if ret:
                ball_contour = self.detect_soccer_ball(frame)
                ball_position = None
                
                if ball_contour is not None:
                    M = cv2.moments(ball_contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        ball_position = (cx, cy)
                        
                        # Draw ball detection
                        cv2.drawContours(frame, [ball_contour], -1, (0, 255, 0), 2)
                        cv2.circle(frame, ball_position, 5, (0, 0, 255), -1)
                
                self.update_state_machine(ball_position, frame.shape[0])
                
                # Draw trajectory
                for i in range(1, len(self.trajectory)):
                    cv2.line(frame, self.trajectory[i-1], self.trajectory[i], (255, 0, 0), 2)
                
                # Display information
                cv2.putText(frame, f"Juggles: {self.juggle_count}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(frame, f"State: {self.state}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"Frame: {self.frame_count}/{total_frames}", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, "q=quit r=reset p=pause s=forward a=back", (10, frame.shape[0]-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                cv2.imshow('Soccer Ball Juggle Counter', frame)
            
            key = cv2.waitKey(0 if paused else 1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.juggle_count = 0
                self.trajectory.clear()
                self.state = "SEARCHING"
                print("🔄 Counter reset!")
            elif key == ord('p'):
                paused = not paused
                print("⏸️ Paused" if paused else "▶️ Resumed")
            elif key == ord('s') and paused:  # Skip forward
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(self.frame_count + 30, total_frames - 1))
                self.frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                print(f"⏩ Skipped to frame {self.frame_count}")
            elif key == ord('a') and paused:  # Skip backward
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(self.frame_count - 30, 0))
                self.frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                print(f"⏪ Back to frame {self.frame_count}")
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n🎯 Final Results:")
        print(f"   Total Juggles: {self.juggle_count}")
        return True

def main():
    counter = SoccerBallJuggleCounter()
    
    print("=== ⚽ Soccer Ball Juggle Counter ===")
    print("This program counts soccer ball juggles from video files.")
    
    # List available video files
    video_files = counter.list_video_files()
    
    if not video_files:
        print("\n💡 How to use:")
        print("1. Record a video of soccer ball juggling")
        print("2. Save it as MP4, AVI, MOV, or WMV format")
        print("3. Copy the video file to this folder:")
        print(f"   {os.getcwd()}")
        print("4. Run this program again")
        return
    
    # If only one video file, use it automatically
    if len(video_files) == 1:
        video_choice = video_files[0]
        print(f"\n🎥 Using the only video found: {video_choice}")
    else:
        # Let user choose which video to use
        print(f"\n📹 Found {len(video_files)} video files:")
        for i, file in enumerate(video_files, 1):
            print(f"   {i}. {file}")
        
        try:
            choice = int(input("\nEnter the number of the video to process: ")) - 1
            if 0 <= choice < len(video_files):
                video_choice = video_files[choice]
            else:
                print("❌ Invalid choice!")
                return
        except ValueError:
            print("❌ Please enter a valid number!")
            return
    
    # Process the selected video
    print(f"\n🚀 Starting analysis of: {video_choice}")
    counter.process_video_file(video_choice)

if __name__ == "__main__":
    main()