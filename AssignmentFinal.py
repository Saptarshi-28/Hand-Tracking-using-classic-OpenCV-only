import cv2
import numpy as np
import time

class HandTracker:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        
        self.lower_skin = np.array([0, 30, 60])
        self.upper_skin = np.array([25, 255, 255])
        
        self.fingertips = []
        self.min_distance = 9999
        self.state = "SAFE"
        
        self.screen_width = 1920
        self.screen_height = 1080
        
        self.box_x = self.screen_width // 2 - 150
        self.box_y = self.screen_height // 2 - 150
        self.box_size = 300
        
        self.DANGER = 60
        self.WARNING = 150
        
        self.prev_time = time.time()
        self.fps = 0
        self.frame_count = 0

    def find_hand(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
        
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, None
        
        largest = max(contours, key=cv2.contourArea)
        
        if cv2.contourArea(largest) < 5000:
            return None, None
        
        x, y, w, h = cv2.boundingRect(largest)
        return largest, (x, y, w, h)

    def find_fingertips(self, hand):
        if hand is None:
            return []
        
        try:
            epsilon = 0.001 * cv2.arcLength(hand, True)
            approx = cv2.approxPolyDP(hand, epsilon, True)
            
            hull = cv2.convexHull(approx, returnPoints=False)
            
            if hull is None or len(hull) == 0:
                return []
            
            defects = cv2.convexityDefects(approx, hull)
            
            if defects is None:
                return []
            
            tips = []
            for i in range(defects.shape[0]):
                _, e, _, d = defects[i, 0]
                if d > 5000:
                    tip = tuple(approx[e][0])
                    tips.append(tip)
            
            return tips
            
        except:
            return []

    def get_distance(self, point):
        left = self.box_x
        right = self.box_x + self.box_size
        top = self.box_y
        bottom = self.box_y + self.box_size
        
        closest_x = max(left, min(point[0], right))
        closest_y = max(top, min(point[1], bottom))
        
        distance = np.sqrt((point[0] - closest_x)**2 + (point[1] - closest_y)**2)
        return distance, (int(closest_x), int(closest_y))

    def find_closest_fingertip(self):
        if not self.fingertips:
            return 9999, None, None
        
        min_dist = 9999
        closest_tip = None
        closest_point = None
        
        for tip in self.fingertips:
            dist, point = self.get_distance(tip)
            if dist < min_dist:
                min_dist = dist
                closest_tip = tip
                closest_point = point
        
        return min_dist, closest_tip, closest_point

    def get_state(self, distance):
        if distance < self.DANGER:
            return "DANGER"
        elif distance < self.WARNING:
            return "WARNING"
        else:
            return "SAFE"

    def update_fps(self):
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.prev_time >= 1.0:
            self.fps = self.frame_count
            self.frame_count = 0
            self.prev_time = current_time

    def process(self):
        cv2.namedWindow('Hand Tracker', cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty('Hand Tracker', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        print("Full Screen Hand Tracker Started")
        print("Move hand close to box - see SAFE/WARNING/DANGER states")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (self.screen_width, self.screen_height))
            output = frame.copy()
            
            hand, box = self.find_hand(output)
            
            self.fingertips = []
            if hand is not None:
                self.fingertips = self.find_fingertips(hand)
                
                x, y, w, h = box
                overlay = output.copy()
                cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.2, output, 0.8, 0, output)
                cv2.rectangle(output, (x, y), (x+w, y+h), (255, 200, 0), 3)
            
            self.min_distance, closest_tip, closest_point = self.find_closest_fingertip()
            self.state = self.get_state(self.min_distance)
            
            for tip in self.fingertips:
                cv2.circle(output, tip, 15, (0, 0, 255), -1)
                cv2.circle(output, tip, 15, (255, 255, 255), 2)
            
            if closest_tip is not None and closest_point is not None:
                if self.state == "DANGER":
                    color = (0, 0, 255)
                    thickness = 4
                elif self.state == "WARNING":
                    color = (0, 255, 255)
                    thickness = 3
                else:
                    color = (0, 255, 0)
                    thickness = 2
                
                cv2.line(output, closest_tip, closest_point, color, thickness)
                cv2.circle(output, closest_tip, 20, (255, 255, 0), -1)
                cv2.circle(output, closest_tip, 20, (0, 0, 0), 2)
            
            if self.state == "DANGER":
                box_color = (0, 0, 255)
                box_thickness = 5
            elif self.state == "WARNING":
                box_color = (0, 255, 255)
                box_thickness = 4
            else:
                box_color = (0, 255, 0)
                box_thickness = 3
            
            cv2.rectangle(output, 
                         (self.box_x, self.box_y),
                         (self.box_x + self.box_size, self.box_y + self.box_size),
                         box_color, box_thickness)
            
            cv2.rectangle(output, 
                         (self.box_x - 10, self.box_y - 40),
                         (self.box_x + 200, self.box_y),
                         (0, 0, 0), -1)
            
            cv2.putText(output, "VIRTUAL OBJECT", 
                       (self.box_x, self.box_y - 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
            
            self.update_fps()
            
            cv2.rectangle(output, (0, 0), (400, 140), (0, 0, 0), -1)
            cv2.rectangle(output, (0, 0), (400, 140), (100, 100, 100), 2)
            
            fps_color = (0, 255, 0) if self.fps >= 8 else (0, 0, 255)
            
            cv2.putText(output, f"FPS: {self.fps}", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, fps_color, 3)
            
            cv2.putText(output, f"State: {self.state}", (20, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, box_color, 3)
            
            if self.min_distance < 9999:
                cv2.putText(output, f"Distance: {int(self.min_distance)}px", (20, 140), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            if self.state == "DANGER":
                flash = int(time.time() * 4) % 2 == 0
                if flash:
                    cv2.rectangle(output, 
                                 (self.screen_width//2 - 300, 100),
                                 (self.screen_width//2 + 300, 200),
                                 (0, 0, 100), -1)
                    cv2.rectangle(output, 
                                 (self.screen_width//2 - 300, 100),
                                 (self.screen_width//2 + 300, 200),
                                 (0, 0, 255), 4)
                    
                    cv2.putText(output, "DANGER DANGER", 
                               (self.screen_width//2 - 280, 180), 
                               cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
            
            cv2.imshow('Hand Tracker', output)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    tracker = HandTracker()
    tracker.process()