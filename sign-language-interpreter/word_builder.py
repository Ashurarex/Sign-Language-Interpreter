from collections import deque
from collections import Counter

class WordBuilder:
    def __init__(self, stabilization_frames=5, pause_frames=10):
        self.stabilization_frames = stabilization_frames
        self.pause_frames = pause_frames
        
        # Sliding window buffer to stabilize predictions
        self.prediction_buffer = deque(maxlen=stabilization_frames)
        self.current_word = ""
        self.last_stable_letter = None
        self.inactive_frames = 0
        
    def process_frame(self, predicted_letter, confidence, threshold=0.7):
        word_completed = False
        completed_word = ""

        if predicted_letter is None or confidence < threshold:
            self.inactive_frames += 1
            self.prediction_buffer.clear()
            # Do NOT reset last_stable_letter here, so if they come back to the same letter, it doesn't double-type
        else:
            self.inactive_frames = 0
            self.prediction_buffer.append(predicted_letter)
            
            if len(self.prediction_buffer) == self.stabilization_frames:
                counter = Counter(self.prediction_buffer)
                most_common, count = counter.most_common(1)[0]
                
                # If stable (e.g. at least 80% match)
                if count >= int(self.stabilization_frames * 0.8):
                    if most_common != self.last_stable_letter:
                        self.current_word += most_common
                        self.last_stable_letter = most_common
        
        progress = 0.0
        if len(self.prediction_buffer) > 0:
            counter = Counter(self.prediction_buffer)
            most_common, count = counter.most_common(1)[0]
            if most_common != self.last_stable_letter:
                progress = min(1.0, count / (self.stabilization_frames * 0.8))
                
        # Word completion is triggered on pause
        if self.inactive_frames >= self.pause_frames and len(self.current_word) > 0:
            completed_word = self.current_word
            self.current_word = ""
            self.last_stable_letter = None # Now we reset it so a new word can start with the same letter
            word_completed = True
            
        return word_completed, completed_word, self.current_word, progress
