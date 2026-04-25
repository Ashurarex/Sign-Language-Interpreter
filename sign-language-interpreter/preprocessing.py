import numpy as np

def extract_and_normalize_hands(landmarks):
    """
    Extracts and normalizes left and right hand landmarks.
    Translation: centers using wrist (landmark 0).
    Scaling: scales relative to the hand size.
    Returns an 84-dimensional vector (42 for left, 42 for right).
    """
    left_hand = np.zeros(42)
    right_hand = np.zeros(42)

    if landmarks:
        for hand in landmarks:
            handedness = hand[0]
            lmlist = hand[1]
            
            coords = np.array([[lm[1], lm[2]] for lm in lmlist])
            coords = coords - coords[0] # translation
            
            scale = np.linalg.norm(coords)
            if scale > 0:
                coords = coords / scale # scaling
                
            norm_coords = coords.flatten()
            
            if handedness == 'Left':
                left_hand = norm_coords
            elif handedness == 'Right':
                right_hand = norm_coords

    return np.concatenate((left_hand, right_hand))

class SequenceBuffer:
    def __init__(self, sequence_length=30):
        self.sequence_length = sequence_length
        self.buffer = []
        
    def add(self, frame_features):
        self.buffer.append(frame_features)
        if len(self.buffer) > self.sequence_length:
            self.buffer.pop(0)
            
    def is_ready(self):
        return len(self.buffer) == self.sequence_length
        
    def get_sequence(self):
        return self.buffer
        
    def clear(self):
        self.buffer = []
