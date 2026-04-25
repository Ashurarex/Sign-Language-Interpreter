import hand_detector2 as hdm
import cv2
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import time
from gtts import gTTS
import io
import pygame
import warnings

# Ignore all warnings
warnings.filterwarnings("ignore")

from word_builder import WordBuilder
from sentence_builder import SentenceBuilder
from speech_system import SpeechSystem

#Read and process data
data = pd.read_csv('hand_signals.csv')
data = data.loc[:, ~data.columns.str.contains('^Unnamed')]

X = data.drop('letter', axis=1)
y = data['letter']

#Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Initialize and train the Logistic regressor
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

def draw_transparent_rect(img, x, y, w, h, color, alpha=0.5):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def draw_focus_corners(img, p1, p2, color=(0, 255, 0), length=20, thickness=3):
    x1, y1 = p1
    x2, y2 = p2
    # Top-left
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)

def speech(text):
    '''
    Converts a piece of text into speech using pyGame and gTTS libraries

    Parameters:
    text (string): A string representing the text to be converted into speech

    Returns: None
    '''

    #Initializes the text
    myobj = gTTS(text=text, lang='en', slow=False)
    mp3_fp = io.BytesIO()
    myobj.write_to_fp(mp3_fp)
    mp3_fp.seek(0)

    # Load the BytesIO object as a sound
    pygame.mixer.music.load(mp3_fp, 'mp3')
    pygame.mixer.music.play()

    # Keep the program running while the sound plays
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

def main():
    '''
    Main function to run the hand gesture recognition system.
    Captures video input, detects hand landmarks, and classifies hand gestures in real-time.

    The function also handles the collection and storage of new gesture data.

    Inputs: None

    Returns: None
    '''
    
    #Initializes variables, hand detector, video, and timer 
    pygame.mixer.init()
    signal_data = {}
    cap = cv2.VideoCapture(0)
    detector = hdm.handDetector()
    
    word_builder = WordBuilder(stabilization_frames=20, pause_frames=30)
    sentence_builder = SentenceBuilder()
    speech_system = SpeechSystem(debounce_time=2.0)

    #While loop for running the interpreter
    while True:
        #Initialize image from the camera
        success, img = cap.read()
        img = cv2.flip(img, 1)
        key = cv2.waitKey(1) & 0xFF

        #Initializes hand finder and position finder from handDetector class
        img = detector.find_hands(img, draw=False)
        landmarks = detector.find_position(img)
        
        #Confidence threshold for Regressor model
        confidence_threshold = .7
        
        predicted_letter = None
        confidence = 0.0

        #Checks if there is only one hand detected
        if landmarks and len(landmarks) == 1:
            
            #Initialize landmark list
            lmlist = landmarks[0][1]

            # Finds the highest and lowest points of each hand to draw the rectangle around the hand
            p1 = (min(lmlist[x][1] for x in range(len(lmlist))) - 25, min(lmlist[x][2] for x in range(len(lmlist))) - 25)
            p2 = (max(lmlist[x][1] for x in range(len(lmlist))) + 25, max(lmlist[x][2] for x in range(len(lmlist))) + 25)
            
            # Clean, professional focus corners instead of a full box
            draw_focus_corners(img, p1, p2, color=(0, 255, 0), length=25, thickness=2)

            #Creates a location vector based on the coordiantes from the landmark list
            location_vector = np.array([coord for lm in lmlist for coord in lm[1:3]]).reshape(1, -1)
            
            #Displays letter if the model confidence is above the confidence threshold
            probabilities = model.predict_proba(location_vector)
            max_prob = np.max(probabilities)
            if max_prob > confidence_threshold:
                predicted_letter = model.predict(location_vector)[0]
                confidence = max_prob
                # Reduced font size from 2 to 1.5, and thickness to 2
                cv2.putText(img, predicted_letter, (p1[0], p1[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2, cv2.LINE_AA)
            
            #If c is pressed, capture the location of all the landmarks
            if key == ord('c') and lmlist:
                for item in lmlist:
                    if f'{item[0]}x' in signal_data:
                        signal_data[f'{item[0]}x'].append(item[1])
                    else:
                        signal_data[f'{item[0]}x'] = [item[1]]
                    if f'{item[0]}y' in signal_data:
                        signal_data[f'{item[0]}y'].append(item[2])
                    else:
                        signal_data[f'{item[0]}y'] = [item[2]]
        
        # Process frame through WordBuilder
        word_completed, completed_word, current_word_progress, progress = word_builder.process_frame(
            predicted_letter, confidence, threshold=confidence_threshold
        )
        
        # Draw a visual progress bar (timer) for the letter input if hands are detected
        if landmarks and len(landmarks) == 1 and progress > 0.0:
            bar_w = 60
            bar_h = 6
            bar_x = p1[0]
            bar_y = p1[1] - 8
            # Background of progress bar
            cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (0, 50, 0), cv2.FILLED)
            # Filled progress
            cv2.rectangle(img, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 255, 0), cv2.FILLED)
        
        if word_completed:
            print(f"Word completed: {completed_word}")
            # Speak the word
            speech_system.speak(completed_word)
            # Add to sentence
            sentence_builder.add_word(completed_word)
            print(f"Sentence: {sentence_builder.get_sentence()}")
            
        # --- Interactive HUD ---
        h, w, _ = img.shape
        
        # Current Sentence (Bottom)
        current_sentence = sentence_builder.get_sentence()
        if current_sentence:
            # Draw a sleek transparent background bar for readability
            draw_transparent_rect(img, 0, h - 60, w, 60, (0, 0, 0), 0.7)
            cv2.putText(img, current_sentence, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        # Show the image
        cv2.imshow("Image", img)


        #If q is pressed, stop the program
        if key == ord('q'):
            break
            
        #If r is pressed, reset the sentence
        if key == ord('r'):
            sentence_builder.reset()
            print("Sentence Reset")

        
    #Adds the data to the DataFrame if there is data to be added
    if signal_data:
        signal_data['letter'] = ['a'] * len(signal_data['0x'])
        new_signals = pd.DataFrame(signal_data)
        existing_signals = pd.read_csv('hand_signals.csv')
        updated_stats = pd.concat([existing_signals, new_signals], ignore_index=True)
        updated_stats.to_csv('hand_signals.csv', index=False)

#Runs the program
if __name__ == '__main__':
    main()