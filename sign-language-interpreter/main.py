import cv2
import hand_detector2 as hdm
from preprocessing import extract_and_normalize_hands, SequenceBuffer
from model import ModelHandler
from word_builder import WordBuilder
from sentence_builder import SentenceBuilder
from speech_system import SpeechSystem
import string

def main():
    cap = cv2.VideoCapture(0)
    detector = hdm.handDetector()
    
    # Initialize sequence buffer with 30 frames
    seq_buffer = SequenceBuffer(sequence_length=30)
    
    # Example mapping: Assuming the LSTM will be trained on letters A-Z (26 classes)
    classes_list = list(string.ascii_uppercase) 
    
    # Attempt to load model handler. It uses a randomly initialized model until a trained weight is provided.
    model_handler = ModelHandler(num_classes=len(classes_list), classes_list=classes_list)
    
    # Word builder config: 5 stable frames needed, 10 inactive frames to indicate pause
    word_builder = WordBuilder(stabilization_frames=5, pause_frames=10)
    sentence_builder = SentenceBuilder()
    speech_system = SpeechSystem(debounce_time=2.0)
    
    print("Sign Language Interpreter Initialized.")
    print("Press 'q' to quit, 'r' to reset the sentence.")
    
    while True:
        success, img = cap.read()
        if not success:
            continue
            
        img = cv2.flip(img, 1)
        key = cv2.waitKey(1) & 0xFF
        
        img = detector.find_hands(img, draw=True)
        landmarks = detector.find_position(img)
        
        predicted_letter = None
        confidence = 0.0
        
        if landmarks:
            # 1. Extract and normalize landmarks (Output: 84 features)
            features = extract_and_normalize_hands(landmarks)
            seq_buffer.add(features)
            
            # 2. Sequence check and inference
            if seq_buffer.is_ready():
                # Inference using LSTM (mocked if no weights loaded)
                predicted_letter, confidence = model_handler.predict(seq_buffer.get_sequence())
                
                # Display current prediction on screen
                cv2.putText(img, f"Pred: {predicted_letter} ({confidence:.2f})", (10, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            # Clear sequence buffer if hands are dropped
            seq_buffer.clear()
            
        # 3. Process frame in Word Builder (Handles majority voting & stabilization)
        # Even if hands are not detected, we pass None to increment inactive frames counter
        word_completed, completed_word, current_word_progress = word_builder.process_frame(
            predicted_letter, confidence, threshold=0.1 # Using 0.1 for demo since model is untrained
        )
        
        if word_completed:
            print(f"Word completed: {completed_word}")
            # Speak the completed word natively
            speech_system.speak(completed_word)
            
            # 4. Add the completed word to Sentence Builder
            sentence = sentence_builder.add_word(completed_word)
            print(f"Current Sentence: {sentence}")
            
        # 5. UI Updates
        cv2.putText(img, f"Word: {current_word_progress}", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    
        sentence_str = sentence_builder.get_sentence()
        cv2.putText(img, f"Sentence: {sentence_str}", (10, 140), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
        cv2.imshow("Sign Language Interpreter", img)
        
        if key == ord('q'):
            break
            
        if key == ord('r'):
            # Reset sentence
            sentence_builder.reset()
            print("Sentence Reset.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
