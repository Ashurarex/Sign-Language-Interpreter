from gtts import gTTS
import pygame
import io
import threading
import time

class SpeechSystem:
    def __init__(self, debounce_time=2.0):
        pygame.mixer.init()
        self.last_speech_time = 0
        self.debounce_time = debounce_time
        self.last_spoken_text = ""
        
    def speak(self, text):
        """
        Speaks out the full word or sentence.
        Avoids blocking the main thread using threading.
        Prevents repeating the same word consecutively within the debounce period.
        """
        if not text:
            return
            
        current_time = time.time()
        
        # Debounce to prevent repeated speech
        if text == self.last_spoken_text and (current_time - self.last_speech_time) < self.debounce_time:
            return
            
        self.last_spoken_text = text
        self.last_speech_time = current_time
        
        # Run speech asynchronously so the UI and camera do not freeze
        threading.Thread(target=self._speak_thread, args=(text,), daemon=True).start()
        
    def _speak_thread(self, text):
        try:
            tts = gTTS(text=text, lang='en', slow=False)
            mp3_fp = io.BytesIO()
            tts.write_to_fp(mp3_fp)
            mp3_fp.seek(0)
            
            pygame.mixer.music.load(mp3_fp, 'mp3')
            pygame.mixer.music.play()
            
            # Wait for speech to finish inside this thread
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
        except Exception as e:
            print(f"SpeechSystem error: {e}")
