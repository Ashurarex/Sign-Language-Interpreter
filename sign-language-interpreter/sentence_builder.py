class SentenceBuilder:
    def __init__(self):
        self.words = []
        
    def add_word(self, word):
        """
        Adds a word to the sentence buffer and formats it.
        """
        if not word:
            return self.get_sentence()
            
        word = word.lower()
        if not self.words:
            # Capitalize the first word
            word = word.capitalize()
            
        self.words.append(word)
        return self.get_sentence()
        
    def get_sentence(self):
        """
        Returns the constructed sentence.
        """
        return " ".join(self.words)
        
    def reset(self):
        """
        Resets the sentence buffer.
        """
        self.words = []
