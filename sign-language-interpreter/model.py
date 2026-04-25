import numpy as np
import torch
import torch.nn as nn

class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size=84, hidden_size=64, num_layers=2, num_classes=26):
        super(SignLanguageLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        # Use the output from the last time step
        out = self.fc(out[:, -1, :])
        return out

class ModelHandler:
    def __init__(self, model_path=None, num_classes=26, classes_list=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SignLanguageLSTM(num_classes=num_classes).to(self.device)
        
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            
        self.model.eval()
        self.classes_list = classes_list
        
    def predict(self, sequence):
        """
        Infers the class of a sequence of 30 frames.
        Returns the predicted class and its confidence.
        """
        with torch.no_grad():
            seq_tensor = torch.tensor(np.array(sequence), dtype=torch.float32).unsqueeze(0).to(self.device)
            outputs = self.model(seq_tensor)
            
            probabilities = torch.softmax(outputs, dim=1).squeeze().cpu().numpy()
            predicted_idx = np.argmax(probabilities)
            confidence = probabilities[predicted_idx]
            
            prediction = self.classes_list[predicted_idx] if self.classes_list else predicted_idx
            return prediction, confidence
