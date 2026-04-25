import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import SignLanguageLSTM
import os

class SignLanguageDataset(Dataset):
    def __init__(self, data_path):
        """
        Assumes data is saved as X.npy (num_samples, seq_len, features) and y.npy (num_samples,)
        """
        self.X = np.load(os.path.join(data_path, 'X.npy'))
        self.y = np.load(os.path.join(data_path, 'y.npy'))
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return torch.tensor(self.X[idx], dtype=torch.float32), torch.tensor(self.y[idx], dtype=torch.long)

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Hyperparameters
    input_size = 84
    hidden_size = 64
    num_layers = 2
    num_classes = 26 # A-Z
    batch_size = 32
    num_epochs = 50
    learning_rate = 0.001
    
    # Initialize Model
    model = SignLanguageLSTM(input_size, hidden_size, num_layers, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    data_path = './data'
    if not os.path.exists(data_path) or not os.path.exists(os.path.join(data_path, 'X.npy')):
        print(f"Data not found at {data_path}. Please prepare X.npy and y.npy to train.")
        print("X.npy shape should be: (num_samples, 30, 84)")
        print("y.npy shape should be: (num_samples,) with class indices 0-25")
        return
        
    dataset = SignLanguageDataset(data_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    print("Training started...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for i, (sequences, labels) in enumerate(dataloader):
            sequences = sequences.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {total_loss / len(dataloader):.4f}')
        
    torch.save(model.state_dict(), 'sign_language_lstm.pth')
    print("Model saved to sign_language_lstm.pth")

if __name__ == '__main__':
    train()
