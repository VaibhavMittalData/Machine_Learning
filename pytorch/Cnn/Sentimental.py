import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import re
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ===================== CONFIG =====================
CSV_PATH = "pytorch/TwitterDataset.csv"
BATCH_SIZE = 32
EPOCHS = 10
MAX_LEN = 100
VOCAB_SIZE = 10000
EMBED_DIM = 128
HIDDEN_DIM = 128
LR = 0.001

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using Device:", device)

# ===================== LOAD DATA =====================
df = pd.read_csv(CSV_PATH)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z ]", "", text)
    return text

df["text"] = df["text"].apply(clean_text)

# ===================== FIX LABEL TYPE =====================
df["sentiment"] = df["sentiment"].astype(str).str.lower()

label_map = {
    "negative": 0,
    "positive": 1,
    "0": 0,
    "1": 1
}

df["sentiment"] = df["sentiment"].map(label_map)

# Drop rows with invalid labels
df = df.dropna(subset=["sentiment"])
df["sentiment"] = df["sentiment"].astype(int)

# ===================== VOCAB =====================
counter = Counter()
for text in df["text"]:
    counter.update(text.split())

vocab = {w: i+2 for i, (w, _) in enumerate(counter.most_common(VOCAB_SIZE))}
vocab["<PAD>"] = 0
vocab["<UNK>"] = 1

# ===================== ENCODE =====================
def encode(text):
    tokens = text.split()
    encoded = [vocab.get(t, 1) for t in tokens][:MAX_LEN]
    return encoded + [0] * (MAX_LEN - len(encoded))

# ===================== DATASET =====================
class TwitterDataset(Dataset):
    def __init__(self, texts, labels):
        self.X = torch.tensor([encode(t) for t in texts], dtype=torch.long)
        self.y = torch.tensor(labels.values, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ===================== SPLIT =====================
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["sentiment"], test_size=0.2, random_state=42
)

train_data = TwitterDataset(X_train, y_train)
test_data  = TwitterDataset(X_test, y_test)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE)

# ===================== MODEL =====================
class SimpleRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_DIM, batch_first=True)
        self.fc = nn.Linear(HIDDEN_DIM, 2)

    def forward(self, x):
        x = self.embedding(x)
        _, (h, _) = self.lstm(x)
        x = self.fc(h[-1])
        return x

model = SimpleRNN().to(device)

# ===================== TRAIN SETUP =====================
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ===================== TRAIN =====================
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for text, label in train_loader:
        text = text.to(device)
        label = label.to(device)

        optimizer.zero_grad()
        output = model(text)
        loss = loss_fn(output, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {total_loss:.4f}")

# ===================== EVALUATION =====================
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for text, label in test_loader:
        text = text.to(device)
        output = model(text)
        pred = output.argmax(dim=1)

        y_true.extend(label.numpy())
        y_pred.extend(pred.cpu().numpy())

print(f"\nAccuracy: {accuracy_score(y_true, y_pred) * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# ===================== SINGLE TEXT PREDICTION =====================
def predict_text(text):
    text = clean_text(text)
    encoded = torch.tensor([encode(text)], dtype=torch.long).to(device)

    with torch.no_grad():
        output = model(encoded)
        pred = output.argmax(dim=1).item()

    return "Positive" if pred == 1 else "Negative"

print("\nTest Prediction:")
print(predict_text("I love this product"))
