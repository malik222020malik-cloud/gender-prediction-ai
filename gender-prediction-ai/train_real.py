
"""
سكربت التدريب على البيانات الحقيقية
Training Script for Real Data
"""

import os
import sys
import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from collections import Counter
from tqdm import tqdm

# تثبيت البذرة
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# ============================================
# تحميل البيانات
# ============================================

def load_real_dataset(data_dir="src/data/final_names_dataset"):
    """تحميل البيانات من ملفات Excel"""
    all_data = []
    
    files_config = [
        ("male_arabic.xlsx", "male", "arabic"),
        ("female_arabic.xlsx", "female", "arabic"),
        ("male_english.xlsx", "male", "english"),
        ("female_english.xlsx", "female", "english"),
    ]
    
    for filename, gender, language in files_config:
        filepath = os.path.join(data_dir, filename)
        
        if os.path.exists(filepath):
            print(f"📂 Loading {filename}...")
            df = pd.read_excel(filepath)
            name_col = df.columns[0]
            names = df[name_col].dropna().astype(str).tolist()
            
            cleaned_names = []
            for name in names:
                name = name.strip().lstrip('.')
                if (len(name) >= 2 and 
                    name not in ['-', 'nan', 'NaN'] and
                    not name.startswith('-') and
                    any(c.isalpha() for c in name)):
                    cleaned_names.append(name)
            
            print(f"   ✅ Found {len(cleaned_names)} valid names")
            
            for name in cleaned_names:
                all_data.append({'name': name, 'gender': gender, 'language': language})
    
    df = pd.DataFrame(all_data)
    df = df.drop_duplicates(subset=['name'])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

# ============================================
# Vocabulary و Dataset
# ============================================

class NameVocabulary:
    PAD_TOKEN = '<PAD>'
    UNK_TOKEN = '<UNK>'
    
    def __init__(self):
        self.char2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2char = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
    
    def build_vocab(self, names):
        idx = len(self.char2idx)
        for name in names:
            for char in name:
                if char not in self.char2idx:
                    self.char2idx[char] = idx
                    self.idx2char[idx] = char
                    idx += 1
    
    def encode(self, name, max_length=30):
        encoded = []
        for char in name[:max_length]:
            encoded.append(self.char2idx.get(char, self.char2idx[self.UNK_TOKEN]))
        while len(encoded) < max_length:
            encoded.append(self.char2idx[self.PAD_TOKEN])
        return encoded
    
    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'char2idx': self.char2idx}, f, ensure_ascii=False, indent=2)
    
    def __len__(self):
        return len(self.char2idx)

class GenderDataset(Dataset):
    def __init__(self, df, vocab, max_length=30):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.max_length = max_length
        self.gender2idx = {'male': 0, 'female': 1}
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        encoded = self.vocab.encode(row['name'], self.max_length)
        label = self.gender2idx[row['gender']]
        length = min(len(row['name']), self.max_length)
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(label, dtype=torch.long), length

# ============================================
# النموذج
# ============================================

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, lstm_output, mask=None):
        attn_weights = self.attention(lstm_output).squeeze(-1)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_weights, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), lstm_output).squeeze(1)
        return context, attn_weights

class GenderLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0, bidirectional=True)
        
        self.attention = Attention(hidden_dim * 2)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )
    
    def forward(self, x, lengths=None):
        mask = (x != 0)  # [batch, seq_len]
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        context, attn_weights = self.attention(lstm_out, mask)
        logits = self.classifier(context)
        return logits, attn_weights

# ============================================
# التدريب
# ============================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training', leave=False)
    for names, labels, lengths in pbar:
        names, labels = names.to(device), labels.to(device)
        
        optimizer.zero_grad()
        logits, _ = model(names)
        loss = criterion(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item() * names.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += names.size(0)
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.1f}%'})
    
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    for names, labels, lengths in loader:
        names, labels = names.to(device), labels.to(device)
        logits, _ = model(names)
        loss = criterion(logits, labels)
        
        total_loss += loss.item() * names.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += names.size(0)
    
    return total_loss / total, correct / total

def main():
    print("="*60)
    print("🎯 Gender Prediction Model Training")
    print("="*60)
    
    # تحديد الجهاز
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # تحميل البيانات
    print("\n📊 Loading data...")
    df = load_real_dataset()
    
    print(f"\n📈 Dataset Statistics:")
    print(f"   Total: {len(df):,}")
    print(f"   Gender: {df['gender'].value_counts().to_dict()}")
    
    # بناء المفردات
    vocab = NameVocabulary()
    vocab.build_vocab(df['name'].tolist())
    print(f"   Vocab size: {len(vocab)}")
    
    # تقسيم البيانات
    train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df['gender'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['gender'], random_state=42)
    
    print(f"\n📂 Data Split:")
    print(f"   Train: {len(train_df):,}")
    print(f"   Val: {len(val_df):,}")
    print(f"   Test: {len(test_df):,}")
    
    # إنشاء DataLoaders
    BATCH_SIZE = 256
    MAX_LENGTH = 30
    
    train_dataset = GenderDataset(train_df, vocab, MAX_LENGTH)
    val_dataset = GenderDataset(val_df, vocab, MAX_LENGTH)
    test_dataset = GenderDataset(test_df, vocab, MAX_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # إنشاء النموذج
    model = GenderLSTM(
        vocab_size=len(vocab),
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🤖 Model: GenderLSTM")
    print(f"   Parameters: {total_params:,}")
    
    # إعداد التدريب
    EPOCHS = 30
    LEARNING_RATE = 0.001
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    best_val_loss = float('inf')
    best_model_state = None
    patience = 5
    patience_counter = 0
    
    print(f"\n🎯 Starting training for {EPOCHS} epochs...")
    print("="*70)
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        epoch_start = time.time()
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        
        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            improved = " ⭐"
        else:
            patience_counter += 1
        
        print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
              f"Time: {epoch_time:.1f}s{improved}")
        
        if patience_counter >= patience:
            print(f"\n⚠️ Early stopping at epoch {epoch+1}")
            break
    
    total_time = time.time() - start_time
    print("="*70)
    print(f"✅ Training complete in {total_time/60:.1f} minutes")
    
    # تحميل أفضل نموذج وتقييمه
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # التقييم النهائي
    print("\n📊 Final Evaluation on Test Set...")
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for names, labels, lengths in test_loader:
            names = names.to(device)
            logits, _ = model(names)
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    roc_auc = roc_auc_score(all_labels, all_probs)
    
    print("\n" + "="*50)
    print("📊 TEST RESULTS")
    print("="*50)
    print(f"   Accuracy:  {accuracy*100:.2f}%")
    print(f"   Precision: {precision*100:.2f}%")
    print(f"   Recall:    {recall*100:.2f}%")
    print(f"   F1-Score:  {f1*100:.2f}%")
    print(f"   ROC-AUC:   {roc_auc*100:.2f}%")
    print("="*50)
    
    # حفظ النموذج
    save_dir = "models/saved"
    os.makedirs(save_dir, exist_ok=True)
    
    model_path = os.path.join(save_dir, "best_model.pth")
    vocab_path = os.path.join(save_dir, "vocab.json")
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'vocab_size': len(vocab),
            'embedding_dim': 128,
            'hidden_dim': 256,
            'num_layers': 2,
            'max_length': MAX_LENGTH
        },
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc
        }
    }, model_path)
    
    vocab.save(vocab_path)
    
    print(f"\n💾 Model saved to: {model_path}")
    print(f"💾 Vocab saved to: {vocab_path}")
    print("\n✅ Done!")

if __name__ == "__main__":
    main()
