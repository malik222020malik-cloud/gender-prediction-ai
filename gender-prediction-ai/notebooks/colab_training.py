# ============================================================
# 🎯 Gender Prediction Model - Google Colab Training Notebook
# ============================================================
# هذا الملف مصمم للتشغيل على Google Colab
# This file is designed to run on Google Colab
# ============================================================

"""
📋 Instructions / تعليمات:
1. Upload this file to Google Colab
2. Run each section in order
3. The trained model will be saved to Google Drive

للتشغيل على Colab:
1. ارفع هذا الملف إلى Google Colab
2. شغّل كل قسم بالترتيب
3. النموذج المُدرّب سيُحفظ في Google Drive
"""

# ============================================================
# 📦 SECTION 1: Install Dependencies
# ============================================================

# !pip install torch torchvision torchaudio
# !pip install pandas numpy scikit-learn tqdm matplotlib seaborn

# ============================================================
# 📁 SECTION 2: Setup and Imports
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from collections import Counter
from typing import List, Dict, Tuple, Optional
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time

# تحديد الجهاز
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Using device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# تثبيت البذرة للتكرارية
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# ============================================================
# 📊 SECTION 3: Data Generation
# ============================================================

class NameDataGenerator:
    """مولّد بيانات الأسماء العربية والإنجليزية"""
    
    def __init__(self, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        
        # أسماء ذكور عربية
        self.arabic_male_names = [
            "محمد", "أحمد", "علي", "عمر", "خالد", "يوسف", "إبراهيم", "عبدالله",
            "سعد", "فهد", "ناصر", "سلطان", "عبدالرحمن", "سالم", "حمد", "راشد",
            "مساعد", "تركي", "بندر", "فيصل", "سعود", "عادل", "ماجد", "وليد",
            "طارق", "حسن", "حسين", "جاسم", "بدر", "نايف", "منصور", "زياد",
            "أنس", "أيمن", "باسم", "بلال", "جمال", "حمزة", "رامي", "سامي",
            "صالح", "عامر", "عمار", "فارس", "كريم", "ليث", "مازن", "معاذ",
            "نواف", "هاني", "ياسر", "يزيد", "زيد", "آدم", "إياد", "أسامة",
            "تامر", "جابر", "حاتم", "رائد", "سيف", "شادي", "عبدالعزيز", "غسان",
            "مالك", "مروان", "مصطفى", "نادر", "هشام", "وائل", "عبدالملك", "عوض",
            "رضا", "صادق", "عماد", "قاسم", "محمود", "مختار", "نبيل", "هادي",
        ]
        
        # أسماء إناث عربية
        self.arabic_female_names = [
            "فاطمة", "عائشة", "مريم", "خديجة", "زينب", "نورة", "سارة", "هند",
            "ليلى", "ريم", "دانة", "لمى", "هيا", "منى", "رنا", "دلال",
            "أمل", "نورا", "لينا", "رهام", "شهد", "جنى", "رغد", "لجين",
            "وعد", "غادة", "هناء", "سلمى", "رباب", "سحر", "نجلاء", "أسماء",
            "بثينة", "تهاني", "جميلة", "حنان", "خلود", "رانيا", "زهرة", "سمية",
            "شيماء", "صفاء", "عبير", "فردوس", "كوثر", "لبنى", "مها", "ناديا",
            "نجوى", "هالة", "وفاء", "يسرى", "آلاء", "إيمان", "أماني", "بسمة",
            "تسنيم", "جواهر", "حصة", "رقية", "سلوى", "عفاف", "فداء", "لطيفة",
        ]
        
        # English male names
        self.english_male_names = [
            "James", "John", "Robert", "Michael", "William", "David", "Richard", "Joseph",
            "Thomas", "Christopher", "Charles", "Daniel", "Matthew", "Anthony", "Mark", "Donald",
            "Steven", "Paul", "Andrew", "Joshua", "Kenneth", "Kevin", "Brian", "George",
            "Timothy", "Ronald", "Edward", "Jason", "Jeffrey", "Ryan", "Jacob", "Gary",
            "Nicholas", "Eric", "Jonathan", "Stephen", "Larry", "Justin", "Scott", "Brandon",
            "Benjamin", "Samuel", "Raymond", "Gregory", "Frank", "Alexander", "Patrick", "Jack",
        ]
        
        # English female names
        self.english_female_names = [
            "Mary", "Patricia", "Jennifer", "Linda", "Barbara", "Elizabeth", "Susan", "Jessica",
            "Sarah", "Karen", "Lisa", "Nancy", "Betty", "Margaret", "Sandra", "Ashley",
            "Kimberly", "Emily", "Donna", "Michelle", "Dorothy", "Carol", "Amanda", "Melissa",
            "Deborah", "Stephanie", "Rebecca", "Sharon", "Laura", "Cynthia", "Kathleen", "Amy",
            "Angela", "Shirley", "Anna", "Brenda", "Pamela", "Emma", "Nicole", "Helen",
            "Samantha", "Katherine", "Christine", "Debra", "Rachel", "Carolyn", "Janet", "Catherine",
        ]
    
    def generate_dataset(self, total_count=100000, languages=['arabic', 'english']):
        """توليد مجموعة البيانات"""
        names = []
        genders = []
        langs = []
        
        count_per_lang = total_count // len(languages)
        
        for lang in languages:
            if lang == 'arabic':
                male_names = self.arabic_male_names
                female_names = self.arabic_female_names
            else:
                male_names = self.english_male_names
                female_names = self.english_female_names
            
            # توليد متوازن
            male_count = count_per_lang // 2
            female_count = count_per_lang - male_count
            
            for _ in range(male_count):
                names.append(random.choice(male_names))
                genders.append('male')
                langs.append(lang)
            
            for _ in range(female_count):
                names.append(random.choice(female_names))
                genders.append('female')
                langs.append(lang)
        
        df = pd.DataFrame({
            'name': names,
            'gender': genders,
            'language': langs
        })
        
        return df.sample(frac=1, random_state=42).reset_index(drop=True)


# توليد البيانات
print("📊 Generating data...")
generator = NameDataGenerator()
df = generator.generate_dataset(total_count=100000)

print(f"✅ Generated {len(df):,} samples")
print(f"   Gender distribution: {df['gender'].value_counts().to_dict()}")
print(f"   Language distribution: {df['language'].value_counts().to_dict()}")
print(f"\n📋 Sample data:")
print(df.head(10))

# ============================================================
# 🔤 SECTION 4: Vocabulary and Dataset
# ============================================================

class NameVocabulary:
    """إدارة مفردات الأحرف"""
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
    
    def __len__(self):
        return len(self.char2idx)


class GenderDataset(Dataset):
    """Dataset للتدريب"""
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
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
            length
        )


# بناء المفردات وتقسيم البيانات
vocab = NameVocabulary()
vocab.build_vocab(df['name'].tolist())

train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['gender'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['gender'], random_state=42)

print(f"\n📊 Data Split:")
print(f"   Train: {len(train_df):,}")
print(f"   Val: {len(val_df):,}")
print(f"   Test: {len(test_df):,}")
print(f"   Vocabulary size: {len(vocab)}")

# إنشاء DataLoaders
BATCH_SIZE = 256
MAX_LENGTH = 30

train_dataset = GenderDataset(train_df, vocab, MAX_LENGTH)
val_dataset = GenderDataset(val_df, vocab, MAX_LENGTH)
test_dataset = GenderDataset(test_df, vocab, MAX_LENGTH)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ============================================================
# 🤖 SECTION 5: LSTM Model with Attention
# ============================================================

class Attention(nn.Module):
    """آلية الانتباه"""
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
            attn_weights = attn_weights.masked_fill(~mask, float('-inf'))
        attn_weights = F.softmax(attn_weights, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), lstm_output).squeeze(1)
        return context, attn_weights


class GenderLSTM(nn.Module):
    """نموذج LSTM ثنائي الاتجاه"""
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, 
                 num_layers=2, dropout=0.3, bidirectional=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_directions = 2 if bidirectional else 1
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * self.num_directions
        self.attention = Attention(lstm_output_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and 'lstm' in name:
                nn.init.orthogonal_(param)
            elif 'weight' in name and len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
    
    def forward(self, x, lengths=None):
        mask = (x != 0)
        embedded = self.embedding(x)
        
        if lengths is not None:
            lengths = lengths.cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            lstm_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        else:
            lstm_out, _ = self.lstm(embedded)
        
        context, attn_weights = self.attention(lstm_out, mask)
        logits = self.classifier(context)
        
        return logits, attn_weights


# إنشاء النموذج
model = GenderLSTM(
    vocab_size=len(vocab),
    embedding_dim=128,
    hidden_dim=256,
    num_layers=2,
    dropout=0.3,
    bidirectional=True
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"\n🤖 Model created!")
print(f"   Total parameters: {total_params:,}")

# ============================================================
# 🎯 SECTION 6: Training
# ============================================================

def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training', leave=False)
    for names, labels, lengths in pbar:
        names, labels = names.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            logits, _ = model(names, lengths)
            loss = criterion(logits, labels)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        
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
        
        with autocast():
            logits, _ = model(names, lengths)
            loss = criterion(logits, labels)
        
        total_loss += loss.item() * names.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += names.size(0)
    
    return total_loss / total, correct / total


# إعداد التدريب
EPOCHS = 30
LEARNING_RATE = 0.001

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = GradScaler()

best_val_loss = float('inf')
best_model_state = None
patience = 5
patience_counter = 0

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

print(f"\n🎯 Starting training for {EPOCHS} epochs...")
print("="*70)

for epoch in range(EPOCHS):
    start_time = time.time()
    
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    
    scheduler.step()
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    epoch_time = time.time() - start_time
    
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

print("="*70)
print("✅ Training complete!")

# تحميل أفضل نموذج
if best_model_state is not None:
    model.load_state_dict(best_model_state)

# ============================================================
# 📈 SECTION 7: Visualization
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss plot
axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training and Validation Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Accuracy plot
axes[1].plot([x*100 for x in history['train_acc']], label='Train Accuracy', linewidth=2)
axes[1].plot([x*100 for x in history['val_acc']], label='Val Accuracy', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Training and Validation Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 📊 SECTION 8: Final Evaluation
# ============================================================

print("\n📊 Final Evaluation on Test Set...")

model.eval()
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for names, labels, lengths in tqdm(test_loader, desc='Evaluating'):
        names = names.to(device)
        logits, _ = model(names, lengths)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# حساب المقاييس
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

# مصفوفة الارتباك
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Male', 'Female'],
            yticklabels=['Male', 'Female'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 💾 SECTION 9: Save Model
# ============================================================

# حفظ النموذج
save_path = 'gender_model.pth'
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab_char2idx': vocab.char2idx,
    'vocab_idx2char': vocab.idx2char,
    'config': {
        'vocab_size': len(vocab),
        'embedding_dim': 128,
        'hidden_dim': 256,
        'num_layers': 2,
        'dropout': 0.3,
        'max_length': MAX_LENGTH
    },
    'metrics': {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }
}, save_path)

print(f"\n💾 Model saved to '{save_path}'")

# ============================================================
# 🔮 SECTION 10: Prediction Examples
# ============================================================

def predict_name(model, vocab, name, device):
    """التنبؤ بجنس اسم واحد"""
    model.eval()
    encoded = vocab.encode(name.strip(), MAX_LENGTH)
    x = torch.tensor([encoded], dtype=torch.long).to(device)
    
    with torch.no_grad():
        logits, _ = model(x)
        probs = F.softmax(logits, dim=1)
    
    pred_idx = probs.argmax().item()
    confidence = probs.max().item() * 100
    gender = 'male' if pred_idx == 0 else 'female'
    gender_ar = 'ذكر' if pred_idx == 0 else 'أنثى'
    
    return {
        'name': name,
        'gender': gender,
        'gender_ar': gender_ar,
        'confidence': round(confidence, 2)
    }


# اختبار التنبؤ
test_names = [
    "محمد", "فاطمة", "أحمد", "مريم", "عبدالله",
    "John", "Mary", "Michael", "Jennifer", "David"
]

print("\n🔮 Prediction Examples:")
print("-" * 50)
for name in test_names:
    result = predict_name(model, vocab, name, device)
    print(f"   {result['name']:15s} → {result['gender']:6s} ({result['gender_ar']}) "
          f"[{result['confidence']:.1f}%]")

print("\n✅ Done!")

# ============================================================
# 📤 SECTION 11: Save to Google Drive (Optional)
# ============================================================

# Uncomment the following to save to Google Drive:
"""
from google.colab import drive
drive.mount('/content/drive')

import shutil
shutil.copy('gender_model.pth', '/content/drive/MyDrive/gender_model.pth')
shutil.copy('training_history.png', '/content/drive/MyDrive/training_history.png')
shutil.copy('confusion_matrix.png', '/content/drive/MyDrive/confusion_matrix.png')

print("✅ Files saved to Google Drive!")
"""
