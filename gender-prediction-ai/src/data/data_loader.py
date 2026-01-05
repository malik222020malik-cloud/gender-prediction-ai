"""
محمّل البيانات وDataset للتدريب
Data Loader and Dataset for Training
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, List
from collections import Counter
import os


class NameVocabulary:
    """
    فئة لإدارة مفردات الأحرف
    Character vocabulary manager
    """
    
    PAD_TOKEN = '<PAD>'
    UNK_TOKEN = '<UNK>'
    
    def __init__(self):
        self.char2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2char = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self.char_freq = Counter()
    
    def build_vocab(self, names: List[str], min_freq: int = 1):
        """
        بناء المفردات من قائمة الأسماء
        
        Args:
            names: قائمة الأسماء
            min_freq: الحد الأدنى للتكرار
        """
        # حساب تكرار الأحرف
        for name in names:
            for char in name:
                self.char_freq[char] += 1
        
        # إضافة الأحرف للمفردات
        idx = len(self.char2idx)
        for char, freq in self.char_freq.items():
            if freq >= min_freq and char not in self.char2idx:
                self.char2idx[char] = idx
                self.idx2char[idx] = char
                idx += 1
    
    def encode(self, name: str, max_length: int = 30) -> List[int]:
        """
        ترميز الاسم إلى أرقام
        
        Args:
            name: الاسم للترميز
            max_length: الطول الأقصى
        
        Returns:
            قائمة الأرقام
        """
        encoded = []
        for char in name[:max_length]:
            if char in self.char2idx:
                encoded.append(self.char2idx[char])
            else:
                encoded.append(self.char2idx[self.UNK_TOKEN])
        
        # Padding
        while len(encoded) < max_length:
            encoded.append(self.char2idx[self.PAD_TOKEN])
        
        return encoded
    
    def decode(self, indices: List[int]) -> str:
        """
        فك ترميز الأرقام إلى اسم
        
        Args:
            indices: قائمة الأرقام
        
        Returns:
            الاسم
        """
        chars = []
        for idx in indices:
            if idx == self.char2idx[self.PAD_TOKEN]:
                break
            if idx in self.idx2char:
                chars.append(self.idx2char[idx])
        return ''.join(chars)
    
    def __len__(self):
        return len(self.char2idx)
    
    def save(self, path: str):
        """حفظ المفردات"""
        import json
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'char2idx': self.char2idx,
                'idx2char': {str(k): v for k, v in self.idx2char.items()}
            }, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'NameVocabulary':
        """تحميل المفردات"""
        import json
        vocab = cls()
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            vocab.char2idx = data['char2idx']
            vocab.idx2char = {int(k): v for k, v in data['idx2char'].items()}
        return vocab


class GenderDataset(Dataset):
    """
    Dataset للتنبؤ بالجنس
    Gender Prediction Dataset
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        vocab: NameVocabulary,
        max_length: int = 30
    ):
        """
        تهيئة Dataset
        
        Args:
            df: DataFrame مع الأسماء والجنس
            vocab: مفردات الأحرف
            max_length: الطول الأقصى للاسم
        """
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.max_length = max_length
        
        # تحويل الجنس إلى أرقام
        self.gender2idx = {'male': 0, 'female': 1}
        self.idx2gender = {0: 'male', 1: 'female'}
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        الحصول على عنصر
        
        Returns:
            (encoded_name, gender_label, name_length)
        """
        row = self.df.iloc[idx]
        name = row['name']
        gender = row['gender']
        
        # الترميز
        encoded = self.vocab.encode(name, self.max_length)
        label = self.gender2idx[gender]
        length = min(len(name), self.max_length)
        
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
            length
        )


class GenderDataLoader:
    """
    محمّل البيانات الرئيسي
    Main Data Loader
    """
    
    def __init__(
        self,
        data_path: Optional[str] = None,
        df: Optional[pd.DataFrame] = None,
        max_length: int = 30,
        batch_size: int = 256,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        num_workers: int = 0,
        seed: int = 42
    ):
        """
        تهيئة المحمّل
        
        Args:
            data_path: مسار ملف البيانات (CSV)
            df: DataFrame مباشر
            max_length: الطول الأقصى للاسم
            batch_size: حجم الدفعة
            train_ratio: نسبة التدريب
            val_ratio: نسبة التحقق
            test_ratio: نسبة الاختبار
            num_workers: عدد العمال للتحميل
            seed: بذرة العشوائية
        """
        self.max_length = max_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        
        # تحميل البيانات
        if df is not None:
            self.df = df
        elif data_path is not None:
            self.df = pd.read_csv(data_path)
        else:
            raise ValueError("يجب تحديد data_path أو df")
        
        # بناء المفردات
        self.vocab = NameVocabulary()
        self.vocab.build_vocab(self.df['name'].tolist())
        
        # تقسيم البيانات
        self._split_data(train_ratio, val_ratio, test_ratio)
    
    def _split_data(
        self,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float
    ):
        """تقسيم البيانات مع التوازن"""
        from sklearn.model_selection import train_test_split
        
        # التقسيم الطبقي
        train_df, temp_df = train_test_split(
            self.df,
            test_size=(1 - train_ratio),
            stratify=self.df['gender'],
            random_state=self.seed
        )
        
        val_size = val_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_size),
            stratify=temp_df['gender'],
            random_state=self.seed
        )
        
        self.train_df = train_df.reset_index(drop=True)
        self.val_df = val_df.reset_index(drop=True)
        self.test_df = test_df.reset_index(drop=True)
    
    def get_train_loader(self) -> DataLoader:
        """الحصول على DataLoader للتدريب"""
        dataset = GenderDataset(self.train_df, self.vocab, self.max_length)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_val_loader(self) -> DataLoader:
        """الحصول على DataLoader للتحقق"""
        dataset = GenderDataset(self.val_df, self.vocab, self.max_length)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_test_loader(self) -> DataLoader:
        """الحصول على DataLoader للاختبار"""
        dataset = GenderDataset(self.test_df, self.vocab, self.max_length)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_class_weights(self) -> torch.Tensor:
        """حساب أوزان الفئات للتوازن"""
        from sklearn.utils.class_weight import compute_class_weight
        
        labels = self.train_df['gender'].map({'male': 0, 'female': 1}).values
        weights = compute_class_weight(
            class_weight='balanced',
            classes=np.array([0, 1]),
            y=labels
        )
        return torch.tensor(weights, dtype=torch.float32)
    
    def get_statistics(self) -> Dict:
        """الحصول على إحصائيات البيانات"""
        return {
            'vocab_size': len(self.vocab),
            'train_size': len(self.train_df),
            'val_size': len(self.val_df),
            'test_size': len(self.test_df),
            'train_gender_dist': self.train_df['gender'].value_counts().to_dict(),
            'val_gender_dist': self.val_df['gender'].value_counts().to_dict(),
            'test_gender_dist': self.test_df['gender'].value_counts().to_dict(),
        }


if __name__ == "__main__":
    # اختبار
    from data_generator import NameDataGenerator
    
    # توليد بيانات
    generator = NameDataGenerator()
    df = generator.generate_full_dataset(total_count=5000)
    
    # إنشاء المحمّل
    loader = GenderDataLoader(df=df, batch_size=64)
    
    print("=== إحصائيات البيانات ===")
    for key, value in loader.get_statistics().items():
        print(f"{key}: {value}")
    
    # اختبار التحميل
    train_loader = loader.get_train_loader()
    for batch in train_loader:
        names, labels, lengths = batch
        print(f"\nBatch shape: {names.shape}")
        print(f"Labels: {labels[:5]}")
        print(f"Lengths: {lengths[:5]}")
        break
