"""
نموذج Transformer للتنبؤ بالجنس
Transformer Model for Gender Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional


class PositionalEncoding(nn.Module):
    """
    ترميز الموقع لـ Transformer
    Positional Encoding for Transformer
    """
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # حساب ترميز الموقع
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        إضافة ترميز الموقع
        
        Args:
            x: المدخلات [batch, seq, d_model]
        
        Returns:
            المخرجات مع ترميز الموقع
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoderBlock(nn.Module):
    """
    كتلة Transformer Encoder
    """
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Multi-Head Attention
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        
        # Feed Forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        المرور الأمامي
        
        Args:
            x: المدخلات [batch, seq, d_model]
            mask: قناع الانتباه
        
        Returns:
            المخرجات وأوزان الانتباه
        """
        # Self-Attention مع Residual Connection
        attn_out, attn_weights = self.self_attn(
            x, x, x, key_padding_mask=mask
        )
        x = self.norm1(x + self.dropout(attn_out))
        
        # Feed Forward مع Residual Connection
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x, attn_weights


class GenderTransformer(nn.Module):
    """
    نموذج Transformer للتنبؤ بالجنس
    Transformer Model for Gender Prediction
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 50,
        pooling: str = 'cls'  # 'cls', 'mean', 'max'
    ):
        """
        تهيئة النموذج
        
        Args:
            vocab_size: حجم المفردات
            d_model: أبعاد النموذج
            nhead: عدد رؤوس الانتباه
            num_layers: عدد طبقات Encoder
            dim_feedforward: أبعاد Feed Forward
            dropout: نسبة الإسقاط
            max_len: الطول الأقصى
            pooling: طريقة التجميع
        """
        super().__init__()
        
        self.d_model = d_model
        self.pooling = pooling
        
        # رمز [CLS]
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # طبقة التضمين
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        
        # ترميز الموقع
        self.pos_encoder = PositionalEncoding(d_model, max_len + 1, dropout)
        
        # طبقات Transformer
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        
        # Layer Norm النهائي
        self.final_norm = nn.LayerNorm(d_model)
        
        # المصنّف
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)
        )
        
        # تهيئة الأوزان
        self._init_weights()
    
    def _init_weights(self):
        """تهيئة الأوزان"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        المرور الأمامي
        
        Args:
            x: التسلسل المُشفّر [batch, seq]
            lengths: أطوال التسلسلات (لم يُستخدم حالياً)
        
        Returns:
            logits: التنبؤات [batch, 2]
            attention_weights: أوزان الانتباه
        """
        batch_size = x.size(0)
        
        # إنشاء قناع الـ padding
        padding_mask = (x == 0)  # [batch, seq] - True للمواقع المُكمّلة
        
        # التضمين
        embedded = self.embedding(x) * math.sqrt(self.d_model)  # [batch, seq, d_model]
        
        # إضافة رمز [CLS]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # [batch, 1, d_model]
        embedded = torch.cat([cls_tokens, embedded], dim=1)  # [batch, seq+1, d_model]
        
        # تحديث القناع ليشمل [CLS]
        cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=x.device)
        padding_mask = torch.cat([cls_mask, padding_mask], dim=1)
        
        # ترميز الموقع
        embedded = self.pos_encoder(embedded)
        
        # مرور عبر طبقات Transformer
        attention_weights = None
        for layer in self.layers:
            embedded, attention_weights = layer(embedded, padding_mask)
        
        # Layer Norm النهائي
        embedded = self.final_norm(embedded)
        
        # استخراج التمثيل
        if self.pooling == 'cls':
            # استخدام رمز [CLS]
            pooled = embedded[:, 0, :]
        elif self.pooling == 'mean':
            # متوسط جميع التمثيلات (باستثناء padding)
            mask = ~padding_mask[:, 1:].unsqueeze(-1)  # استثناء [CLS]
            masked_embedded = embedded[:, 1:, :] * mask
            pooled = masked_embedded.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:  # max
            # الحد الأقصى
            masked_embedded = embedded[:, 1:, :].masked_fill(
                padding_mask[:, 1:].unsqueeze(-1), float('-inf')
            )
            pooled = masked_embedded.max(dim=1)[0]
        
        # التصنيف
        logits = self.classifier(pooled)
        
        return logits, attention_weights
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """التنبؤ بالاحتمالات"""
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(x)
            probs = F.softmax(logits, dim=1)
        return probs
    
    def predict_gender(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """التنبؤ بالجنس والثقة"""
        probs = self.predict(x)
        confidence, predictions = probs.max(dim=1)
        return predictions, confidence


class GenderTransformerSmall(GenderTransformer):
    """
    نسخة صغيرة وسريعة من Transformer
    """
    
    def __init__(self, vocab_size: int, **kwargs):
        defaults = {
            'd_model': 64,
            'nhead': 4,
            'num_layers': 2,
            'dim_feedforward': 256,
            'dropout': 0.1
        }
        defaults.update(kwargs)
        super().__init__(vocab_size, **defaults)


class GenderTransformerLarge(GenderTransformer):
    """
    نسخة كبيرة وأكثر دقة من Transformer
    """
    
    def __init__(self, vocab_size: int, **kwargs):
        defaults = {
            'd_model': 256,
            'nhead': 8,
            'num_layers': 6,
            'dim_feedforward': 1024,
            'dropout': 0.1
        }
        defaults.update(kwargs)
        super().__init__(vocab_size, **defaults)


if __name__ == "__main__":
    # اختبار النموذج
    batch_size = 32
    seq_len = 20
    vocab_size = 100
    
    # إنشاء بيانات وهمية
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # اختبار النماذج المختلفة
    models = {
        'Small': GenderTransformerSmall(vocab_size),
        'Base': GenderTransformer(vocab_size),
        'Large': GenderTransformerLarge(vocab_size)
    }
    
    for name, model in models.items():
        logits, attn = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"{name}: Output shape = {logits.shape}, Parameters = {params:,}")
