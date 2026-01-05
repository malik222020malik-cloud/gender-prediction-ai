"""
نموذج LSTM للتنبؤ بالجنس
LSTM Model for Gender Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class Attention(nn.Module):
    """
    آلية الانتباه للتركيز على الأحرف المهمة
    Attention mechanism for focusing on important characters
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(
        self,
        lstm_output: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        حساب الانتباه
        
        Args:
            lstm_output: مخرجات LSTM [batch, seq, hidden]
            mask: قناع للأحرف الصالحة [batch, seq]
        
        Returns:
            context: السياق المُرجّح [batch, hidden]
            weights: أوزان الانتباه [batch, seq]
        """
        # حساب أوزان الانتباه
        attn_weights = self.attention(lstm_output).squeeze(-1)  # [batch, seq]
        
        # تطبيق القناع
        if mask is not None:
            attn_weights = attn_weights.masked_fill(~mask, float('-inf'))
        
        # Softmax للتطبيع
        attn_weights = F.softmax(attn_weights, dim=1)  # [batch, seq]
        
        # حساب السياق المُرجّح
        context = torch.bmm(
            attn_weights.unsqueeze(1),  # [batch, 1, seq]
            lstm_output  # [batch, seq, hidden]
        ).squeeze(1)  # [batch, hidden]
        
        return context, attn_weights


class GenderLSTM(nn.Module):
    """
    نموذج LSTM ثنائي الاتجاه للتنبؤ بالجنس
    Bidirectional LSTM for Gender Prediction
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True
    ):
        """
        تهيئة النموذج
        
        Args:
            vocab_size: حجم المفردات
            embedding_dim: أبعاد التضمين
            hidden_dim: أبعاد الحالة المخفية
            num_layers: عدد طبقات LSTM
            dropout: نسبة الإسقاط
            bidirectional: اتجاهين
            use_attention: استخدام الانتباه
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.num_directions = 2 if bidirectional else 1
        
        # طبقة التضمين
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )
        
        # طبقة LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # حجم المخرجات من LSTM
        lstm_output_dim = hidden_dim * self.num_directions
        
        # آلية الانتباه
        if use_attention:
            self.attention = Attention(lstm_output_dim)
        
        # طبقات التصنيف
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)  # male/female
        )
        
        # تهيئة الأوزان
        self._init_weights()
    
    def _init_weights(self):
        """تهيئة الأوزان"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    nn.init.orthogonal_(param)
                elif len(param.shape) >= 2:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        المرور الأمامي
        
        Args:
            x: التسلسل المُشفّر [batch, seq]
            lengths: أطوال التسلسلات الفعلية
        
        Returns:
            logits: التنبؤات [batch, 2]
            attention_weights: أوزان الانتباه (إذا مُستخدم)
        """
        batch_size = x.size(0)
        
        # إنشاء القناع
        mask = (x != 0)  # [batch, seq]
        
        # التضمين
        embedded = self.embedding(x)  # [batch, seq, embed]
        
        # LSTM مع pack_padded_sequence للكفاءة
        if lengths is not None:
            lengths = lengths.cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded,
                lengths,
                batch_first=True,
                enforce_sorted=False
            )
            lstm_out, (hidden, cell) = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out,
                batch_first=True
            )
        else:
            lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # استخراج التمثيل النهائي
        attention_weights = None
        
        if self.use_attention:
            # استخدام الانتباه
            context, attention_weights = self.attention(lstm_out, mask)
        else:
            # استخدام الحالة المخفية الأخيرة
            if self.bidirectional:
                # دمج الاتجاهين
                context = torch.cat([
                    hidden[-2, :, :],  # اتجاه أمامي
                    hidden[-1, :, :]   # اتجاه خلفي
                ], dim=1)
            else:
                context = hidden[-1, :, :]
        
        # التصنيف
        logits = self.classifier(context)
        
        return logits, attention_weights
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        التنبؤ بالاحتمالات
        
        Args:
            x: التسلسل المُشفّر [batch, seq]
        
        Returns:
            probabilities: الاحتمالات [batch, 2]
        """
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(x)
            probs = F.softmax(logits, dim=1)
        return probs
    
    def predict_gender(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        التنبؤ بالجنس والثقة
        
        Returns:
            predictions: التنبؤات [batch]
            confidence: مستوى الثقة [batch]
        """
        probs = self.predict(x)
        confidence, predictions = probs.max(dim=1)
        return predictions, confidence


class GenderLSTMWithFeatures(GenderLSTM):
    """
    نموذج LSTM مع ميزات إضافية
    LSTM with additional handcrafted features
    """
    
    def __init__(
        self,
        vocab_size: int,
        num_extra_features: int = 10,
        **kwargs
    ):
        super().__init__(vocab_size, **kwargs)
        
        self.num_extra_features = num_extra_features
        
        # تحديث المصنّف ليشمل الميزات الإضافية
        lstm_output_dim = self.hidden_dim * self.num_directions
        combined_dim = lstm_output_dim + num_extra_features
        
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, self.hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(self.hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.hidden_dim // 2, 2)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        extra_features: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        المرور الأمامي مع ميزات إضافية
        """
        batch_size = x.size(0)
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
        
        attention_weights = None
        if self.use_attention:
            context, attention_weights = self.attention(lstm_out, mask)
        else:
            if self.bidirectional:
                context = torch.cat([lstm_out[:, -1, :self.hidden_dim],
                                    lstm_out[:, 0, self.hidden_dim:]], dim=1)
            else:
                context = lstm_out[:, -1, :]
        
        # دمج الميزات الإضافية
        if extra_features is not None:
            context = torch.cat([context, extra_features], dim=1)
        
        logits = self.classifier(context)
        return logits, attention_weights


if __name__ == "__main__":
    # اختبار النموذج
    batch_size = 32
    seq_len = 20
    vocab_size = 100
    
    # إنشاء بيانات وهمية
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    lengths = torch.randint(5, seq_len, (batch_size,))
    
    # إنشاء النموذج
    model = GenderLSTM(
        vocab_size=vocab_size,
        embedding_dim=64,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3,
        bidirectional=True,
        use_attention=True
    )
    
    # اختبار المرور الأمامي
    logits, attn_weights = model(x, lengths)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Attention shape: {attn_weights.shape if attn_weights is not None else 'None'}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
