"""
نظام التدريب للنموذج
Training System for the Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    StepLR,
    ReduceLROnPlateau,
    OneCycleLR
)
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, Optional, Tuple, List, Callable
import time
import os
from tqdm import tqdm
import json
from pathlib import Path


class EarlyStopping:
    """
    إيقاف مبكر لمنع التدريب الزائد
    Early stopping to prevent overfitting
    """
    
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.001,
        mode: str = 'min'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


class FocalLoss(nn.Module):
    """
    Focal Loss للتركيز على الحالات الصعبة
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class GenderTrainer:
    """
    نظام التدريب الرئيسي
    Main Training System
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: Dict,
        device: Optional[str] = None
    ):
        """
        تهيئة المدرّب
        
        Args:
            model: النموذج للتدريب
            train_loader: محمّل بيانات التدريب
            val_loader: محمّل بيانات التحقق
            config: إعدادات التدريب
            device: الجهاز (CPU/GPU)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # تحديد الجهاز
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = self.model.to(self.device)
        
        # إعداد دالة الخسارة
        self.criterion = self._setup_criterion()
        
        # إعداد المُحسّن
        self.optimizer = self._setup_optimizer()
        
        # إعداد المجدول
        self.scheduler = self._setup_scheduler()
        
        # الإيقاف المبكر
        self.early_stopping = EarlyStopping(
            patience=config.get('early_stopping_patience', 5),
            min_delta=config.get('early_stopping_delta', 0.001)
        )
        
        # Mixed Precision Training
        self.use_amp = config.get('use_amp', True) and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        # تاريخ التدريب
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        # أفضل نموذج
        self.best_val_loss = float('inf')
        self.best_model_state = None
    
    def _setup_criterion(self) -> nn.Module:
        """إعداد دالة الخسارة"""
        loss_type = self.config.get('loss', 'cross_entropy')
        
        if loss_type == 'focal':
            return FocalLoss(
                alpha=self.config.get('focal_alpha', 1.0),
                gamma=self.config.get('focal_gamma', 2.0)
            )
        else:
            # استخدام أوزان الفئات إذا متوفرة
            weights = self.config.get('class_weights')
            if weights is not None:
                weights = torch.tensor(weights, dtype=torch.float32).to(self.device)
            return nn.CrossEntropyLoss(weight=weights)
    
    def _setup_optimizer(self) -> optim.Optimizer:
        """إعداد المُحسّن"""
        optimizer_type = self.config.get('optimizer', 'adamw')
        lr = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 0.0001)
        
        if optimizer_type == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_type == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_type == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    def _setup_scheduler(self):
        """إعداد مجدول معدل التعلم"""
        scheduler_type = self.config.get('scheduler', 'cosine')
        epochs = self.config.get('epochs', 50)
        
        if scheduler_type == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=epochs,
                eta_min=1e-6
            )
        elif scheduler_type == 'step':
            return StepLR(
                self.optimizer,
                step_size=10,
                gamma=0.1
            )
        elif scheduler_type == 'plateau':
            return ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=3
            )
        elif scheduler_type == 'onecycle':
            return OneCycleLR(
                self.optimizer,
                max_lr=self.config.get('learning_rate', 0.001) * 10,
                epochs=epochs,
                steps_per_epoch=len(self.train_loader)
            )
        else:
            return None
    
    def train_epoch(self) -> Tuple[float, float]:
        """تدريب حقبة واحدة"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        
        for batch in pbar:
            names, labels, lengths = batch
            names = names.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    logits, _ = self.model(names, lengths)
                    loss = self.criterion(logits, labels)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, _ = self.model(names, lengths)
                loss = self.criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            
            total_loss += loss.item() * names.size(0)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += names.size(0)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        return total_loss / total, correct / total
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """تقييم على بيانات التحقق"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in tqdm(self.val_loader, desc='Validating', leave=False):
            names, labels, lengths = batch
            names = names.to(self.device)
            labels = labels.to(self.device)
            
            if self.use_amp:
                with autocast():
                    logits, _ = self.model(names, lengths)
                    loss = self.criterion(logits, labels)
            else:
                logits, _ = self.model(names, lengths)
                loss = self.criterion(logits, labels)
            
            total_loss += loss.item() * names.size(0)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += names.size(0)
        
        return total_loss / total, correct / total
    
    def train(self) -> Dict:
        """تدريب كامل"""
        epochs = self.config.get('epochs', 50)
        save_dir = self.config.get('save_dir', './models/saved')
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"{'='*60}")
        print(f"Starting Training on {self.device}")
        print(f"{'='*60}")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Epochs: {epochs}")
        print(f"Batch Size: {self.train_loader.batch_size}")
        print(f"Learning Rate: {self.config.get('learning_rate', 0.001)}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # التدريب
            train_loss, train_acc = self.train_epoch()
            
            # التحقق
            val_loss, val_acc = self.validate()
            
            # تحديث المجدول
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                elif not isinstance(self.scheduler, OneCycleLR):
                    self.scheduler.step()
            
            # حفظ التاريخ
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # حفظ أفضل نموذج
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.save_checkpoint(os.path.join(save_dir, 'best_model.pth'))
            
            # طباعة التقدم
            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
                  f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")
            
            # فحص الإيقاف المبكر
            if self.early_stopping(val_loss):
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training completed in {total_time/60:.2f} minutes")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}")
        
        # تحميل أفضل نموذج
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        # حفظ التاريخ
        history_path = os.path.join(save_dir, 'history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        return self.history
    
    def save_checkpoint(self, path: str):
        """حفظ نقطة تحقق"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'history': self.history,
            'best_val_loss': self.best_val_loss
        }
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """تحميل نقطة تحقق"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    config: Optional[Dict] = None,
    device: Optional[str] = None
) -> Tuple[nn.Module, Dict]:
    """
    دالة مساعدة للتدريب
    
    Args:
        model: النموذج
        train_loader: محمّل التدريب
        val_loader: محمّل التحقق
        config: الإعدادات
        device: الجهاز
    
    Returns:
        النموذج المُدرّب والتاريخ
    """
    if config is None:
        config = {
            'epochs': 50,
            'learning_rate': 0.001,
            'weight_decay': 0.0001,
            'scheduler': 'cosine',
            'early_stopping_patience': 5
        }
    
    trainer = GenderTrainer(model, train_loader, val_loader, config, device)
    history = trainer.train()
    
    return model, history


if __name__ == "__main__":
    # اختبار
    import sys
    sys.path.append('..')
    from data.data_generator import NameDataGenerator
    from data.data_loader import GenderDataLoader
    from models.lstm_model import GenderLSTM
    
    # توليد بيانات
    generator = NameDataGenerator()
    df = generator.generate_full_dataset(total_count=5000)
    
    # تحميل البيانات
    loader = GenderDataLoader(df=df, batch_size=64)
    
    # إنشاء النموذج
    model = GenderLSTM(
        vocab_size=len(loader.vocab),
        embedding_dim=64,
        hidden_dim=128,
        num_layers=2
    )
    
    # التدريب
    config = {
        'epochs': 5,
        'learning_rate': 0.001,
        'save_dir': './models/test'
    }
    
    trainer = GenderTrainer(
        model,
        loader.get_train_loader(),
        loader.get_val_loader(),
        config
    )
    
    history = trainer.train()
