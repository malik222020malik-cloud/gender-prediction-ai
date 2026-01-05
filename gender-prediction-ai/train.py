"""
سكربت التدريب الرئيسي
Main Training Script
"""

import sys
import os
import argparse
import yaml
import torch

# إضافة المسار للمشروع
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.data_generator import NameDataGenerator
from src.data.data_loader import GenderDataLoader
from src.models.lstm_model import GenderLSTM
from src.models.transformer_model import GenderTransformer
from src.training.trainer import GenderTrainer
from src.training.evaluator import GenderEvaluator, print_metrics


def load_config(config_path: str = 'config.yaml') -> dict:
    """تحميل الإعدادات"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main(args):
    """الدالة الرئيسية للتدريب"""
    
    # تحميل الإعدادات
    if args.config:
        config = load_config(args.config)
    else:
        config = load_config()
    
    # تحديث الإعدادات من الأرغمنتات
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.model:
        config['model']['type'] = args.model
    
    print("="*60)
    print("🚀 Gender Prediction Model Training")
    print("="*60)
    
    # 1. توليد/تحميل البيانات
    print("\n📊 Loading/Generating Data...")
    
    if args.data_path and os.path.exists(args.data_path):
        print(f"Loading data from {args.data_path}")
        data_loader = GenderDataLoader(
            data_path=args.data_path,
            max_length=config['data']['max_name_length'],
            batch_size=config['training']['batch_size']
        )
    else:
        print("Generating synthetic data...")
        generator = NameDataGenerator(seed=42)
        df = generator.generate_full_dataset(
            total_count=config['data']['train_size'] + 
                       config['data']['val_size'] + 
                       config['data']['test_size'],
            languages=config['data']['languages'],
            include_synthetic=True,
            augment=config['data']['augmentation']['enabled'],
            noise_ratio=config['data']['augmentation']['noise_ratio']
        )
        
        data_loader = GenderDataLoader(
            df=df,
            max_length=config['data']['max_name_length'],
            batch_size=config['training']['batch_size']
        )
    
    # طباعة إحصائيات البيانات
    stats = data_loader.get_statistics()
    print(f"\n📈 Data Statistics:")
    print(f"  Vocabulary Size: {stats['vocab_size']}")
    print(f"  Training Samples: {stats['train_size']}")
    print(f"  Validation Samples: {stats['val_size']}")
    print(f"  Test Samples: {stats['test_size']}")
    
    # 2. إنشاء النموذج
    print(f"\n🤖 Creating {config['model']['type'].upper()} Model...")
    
    vocab_size = len(data_loader.vocab)
    
    if config['model']['type'] == 'lstm':
        model = GenderLSTM(
            vocab_size=vocab_size,
            embedding_dim=config['model']['embedding_dim'],
            hidden_dim=config['model']['lstm']['hidden_dim'],
            num_layers=config['model']['lstm']['num_layers'],
            dropout=config['model']['lstm']['dropout'],
            bidirectional=config['model']['lstm']['bidirectional'],
            use_attention=True
        )
    else:  # transformer
        model = GenderTransformer(
            vocab_size=vocab_size,
            d_model=config['model']['transformer']['d_model'],
            nhead=config['model']['transformer']['nhead'],
            num_layers=config['model']['transformer']['num_layers'],
            dropout=config['model']['transformer']['dropout'],
            max_len=config['data']['max_name_length']
        )
    
    # طباعة معلومات النموذج
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total Parameters: {total_params:,}")
    print(f"  Trainable Parameters: {trainable_params:,}")
    
    # 3. إعداد التدريب
    print("\n⚙️ Setting up Training...")
    
    # حساب أوزان الفئات
    class_weights = None
    if config['training']['class_weights'] == 'balanced':
        class_weights = data_loader.get_class_weights().tolist()
    
    train_config = {
        'epochs': config['training']['epochs'],
        'learning_rate': config['training']['learning_rate'],
        'weight_decay': config['training']['weight_decay'],
        'scheduler': config['training']['scheduler']['type'],
        'early_stopping_patience': config['training']['early_stopping']['patience'],
        'early_stopping_delta': config['training']['early_stopping']['min_delta'],
        'class_weights': class_weights,
        'save_dir': config['paths']['models_dir'],
        'use_amp': True
    }
    
    trainer = GenderTrainer(
        model=model,
        train_loader=data_loader.get_train_loader(),
        val_loader=data_loader.get_val_loader(),
        config=train_config
    )
    
    # 4. التدريب
    print("\n🎯 Starting Training...")
    history = trainer.train()
    
    # 5. التقييم النهائي
    print("\n📊 Final Evaluation on Test Set...")
    
    evaluator = GenderEvaluator(model, trainer.device)
    test_metrics = evaluator.compute_metrics(data_loader.get_test_loader())
    print_metrics(test_metrics)
    
    # حفظ التقرير
    report = evaluator.generate_report(
        data_loader.get_test_loader(),
        save_dir=os.path.join(config['paths']['models_dir'], 'evaluation')
    )
    
    # حفظ المفردات
    vocab_path = os.path.join(config['paths']['models_dir'], 'vocab.json')
    data_loader.vocab.save(vocab_path)
    print(f"\n✅ Vocabulary saved to {vocab_path}")
    
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"\n📁 Model saved to: {config['paths']['models_dir']}")
    print(f"📊 Final Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    
    return model, history, test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Gender Prediction Model')
    
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--data-path', type=str, default=None,
                       help='Path to CSV data file')
    parser.add_argument('--model', type=str, choices=['lstm', 'transformer'],
                       help='Model type')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    
    args = parser.parse_args()
    main(args)
