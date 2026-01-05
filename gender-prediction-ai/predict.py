"""
سكربت التنبؤ
Prediction Script
"""

import sys
import os
import argparse
import json
import torch
import pandas as pd
from typing import List, Dict, Union
from tqdm import tqdm

# إضافة المسار للمشروع
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.data_loader import NameVocabulary
from src.models.lstm_model import GenderLSTM
from src.models.transformer_model import GenderTransformer


class GenderPredictor:
    """
    فئة التنبؤ بالجنس
    Gender Prediction Class
    """
    
    def __init__(
        self,
        model_path: str,
        vocab_path: str,
        model_type: str = 'lstm',
        device: str = None
    ):
        """
        تهيئة المنبئ
        
        Args:
            model_path: مسار النموذج المحفوظ
            vocab_path: مسار ملف المفردات
            model_type: نوع النموذج (lstm أو transformer)
            device: الجهاز (CPU/GPU)
        """
        # تحديد الجهاز
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # تحميل المفردات
        self.vocab = NameVocabulary.load(vocab_path)
        self.max_length = 30
        
        # تحميل النموذج
        checkpoint = torch.load(model_path, map_location=self.device)
        
        vocab_size = len(self.vocab)
        
        if model_type == 'lstm':
            self.model = GenderLSTM(
                vocab_size=vocab_size,
                embedding_dim=128,
                hidden_dim=256,
                num_layers=2,
                dropout=0.3,
                bidirectional=True,
                use_attention=True
            )
        else:
            self.model = GenderTransformer(
                vocab_size=vocab_size,
                d_model=128,
                nhead=8,
                num_layers=3
            )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.idx2gender = {0: 'male', 1: 'female'}
        self.gender2arabic = {'male': 'ذكر', 'female': 'أنثى'}
    
    def _preprocess_name(self, name: str) -> torch.Tensor:
        """معالجة الاسم قبل التنبؤ"""
        # تنظيف الاسم
        name = name.strip()
        
        # الترميز
        encoded = self.vocab.encode(name, self.max_length)
        return torch.tensor([encoded], dtype=torch.long)
    
    @torch.no_grad()
    def predict(self, name: str) -> Dict:
        """
        التنبؤ بجنس اسم واحد
        
        Args:
            name: الاسم للتنبؤ
        
        Returns:
            قاموس مع الجنس والثقة
        """
        x = self._preprocess_name(name).to(self.device)
        
        logits, attention = self.model(x)
        probs = torch.softmax(logits, dim=1)
        
        confidence, pred_idx = probs.max(dim=1)
        gender = self.idx2gender[pred_idx.item()]
        
        return {
            'name': name,
            'gender': gender,
            'gender_ar': self.gender2arabic[gender],
            'confidence': round(confidence.item() * 100, 2),
            'probabilities': {
                'male': round(probs[0, 0].item() * 100, 2),
                'female': round(probs[0, 1].item() * 100, 2)
            }
        }
    
    @torch.no_grad()
    def predict_batch(
        self,
        names: List[str],
        batch_size: int = 256
    ) -> List[Dict]:
        """
        التنبؤ بجنس قائمة أسماء
        
        Args:
            names: قائمة الأسماء
            batch_size: حجم الدفعة
        
        Returns:
            قائمة النتائج
        """
        results = []
        
        for i in tqdm(range(0, len(names), batch_size), desc='Predicting'):
            batch_names = names[i:i+batch_size]
            
            # ترميز الدفعة
            encoded = [self.vocab.encode(n.strip(), self.max_length) for n in batch_names]
            x = torch.tensor(encoded, dtype=torch.long).to(self.device)
            
            logits, _ = self.model(x)
            probs = torch.softmax(logits, dim=1)
            
            for j, name in enumerate(batch_names):
                confidence, pred_idx = probs[j].max(dim=0)
                gender = self.idx2gender[pred_idx.item()]
                
                results.append({
                    'name': name,
                    'gender': gender,
                    'gender_ar': self.gender2arabic[gender],
                    'confidence': round(confidence.item() * 100, 2)
                })
        
        return results
    
    def predict_file(
        self,
        input_path: str,
        output_path: str,
        name_column: str = 'name',
        batch_size: int = 256
    ) -> pd.DataFrame:
        """
        التنبؤ من ملف CSV
        
        Args:
            input_path: مسار ملف الإدخال
            output_path: مسار ملف الإخراج
            name_column: اسم عمود الأسماء
            batch_size: حجم الدفعة
        
        Returns:
            DataFrame مع النتائج
        """
        # قراءة الملف
        df = pd.read_csv(input_path)
        
        if name_column not in df.columns:
            raise ValueError(f"Column '{name_column}' not found in file")
        
        names = df[name_column].tolist()
        
        # التنبؤ
        print(f"🔮 Predicting {len(names):,} names...")
        results = self.predict_batch(names, batch_size)
        
        # إضافة النتائج
        df['predicted_gender'] = [r['gender'] for r in results]
        df['predicted_gender_ar'] = [r['gender_ar'] for r in results]
        df['confidence'] = [r['confidence'] for r in results]
        
        # حفظ النتائج
        df.to_csv(output_path, index=False)
        print(f"✅ Results saved to {output_path}")
        
        # إحصائيات
        print(f"\n📊 Summary:")
        print(f"  Total: {len(df):,}")
        print(f"  Males: {(df['predicted_gender'] == 'male').sum():,}")
        print(f"  Females: {(df['predicted_gender'] == 'female').sum():,}")
        print(f"  Avg Confidence: {df['confidence'].mean():.2f}%")
        
        return df


def interactive_mode(predictor: GenderPredictor):
    """الوضع التفاعلي"""
    print("\n" + "="*50)
    print("🎯 Gender Prediction - Interactive Mode")
    print("="*50)
    print("Enter names to predict gender (type 'quit' to exit)")
    print("-"*50)
    
    while True:
        try:
            name = input("\n📝 Enter name: ").strip()
            
            if name.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if not name:
                continue
            
            result = predictor.predict(name)
            
            print(f"\n   Name: {result['name']}")
            print(f"   Gender: {result['gender']} ({result['gender_ar']})")
            print(f"   Confidence: {result['confidence']}%")
            print(f"   Male Prob: {result['probabilities']['male']}%")
            print(f"   Female Prob: {result['probabilities']['female']}%")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description='Predict Gender from Names')
    
    parser.add_argument('--model', type=str, default='./models/saved/best_model.pth',
                       help='Path to saved model')
    parser.add_argument('--vocab', type=str, default='./models/saved/vocab.json',
                       help='Path to vocabulary file')
    parser.add_argument('--model-type', type=str, default='lstm',
                       choices=['lstm', 'transformer'])
    parser.add_argument('--name', type=str, help='Single name to predict')
    parser.add_argument('--input', type=str, help='Input CSV file')
    parser.add_argument('--output', type=str, help='Output CSV file')
    parser.add_argument('--column', type=str, default='name',
                       help='Name column in CSV')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Interactive mode')
    
    args = parser.parse_args()
    
    # تحميل المنبئ
    print("🔄 Loading model...")
    predictor = GenderPredictor(
        model_path=args.model,
        vocab_path=args.vocab,
        model_type=args.model_type
    )
    print(f"✅ Model loaded on {predictor.device}")
    
    if args.interactive:
        interactive_mode(predictor)
    elif args.name:
        result = predictor.predict(args.name)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.input:
        if not args.output:
            args.output = args.input.replace('.csv', '_predicted.csv')
        predictor.predict_file(args.input, args.output, args.column)
    else:
        interactive_mode(predictor)


if __name__ == "__main__":
    main()
