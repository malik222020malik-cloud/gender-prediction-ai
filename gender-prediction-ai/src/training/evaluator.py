"""
مقاييس التقييم الشاملة
Comprehensive Evaluation Metrics
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve
)
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns


class GenderEvaluator:
    """
    مقيّم شامل للنموذج
    Comprehensive Model Evaluator
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None
    ):
        self.model = model
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.idx2gender = {0: 'male', 1: 'female'}
    
    @torch.no_grad()
    def get_predictions(
        self,
        data_loader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        الحصول على التنبؤات
        
        Returns:
            y_true: القيم الحقيقية
            y_pred: التنبؤات
            y_prob: الاحتمالات
        """
        all_labels = []
        all_preds = []
        all_probs = []
        
        for batch in tqdm(data_loader, desc='Evaluating'):
            names, labels, lengths = batch
            names = names.to(self.device)
            
            logits, _ = self.model(names, lengths)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_labels.extend(labels.numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # احتمالية female
        
        return np.array(all_labels), np.array(all_preds), np.array(all_probs)
    
    def compute_metrics(
        self,
        data_loader,
        return_all: bool = False
    ) -> Dict:
        """
        حساب جميع المقاييس
        
        Args:
            data_loader: محمّل البيانات
            return_all: إرجاع التفاصيل الكاملة
        
        Returns:
            قاموس المقاييس
        """
        y_true, y_pred, y_prob = self.get_predictions(data_loader)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro'),
            'recall_macro': recall_score(y_true, y_pred, average='macro'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'roc_auc': roc_auc_score(y_true, y_prob),
        }
        
        # مقاييس لكل فئة
        for gender_idx, gender_name in self.idx2gender.items():
            y_binary = (y_true == gender_idx).astype(int)
            y_pred_binary = (y_pred == gender_idx).astype(int)
            
            metrics[f'precision_{gender_name}'] = precision_score(
                y_binary, y_pred_binary, zero_division=0
            )
            metrics[f'recall_{gender_name}'] = recall_score(
                y_binary, y_pred_binary, zero_division=0
            )
            metrics[f'f1_{gender_name}'] = f1_score(
                y_binary, y_pred_binary, zero_division=0
            )
        
        # مصفوفة الارتباك
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # التقرير التفصيلي
        if return_all:
            metrics['classification_report'] = classification_report(
                y_true, y_pred,
                target_names=['male', 'female'],
                output_dict=True
            )
            metrics['y_true'] = y_true.tolist()
            metrics['y_pred'] = y_pred.tolist()
            metrics['y_prob'] = y_prob.tolist()
        
        return metrics
    
    def compute_bias_metrics(
        self,
        data_loader,
        group_column: Optional[str] = None
    ) -> Dict:
        """
        حساب مقاييس التحيز
        
        Returns:
            مقاييس العدالة
        """
        y_true, y_pred, y_prob = self.get_predictions(data_loader)
        
        # Demographic Parity
        # نسبة التنبؤات الإيجابية لكل فئة
        male_positive_rate = (y_pred[y_true == 0] == 1).mean()
        female_positive_rate = (y_pred[y_true == 1] == 1).mean()
        
        # Equal Opportunity
        # نسبة الاستدعاء لكل فئة
        male_recall = recall_score(y_true == 0, y_pred == 0)
        female_recall = recall_score(y_true == 1, y_pred == 1)
        
        # Calibration
        # الفرق بين الاحتمالية المتوقعة والفعلية
        bins = np.linspace(0, 1, 11)
        calibration_error = 0
        for i in range(len(bins) - 1):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i+1])
            if mask.sum() > 0:
                expected = y_prob[mask].mean()
                observed = y_true[mask].mean()
                calibration_error += abs(expected - observed) * mask.sum()
        calibration_error /= len(y_prob)
        
        return {
            'demographic_parity_diff': abs(male_positive_rate - female_positive_rate),
            'equal_opportunity_diff': abs(male_recall - female_recall),
            'expected_calibration_error': calibration_error,
            'male_positive_rate': male_positive_rate,
            'female_positive_rate': female_positive_rate,
            'male_recall': male_recall,
            'female_recall': female_recall
        }
    
    def plot_confusion_matrix(
        self,
        data_loader,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """رسم مصفوفة الارتباك"""
        y_true, y_pred, _ = self.get_predictions(data_loader)
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Male', 'Female'],
            yticklabels=['Male', 'Female'],
            ax=ax
        )
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_roc_curve(
        self,
        data_loader,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """رسم منحنى ROC"""
        y_true, _, y_prob = self.get_predictions(data_loader)
        
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_precision_recall_curve(
        self,
        data_loader,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """رسم منحنى Precision-Recall"""
        y_true, _, y_prob = self.get_predictions(data_loader)
        
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def generate_report(
        self,
        data_loader,
        save_dir: Optional[str] = None
    ) -> Dict:
        """
        توليد تقرير شامل
        
        Args:
            data_loader: محمّل البيانات
            save_dir: مجلد الحفظ
        
        Returns:
            التقرير الكامل
        """
        import os
        
        # حساب المقاييس
        metrics = self.compute_metrics(data_loader, return_all=True)
        bias_metrics = self.compute_bias_metrics(data_loader)
        
        report = {
            'performance_metrics': {
                k: v for k, v in metrics.items()
                if k not in ['y_true', 'y_pred', 'y_prob', 'classification_report']
            },
            'bias_metrics': bias_metrics,
            'classification_report': metrics.get('classification_report', {})
        }
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            
            # حفظ الرسومات
            self.plot_confusion_matrix(data_loader, os.path.join(save_dir, 'confusion_matrix.png'))
            self.plot_roc_curve(data_loader, os.path.join(save_dir, 'roc_curve.png'))
            self.plot_precision_recall_curve(data_loader, os.path.join(save_dir, 'pr_curve.png'))
            
            # حفظ التقرير
            import json
            with open(os.path.join(save_dir, 'evaluation_report.json'), 'w') as f:
                json.dump(report, f, indent=2)
        
        return report


def print_metrics(metrics: Dict):
    """طباعة المقاييس بشكل مُنسّق"""
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    print("\n📊 Performance Metrics:")
    print(f"  Accuracy:    {metrics.get('accuracy', 0)*100:.2f}%")
    print(f"  Precision:   {metrics.get('precision_macro', 0)*100:.2f}%")
    print(f"  Recall:      {metrics.get('recall_macro', 0)*100:.2f}%")
    print(f"  F1-Score:    {metrics.get('f1_macro', 0)*100:.2f}%")
    print(f"  ROC-AUC:     {metrics.get('roc_auc', 0)*100:.2f}%")
    
    print("\n👨 Male Metrics:")
    print(f"  Precision:   {metrics.get('precision_male', 0)*100:.2f}%")
    print(f"  Recall:      {metrics.get('recall_male', 0)*100:.2f}%")
    print(f"  F1-Score:    {metrics.get('f1_male', 0)*100:.2f}%")
    
    print("\n👩 Female Metrics:")
    print(f"  Precision:   {metrics.get('precision_female', 0)*100:.2f}%")
    print(f"  Recall:      {metrics.get('recall_female', 0)*100:.2f}%")
    print(f"  F1-Score:    {metrics.get('f1_female', 0)*100:.2f}%")
    
    print("\n" + "="*50)


if __name__ == "__main__":
    # اختبار
    print("Evaluation module loaded successfully!")
