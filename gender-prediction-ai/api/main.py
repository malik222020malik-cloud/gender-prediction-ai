"""
FastAPI Server للتنبؤ بالجنس
FastAPI Server for Gender Prediction
"""

import os
import sys
from pathlib import Path

# إضافة المسار الجذري للمشروع
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn.functional as F
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
import pandas as pd
import json
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
import uuid

from src.data.data_loader import NameVocabulary
from src.models.lstm_model import GenderLSTM
from src.models.transformer_model import GenderTransformer


# ============================================================
# Pydantic Models
# ============================================================

class PredictionRequest(BaseModel):
    """طلب تنبؤ لاسم واحد"""
    name: str = Field(..., min_length=1, max_length=100, description="الاسم للتنبؤ")


class BatchPredictionRequest(BaseModel):
    """طلب تنبؤ لقائمة أسماء"""
    names: List[str] = Field(..., min_items=1, max_items=1000, description="قائمة الأسماء")


class PredictionResponse(BaseModel):
    """استجابة التنبؤ"""
    name: str
    gender: str
    gender_ar: str
    confidence: float
    probabilities: dict


class BatchPredictionResponse(BaseModel):
    """استجابة تنبؤ الدفعة"""
    predictions: List[PredictionResponse]
    total: int
    processing_time_ms: float


class HealthResponse(BaseModel):
    """استجابة فحص الصحة"""
    status: str
    device: str
    model_loaded: bool
    vocab_size: int


class JobStatus(BaseModel):
    """حالة المهمة"""
    job_id: str
    status: str
    progress: float
    result_file: Optional[str] = None
    error: Optional[str] = None


# ============================================================
# Model Manager
# ============================================================

class ModelManager:
    """إدارة النموذج"""
    
    def __init__(self):
        self.model = None
        self.vocab = None
        self.device = None
        self.max_length = 30
        self.idx2gender = {0: 'male', 1: 'female'}
        self.gender2arabic = {'male': 'ذكر', 'female': 'أنثى'}
        self.jobs = {}
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    def load_model(
        self,
        model_path: str = "./models/saved/best_model.pth",
        vocab_path: str = "./models/saved/vocab.json",
        model_type: str = "lstm"
    ):
        """تحميل النموذج"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # تحميل المفردات
        self.vocab = NameVocabulary.load(vocab_path)
        vocab_size = len(self.vocab)
        
        # تحميل النموذج
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if model_type == 'lstm':
            self.model = GenderLSTM(
                vocab_size=vocab_size,
                embedding_dim=128,
                hidden_dim=256,
                num_layers=2,
                dropout=0.0,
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
        
        print(f"✅ Model loaded on {self.device}")
        return True
    
    @torch.no_grad()
    def predict_single(self, name: str) -> dict:
        """التنبؤ بجنس اسم واحد"""
        encoded = self.vocab.encode(name.strip(), self.max_length)
        x = torch.tensor([encoded], dtype=torch.long).to(self.device)
        
        logits, _ = self.model(x)
        probs = F.softmax(logits, dim=1)
        
        pred_idx = probs.argmax().item()
        confidence = probs.max().item()
        gender = self.idx2gender[pred_idx]
        
        return {
            'name': name,
            'gender': gender,
            'gender_ar': self.gender2arabic[gender],
            'confidence': round(confidence * 100, 2),
            'probabilities': {
                'male': round(probs[0, 0].item() * 100, 2),
                'female': round(probs[0, 1].item() * 100, 2)
            }
        }
    
    @torch.no_grad()
    def predict_batch(self, names: List[str], batch_size: int = 256) -> List[dict]:
        """التنبؤ بجنس قائمة أسماء"""
        results = []
        
        for i in range(0, len(names), batch_size):
            batch_names = names[i:i+batch_size]
            encoded = [self.vocab.encode(n.strip(), self.max_length) for n in batch_names]
            x = torch.tensor(encoded, dtype=torch.long).to(self.device)
            
            logits, _ = self.model(x)
            probs = F.softmax(logits, dim=1)
            
            for j, name in enumerate(batch_names):
                pred_idx = probs[j].argmax().item()
                confidence = probs[j].max().item()
                gender = self.idx2gender[pred_idx]
                
                results.append({
                    'name': name,
                    'gender': gender,
                    'gender_ar': self.gender2arabic[gender],
                    'confidence': round(confidence * 100, 2),
                    'probabilities': {
                        'male': round(probs[j, 0].item() * 100, 2),
                        'female': round(probs[j, 1].item() * 100, 2)
                    }
                })
        
        return results


# ============================================================
# FastAPI App
# ============================================================

app = FastAPI(
    title="🎯 Gender Prediction API",
    description="""
    API للتنبؤ بجنس الأسماء باستخدام الذكاء الاصطناعي
    
    ## الميزات
    - التنبؤ بجنس اسم واحد
    - التنبؤ بجنس قائمة أسماء (حتى 1000)
    - معالجة ملفات CSV الكبيرة في الخلفية
    - دعم اللغة العربية والإنجليزية
    
    ## الاستخدام
    1. استخدم `/predict` لتنبؤ اسم واحد
    2. استخدم `/predict/batch` لتنبؤ قائمة أسماء
    3. استخدم `/predict/file` لمعالجة ملف CSV
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model Manager
model_manager = ModelManager()


# ============================================================
# Events
# ============================================================

@app.on_event("startup")
async def startup_event():
    """تحميل النموذج عند البدء"""
    model_path = os.environ.get("MODEL_PATH", "./models/saved/best_model.pth")
    vocab_path = os.environ.get("VOCAB_PATH", "./models/saved/vocab.json")
    
    try:
        model_manager.load_model(model_path, vocab_path)
    except Exception as e:
        print(f"⚠️ Could not load model: {e}")
        print("   API will start, but predictions won't work until model is loaded.")


# ============================================================
# Endpoints
# ============================================================

@app.get("/", response_model=dict)
async def root():
    """الصفحة الرئيسية"""
    return {
        "message": "🎯 Gender Prediction API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """فحص صحة الخدمة"""
    return HealthResponse(
        status="healthy" if model_manager.model is not None else "model_not_loaded",
        device=str(model_manager.device) if model_manager.device else "unknown",
        model_loaded=model_manager.model is not None,
        vocab_size=len(model_manager.vocab) if model_manager.vocab else 0
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_gender(request: PredictionRequest):
    """
    التنبؤ بجنس اسم واحد
    
    - **name**: الاسم للتنبؤ
    """
    if model_manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        result = model_manager.predict_single(request.name)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    التنبؤ بجنس قائمة أسماء (حتى 1000)
    
    - **names**: قائمة الأسماء
    """
    if model_manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        start_time = time.time()
        results = model_manager.predict_batch(request.names)
        processing_time = (time.time() - start_time) * 1000
        
        return BatchPredictionResponse(
            predictions=[PredictionResponse(**r) for r in results],
            total=len(results),
            processing_time_ms=round(processing_time, 2)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/file")
async def predict_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    name_column: str = "name"
):
    """
    معالجة ملف CSV في الخلفية
    
    - **file**: ملف CSV
    - **name_column**: اسم عمود الأسماء (افتراضي: name)
    
    Returns:
        job_id للتتبع
    """
    if model_manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    # إنشاء معرف المهمة
    job_id = str(uuid.uuid4())
    
    # قراءة الملف
    content = await file.read()
    
    # إضافة المهمة للمعالجة في الخلفية
    background_tasks.add_task(
        process_file_job,
        job_id,
        content,
        name_column
    )
    
    model_manager.jobs[job_id] = {
        'status': 'processing',
        'progress': 0.0,
        'result_file': None,
        'error': None
    }
    
    return {"job_id": job_id, "message": "File processing started"}


async def process_file_job(job_id: str, content: bytes, name_column: str):
    """معالجة الملف في الخلفية"""
    try:
        import io
        df = pd.read_csv(io.BytesIO(content))
        
        if name_column not in df.columns:
            model_manager.jobs[job_id]['status'] = 'failed'
            model_manager.jobs[job_id]['error'] = f"Column '{name_column}' not found"
            return
        
        names = df[name_column].tolist()
        total = len(names)
        results = []
        batch_size = 256
        
        for i in range(0, total, batch_size):
            batch = names[i:i+batch_size]
            batch_results = model_manager.predict_batch(batch)
            results.extend(batch_results)
            model_manager.jobs[job_id]['progress'] = min((i + batch_size) / total, 1.0)
        
        # إضافة النتائج
        df['predicted_gender'] = [r['gender'] for r in results]
        df['predicted_gender_ar'] = [r['gender_ar'] for r in results]
        df['confidence'] = [r['confidence'] for r in results]
        
        # حفظ الملف
        result_path = f"./results/{job_id}.csv"
        os.makedirs("./results", exist_ok=True)
        df.to_csv(result_path, index=False)
        
        model_manager.jobs[job_id]['status'] = 'completed'
        model_manager.jobs[job_id]['result_file'] = result_path
        model_manager.jobs[job_id]['progress'] = 1.0
        
    except Exception as e:
        model_manager.jobs[job_id]['status'] = 'failed'
        model_manager.jobs[job_id]['error'] = str(e)


@app.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """الحصول على حالة المهمة"""
    if job_id not in model_manager.jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = model_manager.jobs[job_id]
    return JobStatus(
        job_id=job_id,
        status=job['status'],
        progress=job['progress'],
        result_file=job.get('result_file'),
        error=job.get('error')
    )


@app.get("/jobs/{job_id}/download")
async def download_result(job_id: str):
    """تحميل نتائج المهمة"""
    if job_id not in model_manager.jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = model_manager.jobs[job_id]
    if job['status'] != 'completed':
        raise HTTPException(status_code=400, detail="Job not completed")
    
    return FileResponse(
        job['result_file'],
        media_type='text/csv',
        filename=f"predictions_{job_id}.csv"
    )


# ============================================================
# Run Server
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
