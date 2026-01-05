/**
 * Gender Prediction - Frontend Application
 * تطبيق واجهة التنبؤ بالجنس
 */

// ============================================
// Configuration
// ============================================

const API_BASE_URL = 'http://localhost:8000';

// ============================================
// Language System
// ============================================

let currentLang = localStorage.getItem('lang') || 'ar';

function toggleLanguage() {
    currentLang = currentLang === 'ar' ? 'en' : 'ar';
    applyLanguage();
    localStorage.setItem('lang', currentLang);
}

function applyLanguage() {
    const html = document.documentElement;

    // Update direction
    html.dir = currentLang === 'ar' ? 'rtl' : 'ltr';
    html.lang = currentLang;

    // Update toggle button text
    const langText = document.querySelector('.lang-text');
    if (langText) {
        langText.textContent = currentLang === 'ar' ? 'EN' : 'عربي';
    }

    // Update all translatable elements
    document.querySelectorAll('[data-ar][data-en]').forEach(el => {
        el.textContent = el.getAttribute(`data-${currentLang}`);
    });

    // Update placeholders
    document.querySelectorAll('[data-placeholder-ar][data-placeholder-en]').forEach(el => {
        el.placeholder = el.getAttribute(`data-placeholder-${currentLang}`);
    });
}

// ============================================
// Theme System
// ============================================

let isDarkTheme = localStorage.getItem('theme') !== 'light';

function toggleTheme() {
    isDarkTheme = !isDarkTheme;
    applyTheme();
    localStorage.setItem('theme', isDarkTheme ? 'dark' : 'light');
}

function applyTheme() {
    const html = document.documentElement;
    const themeIcon = document.querySelector('.theme-icon');

    if (isDarkTheme) {
        html.classList.remove('light-theme');
        if (themeIcon) themeIcon.textContent = '☀️';
    } else {
        html.classList.add('light-theme');
        if (themeIcon) themeIcon.textContent = '🌙';
    }
}
// ============================================
// DOM Elements
// ============================================

const elements = {
    // Language & Theme
    langToggle: document.getElementById('langToggle'),
    themeToggle: document.getElementById('themeToggle'),

    // Single prediction
    nameInput: document.getElementById('nameInput'),
    predictBtn: document.getElementById('predictBtn'),
    resultSection: document.getElementById('resultSection'),
    resultCard: document.getElementById('resultCard'),
    resultIcon: document.getElementById('resultIcon'),
    resultName: document.getElementById('resultName'),
    resultGender: document.getElementById('resultGender'),
    confidenceValue: document.getElementById('confidenceValue'),
    confidenceFill: document.getElementById('confidenceFill'),
    maleProb: document.getElementById('maleProb'),
    femaleProb: document.getElementById('femaleProb'),
    maleProbValue: document.getElementById('maleProbValue'),
    femaleProbValue: document.getElementById('femaleProbValue'),

    // Batch prediction
    batchInput: document.getElementById('batchInput'),
    batchPredictBtn: document.getElementById('batchPredictBtn'),
    batchResultSection: document.getElementById('batchResultSection'),
    totalCount: document.getElementById('totalCount'),
    maleCount: document.getElementById('maleCount'),
    femaleCount: document.getElementById('femaleCount'),
    processingTime: document.getElementById('processingTime'),
    batchTableBody: document.getElementById('batchTableBody'),
    downloadBtn: document.getElementById('downloadBtn'),

    // File upload
    dropZone: document.getElementById('dropZone'),
    fileInput: document.getElementById('fileInput'),
    fileProgress: document.getElementById('fileProgress'),
    fileName: document.getElementById('fileName'),
    progressPercent: document.getElementById('progressPercent'),
    progressFill: document.getElementById('progressFill'),
    progressStatus: document.getElementById('progressStatus'),

    // Loading
    loadingOverlay: document.getElementById('loadingOverlay')
};

// Store batch results for download
let batchResults = [];

// ============================================
// API Functions
// ============================================

async function predictSingle(name) {
    const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name })
    });

    if (!response.ok) throw new Error('فشل في التنبؤ');
    return response.json();
}

async function predictBatch(names) {
    const response = await fetch(`${API_BASE_URL}/predict/batch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ names })
    });

    if (!response.ok) throw new Error('فشل في التنبؤ');
    return response.json();
}

async function uploadFile(file, nameColumn = 'name') {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${API_BASE_URL}/predict/file?name_column=${nameColumn}`, {
        method: 'POST',
        body: formData
    });

    if (!response.ok) throw new Error('فشل في رفع الملف');
    return response.json();
}

async function checkJobStatus(jobId) {
    const response = await fetch(`${API_BASE_URL}/jobs/${jobId}`);
    if (!response.ok) throw new Error('فشل في التحقق من حالة المهمة');
    return response.json();
}

// ============================================
// UI Functions
// ============================================

function showLoading() {
    elements.loadingOverlay.classList.remove('hidden');
}

function hideLoading() {
    elements.loadingOverlay.classList.add('hidden');
}

function displaySingleResult(result) {
    elements.resultSection.classList.remove('hidden');

    // Update card styling
    elements.resultCard.className = `result-card ${result.gender}`;

    // Update icon
    elements.resultIcon.textContent = result.gender === 'male' ? '👨' : '👩';

    // Update text
    elements.resultName.textContent = result.name;
    const genderText = currentLang === 'ar'
        ? `${result.gender_ar} (${result.gender})`
        : `${result.gender} (${result.gender_ar})`;
    elements.resultGender.textContent = genderText;

    // Update confidence
    elements.confidenceValue.textContent = `${result.confidence}%`;
    elements.confidenceFill.style.width = `${result.confidence}%`;

    // Update probabilities
    const maleProb = result.probabilities.male;
    const femaleProb = result.probabilities.female;

    elements.maleProb.style.width = `${maleProb}%`;
    elements.femaleProb.style.width = `${femaleProb}%`;
    elements.maleProbValue.textContent = `${maleProb}%`;
    elements.femaleProbValue.textContent = `${femaleProb}%`;

    // Animate
    elements.resultSection.style.animation = 'none';
    elements.resultSection.offsetHeight;
    elements.resultSection.style.animation = 'fadeIn 0.5s ease';
}

function displayBatchResults(data) {
    batchResults = data.predictions;

    elements.batchResultSection.classList.remove('hidden');

    // Update stats
    const maleCount = data.predictions.filter(p => p.gender === 'male').length;
    const femaleCount = data.predictions.filter(p => p.gender === 'female').length;

    elements.totalCount.textContent = data.total;
    elements.maleCount.textContent = maleCount;
    elements.femaleCount.textContent = femaleCount;
    elements.processingTime.textContent = Math.round(data.processing_time_ms);

    // Update table
    elements.batchTableBody.innerHTML = '';

    data.predictions.forEach((result, index) => {
        const row = document.createElement('tr');
        const genderDisplay = currentLang === 'ar' ? result.gender_ar : result.gender;
        const icon = result.gender === 'male' ? '👨' : '👩';
        row.innerHTML = `
            <td>${index + 1}</td>
            <td>${result.name}</td>
            <td class="gender-${result.gender}">${icon} ${genderDisplay}</td>
            <td>${result.confidence}%</td>
        `;
        elements.batchTableBody.appendChild(row);
    });

    // Animate
    elements.batchResultSection.style.animation = 'none';
    elements.batchResultSection.offsetHeight;
    elements.batchResultSection.style.animation = 'fadeIn 0.5s ease';
}

function downloadCSV() {
    if (batchResults.length === 0) return;

    const headers = currentLang === 'ar'
        ? ['الاسم', 'الجنس', 'الجنس (عربي)', 'الثقة']
        : ['Name', 'Gender', 'Gender (Arabic)', 'Confidence'];
    const rows = batchResults.map(r => [r.name, r.gender, r.gender_ar, r.confidence]);

    const csvContent = [
        headers.join(','),
        ...rows.map(row => row.join(','))
    ].join('\n');

    // Add BOM for Arabic support
    const bom = '\uFEFF';
    const blob = new Blob([bom + csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);

    const link = document.createElement('a');
    link.href = url;
    link.download = `gender_predictions_${Date.now()}.csv`;
    link.click();

    URL.revokeObjectURL(url);
}

function updateFileProgress(percent, status) {
    elements.progressPercent.textContent = `${Math.round(percent * 100)}%`;
    elements.progressFill.style.width = `${percent * 100}%`;
    elements.progressStatus.textContent = status;
}

// ============================================
// Event Handlers
// ============================================

// Language toggle
if (elements.langToggle) {
    elements.langToggle.addEventListener('click', toggleLanguage);
}

// Theme toggle
if (elements.themeToggle) {
    elements.themeToggle.addEventListener('click', toggleTheme);
}

// Single prediction
elements.predictBtn.addEventListener('click', async () => {
    const name = elements.nameInput.value.trim();
    if (!name) {
        elements.nameInput.focus();
        return;
    }

    try {
        showLoading();
        const result = await predictSingle(name);
        displaySingleResult(result);
    } catch (error) {
        console.error('Prediction error:', error);
        // Try demo mode
        const result = demoPrediction(name);
        displaySingleResult(result);
    } finally {
        hideLoading();
    }
});

// Enter key for single prediction
elements.nameInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        elements.predictBtn.click();
    }
});

// Batch prediction
elements.batchPredictBtn.addEventListener('click', async () => {
    const text = elements.batchInput.value.trim();
    if (!text) {
        elements.batchInput.focus();
        return;
    }

    const names = text.split('\n').map(n => n.trim()).filter(n => n.length > 0);

    if (names.length === 0) {
        alert(currentLang === 'ar' ? 'الرجاء إدخال أسماء صحيحة' : 'Please enter valid names');
        return;
    }

    if (names.length > 1000) {
        alert(currentLang === 'ar'
            ? 'الحد الأقصى 1000 اسم. استخدم رفع الملف للمزيد.'
            : 'Maximum 1000 names. Use file upload for more.');
        return;
    }

    try {
        showLoading();
        const result = await predictBatch(names);
        displayBatchResults(result);
    } catch (error) {
        console.error('Batch prediction error:', error);
        // Demo mode
        const predictions = names.map(demoPrediction);
        displayBatchResults({
            predictions,
            total: predictions.length,
            processing_time_ms: Math.random() * 100 + 50
        });
    } finally {
        hideLoading();
    }
});

// Download CSV
elements.downloadBtn.addEventListener('click', downloadCSV);

// File upload - drag and drop
elements.dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.dropZone.classList.add('dragover');
});

elements.dropZone.addEventListener('dragleave', () => {
    elements.dropZone.classList.remove('dragover');
});

elements.dropZone.addEventListener('drop', async (e) => {
    e.preventDefault();
    elements.dropZone.classList.remove('dragover');

    const file = e.dataTransfer.files[0];
    if (file && file.name.endsWith('.csv')) {
        await handleFileUpload(file);
    } else {
        alert(currentLang === 'ar' ? 'الرجاء رفع ملف CSV فقط' : 'Please upload CSV file only');
    }
});

// File upload - click
elements.fileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (file) {
        await handleFileUpload(file);
    }
});

async function handleFileUpload(file) {
    elements.fileProgress.classList.remove('hidden');
    elements.fileName.textContent = file.name;
    const processingMsg = currentLang === 'ar' ? 'جاري الرفع...' : 'Uploading...';
    updateFileProgress(0, processingMsg);

    try {
        const { job_id } = await uploadFile(file);

        const pollInterval = setInterval(async () => {
            try {
                const status = await checkJobStatus(job_id);

                const statusMsg = currentLang === 'ar'
                    ? (status.status === 'processing' ? 'جاري المعالجة...' :
                        status.status === 'completed' ? 'اكتمل!' : 'فشل')
                    : (status.status === 'processing' ? 'Processing...' :
                        status.status === 'completed' ? 'Completed!' : 'Failed');

                updateFileProgress(status.progress, statusMsg);

                if (status.status === 'completed') {
                    clearInterval(pollInterval);
                    window.location.href = `${API_BASE_URL}/jobs/${job_id}/download`;
                    setTimeout(() => {
                        elements.fileProgress.classList.add('hidden');
                    }, 3000);
                } else if (status.status === 'failed') {
                    clearInterval(pollInterval);
                    alert(`Failed: ${status.error}`);
                    elements.fileProgress.classList.add('hidden');
                }
            } catch (error) {
                clearInterval(pollInterval);
                console.error('Status check error:', error);
            }
        }, 1000);

    } catch (error) {
        console.error('Upload error:', error);
        alert(currentLang === 'ar' ? 'حدث خطأ أثناء رفع الملف' : 'Error uploading file');
        elements.fileProgress.classList.add('hidden');
    }
}

// ============================================
// Demo Mode (when API is not available)
// ============================================

function demoPrediction(name) {
    // Simple heuristic for demo
    const arabicFemaleEndings = ['ة', 'ى', 'اء', 'ا'];
    const englishFemaleEndings = ['a', 'e', 'y', 'ie', 'ine', 'elle'];

    let isFemale = false;

    // Check Arabic
    if (arabicFemaleEndings.some(e => name.endsWith(e))) {
        isFemale = true;
    }

    // Check English
    if (englishFemaleEndings.some(e => name.toLowerCase().endsWith(e))) {
        isFemale = true;
    }

    const confidence = 75 + Math.random() * 20;

    return {
        name: name,
        gender: isFemale ? 'female' : 'male',
        gender_ar: isFemale ? 'أنثى' : 'ذكر',
        confidence: Math.round(confidence * 100) / 100,
        probabilities: {
            male: isFemale ? Math.round((100 - confidence) * 100) / 100 : Math.round(confidence * 100) / 100,
            female: isFemale ? Math.round(confidence * 100) / 100 : Math.round((100 - confidence) * 100) / 100
        }
    };
}

// ============================================
// Initialize
// ============================================

// Apply saved language on load
document.addEventListener('DOMContentLoaded', () => {
    applyLanguage();
    applyTheme();
});
