"""
محمّل البيانات من ملفات Excel الحقيقية
Data Loader for Real Excel Files
"""

import pandas as pd
import os
from typing import List, Optional


def load_real_dataset(data_dir: str = "src/data/final_names_dataset") -> pd.DataFrame:
    """
    تحميل وتنظيف البيانات من ملفات Excel
    
    Args:
        data_dir: مسار مجلد البيانات
    
    Returns:
        DataFrame نظيف مع الأسماء والجنس واللغة
    """
    all_data = []
    
    files_config = [
        ("male_arabic.xlsx", "male", "arabic"),
        ("female_arabic.xlsx", "female", "arabic"),
        ("male_english.xlsx", "male", "english"),
        ("female_english.xlsx", "female", "english"),
    ]
    
    for filename, gender, language in files_config:
        filepath = os.path.join(data_dir, filename)
        
        if os.path.exists(filepath):
            print(f"📂 Loading {filename}...")
            df = pd.read_excel(filepath)
            
            # البحث عن عمود الاسم
            name_col = None
            for col in df.columns:
                if 'name' in col.lower() or col == df.columns[0]:
                    name_col = col
                    break
            
            if name_col is None:
                name_col = df.columns[0]
            
            # استخراج الأسماء
            names = df[name_col].dropna().astype(str).tolist()
            
            # تنظيف الأسماء
            cleaned_names = []
            for name in names:
                name = name.strip()
                # تجاهل الأسماء غير الصالحة
                if (len(name) < 2 or 
                    name == '-' or 
                    name.startswith('-') or
                    name == 'nan' or
                    name == 'NaN' or
                    not any(c.isalpha() for c in name)):
                    continue
                # إزالة النقاط من البداية
                name = name.lstrip('.')
                if len(name) >= 2:
                    cleaned_names.append(name)
            
            print(f"   ✅ Found {len(cleaned_names)} valid names")
            
            for name in cleaned_names:
                all_data.append({
                    'name': name,
                    'gender': gender,
                    'language': language
                })
        else:
            print(f"   ⚠️ File not found: {filepath}")
    
    df = pd.DataFrame(all_data)
    
    # إزالة التكرارات
    df = df.drop_duplicates(subset=['name'])
    
    # خلط البيانات
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\n📊 Total Dataset Statistics:")
    print(f"   Total names: {len(df):,}")
    print(f"   Gender distribution: {df['gender'].value_counts().to_dict()}")
    print(f"   Language distribution: {df['language'].value_counts().to_dict()}")
    
    return df


if __name__ == "__main__":
    df = load_real_dataset()
    print("\n📋 Sample data:")
    print(df.head(20))
