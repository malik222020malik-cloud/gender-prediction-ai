"""
مولّد البيانات للأسماء العربية والإنجليزية
Data Generator for Arabic and English Names
"""

import random
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from collections import Counter


class NameDataGenerator:
    """
    مولّد بيانات ذكي للأسماء مع دعم اللغة العربية والإنجليزية
    Smart data generator for Arabic and English names
    """
    
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        
        # ==============================================
        # Arabic Names Database (أسماء عربية)
        # ==============================================
        
        # أسماء ذكور عربية شائعة
        self.arabic_male_names = [
            # أسماء تقليدية
            "محمد", "أحمد", "علي", "عمر", "خالد", "يوسف", "إبراهيم", "عبدالله",
            "سعد", "فهد","جهان","ناصر", "سلطان", "عبدالرحمن", "سالم", "حمد", "راشد",
            "مساعد", "تركي", "بندر", "فيصل", "سعود", "عادل", "ماجد", "وليد",
            "طارق", "حسن", "حسين", "جاسم", "بدر", "نايف", "منصور", "زياد",
            "أنس", "أيمن", "باسم", "بلال", "جمال", "حمزة", "رامي", "سامي",
            "صالح", "عامر", "عمار", "فارس", "كريم", "ليث", "مازن", "معاذ",
            "نواف", "هاني", "ياسر", "يزيد", "زيد", "آدم", "إياد", "أسامة",
            "تامر", "جابر", "حاتم", "رائد", "سيف", "شادي", "عبدالعزيز", "غسان",
            "مالك", "مروان", "مصطفى", "نادر", "هشام", "وائل", "عبدالملك", "عوض",
            # أسماء إضافية
            "رضا", "صادق", "عماد", "قاسم", "محمود", "مختار", "نبيل", "هادي",
            "وسام", "ياسين", "يحيى", "إلياس", "أمجد", "أشرف", "توفيق", "ثامر",
            "جلال", "داوود", "ذياب", "رشيد", "زكريا", "سراج", "شريف", "ضياء",
        ]
        
        # أسماء إناث عربية شائعة
        self.arabic_female_names = [
            # أسماء تقليدية
            "فاطمة", "عائشة", "مريم", "خديجة", "زينب", "نورة", "سارة", "هند",
            "ليلى", "ريم", "دانة", "لمى", "هيا", "منى", "رنا", "دلال","رضا",
            "أمل", "نورا", "لينا", "رهام", "شهد", "جنى", "رغد", "لجين",
            "وعد", "غادة", "هناء", "سلمى", "رباب", "سحر", "نجلاء", "أسماء",
            "بثينة", "تهاني", "جميلة", "حنان", "خلود", "رانيا", "زهرة", "سمية",
            "شيماء", "صفاء", "عبير", "فردوس", "كوثر", "لبنى", "مها", "ناديا",
            "نجوى", "هالة", "وفاء", "يسرى", "آلاء", "إيمان", "أماني", "بسمة",
            "تسنيم", "جواهر", "حصة", "رقية", "سلوى", "عفاف", "فداء", "لطيفة",
            "ملاك", "نداء", "هبة", "ولاء", "ياسمين", "أروى", "بشرى", "تغريد",
            # أسماء إضافية
            "جهان", "حور", "درة", "روان", "سديم", "شذى", "طيف", "عهود",
            "فجر", "قمر", "لمار", "ميساء", "نسرين", "هديل", "وردة", "يمنى",
        ]
        
        # ==============================================
        # English Names Database
        # ==============================================
        
        self.english_male_names = [
            "James", "John", "Robert", "Michael", "William", "David", "Richard", "Joseph",
            "Thomas", "Christopher", "Charles", "Daniel", "Matthew", "Anthony", "Mark", "Donald",
            "Steven", "Paul", "Andrew", "Joshua", "Kenneth", "Kevin", "Brian", "George",
            "Timothy", "Ronald", "Edward", "Jason", "Jeffrey", "Ryan", "Jacob", "Gary",
            "Nicholas", "Eric", "Jonathan", "Stephen", "Larry", "Justin", "Scott", "Brandon",
            "Benjamin", "Samuel", "Raymond", "Gregory", "Frank", "Alexander", "Patrick", "Jack",
            "Dennis", "Jerry", "Tyler", "Aaron", "Jose", "Adam", "Nathan", "Henry",
            "Douglas", "Zachary", "Peter", "Kyle", "Noah", "Ethan", "Jeremy", "Walter",
            "Christian", "Keith", "Roger", "Terry", "Austin", "Sean", "Gerald", "Carl",
            "Dylan", "Harold", "Jordan", "Jesse", "Bryan", "Lawrence", "Arthur", "Gabriel",
            "Bruce", "Logan", "Albert", "Willie", "Alan", "Eugene", "Russell", "Vincent",
            "Philip", "Bobby", "Johnny", "Bradley", "Liam", "Mason", "Oliver", "Lucas",
        ]
        
        self.english_female_names = [
            "Mary", "Patricia", "Jennifer", "Linda", "Barbara", "Elizabeth", "Susan", "Jessica",
            "Sarah", "Karen", "Lisa", "Nancy", "Betty", "Margaret", "Sandra", "Ashley",
            "Kimberly", "Emily", "Donna", "Michelle", "Dorothy", "Carol", "Amanda", "Melissa",
            "Deborah", "Stephanie", "Rebecca", "Sharon", "Laura", "Cynthia", "Kathleen", "Amy",
            "Angela", "Shirley", "Anna", "Brenda", "Pamela", "Emma", "Nicole", "Helen",
            "Samantha", "Katherine", "Christine", "Debra", "Rachel", "Carolyn", "Janet", "Catherine",
            "Maria", "Heather", "Diane", "Ruth", "Julie", "Olivia", "Joyce", "Virginia",
            "Victoria", "Kelly", "Lauren", "Christina", "Joan", "Evelyn", "Judith", "Megan",
            "Andrea", "Cheryl", "Hannah", "Jacqueline", "Martha", "Gloria", "Teresa", "Ann",
            "Sara", "Madison", "Frances", "Kathryn", "Janice", "Jean", "Abigail", "Alice",
            "Judy", "Sophia", "Grace", "Denise", "Amber", "Doris", "Marilyn", "Danielle",
            "Beverly", "Isabella", "Theresa", "Diana", "Natalie", "Brittany", "Charlotte", "Marie",
        ]
        
        # ==============================================
        # Name Patterns for Generation
        # ==============================================
        
        # أنماط نهايات الأسماء العربية
        self.arabic_male_endings = ["د", "م", "ر", "ن", "س", "ل", "ي", "و", "ف", "ح", "ز", "ب"]
        self.arabic_female_endings = ["ة", "ى", "اء", "ا", "ين", "ان"]
        
        # English name ending patterns
        self.english_male_endings = ["n", "d", "s", "k", "r", "l", "y", "er", "on", "an"]
        self.english_female_endings = ["a", "e", "y", "ie", "ine", "elle", "lyn", "ey", "ah"]
    
    def generate_arabic_names(self, count: int, gender: Optional[str] = None) -> pd.DataFrame:
        """
        توليد أسماء عربية
        
        Args:
            count: عدد الأسماء المطلوبة
            gender: 'male', 'female', أو None لكلا الجنسين
        
        Returns:
            DataFrame مع الأسماء والجنس
        """
        names = []
        genders = []
        
        if gender == 'male':
            for _ in range(count):
                name = random.choice(self.arabic_male_names)
                names.append(name)
                genders.append('male')
        elif gender == 'female':
            for _ in range(count):
                name = random.choice(self.arabic_female_names)
                names.append(name)
                genders.append('female')
        else:
            male_count = count // 2
            female_count = count - male_count
            
            for _ in range(male_count):
                names.append(random.choice(self.arabic_male_names))
                genders.append('male')
            
            for _ in range(female_count):
                names.append(random.choice(self.arabic_female_names))
                genders.append('female')
        
        df = pd.DataFrame({'name': names, 'gender': genders, 'language': 'arabic'})
        return df.sample(frac=1).reset_index(drop=True)  # Shuffle
    
    def generate_english_names(self, count: int, gender: Optional[str] = None) -> pd.DataFrame:
        """
        Generate English names
        
        Args:
            count: Number of names to generate
            gender: 'male', 'female', or None for both
        
        Returns:
            DataFrame with names and gender
        """
        names = []
        genders = []
        
        if gender == 'male':
            for _ in range(count):
                name = random.choice(self.english_male_names)
                names.append(name)
                genders.append('male')
        elif gender == 'female':
            for _ in range(count):
                name = random.choice(self.english_female_names)
                names.append(name)
                genders.append('female')
        else:
            male_count = count // 2
            female_count = count - male_count
            
            for _ in range(male_count):
                names.append(random.choice(self.english_male_names))
                genders.append('male')
            
            for _ in range(female_count):
                names.append(random.choice(self.english_female_names))
                genders.append('female')
        
        df = pd.DataFrame({'name': names, 'gender': genders, 'language': 'english'})
        return df.sample(frac=1).reset_index(drop=True)
    
    def augment_names(self, df: pd.DataFrame, noise_ratio: float = 0.1) -> pd.DataFrame:
        """
        تعزيز البيانات بإضافة تنويعات
        
        Args:
            df: DataFrame الأصلي
            noise_ratio: نسبة البيانات المُعزّزة
        
        Returns:
            DataFrame مُعزّز
        """
        augmented = []
        num_augment = int(len(df) * noise_ratio)
        
        for _ in range(num_augment):
            row = df.sample(1).iloc[0]
            name = row['name']
            
            # تطبيق تنويعات مختلفة
            if random.random() < 0.3:
                # إضافة تشكيلات عشوائية للأسماء العربية
                if row['language'] == 'arabic':
                    diacritics = ['َ', 'ُ', 'ِ', 'ّ', 'ْ']
                    pos = random.randint(0, len(name) - 1)
                    name = name[:pos] + random.choice(diacritics) + name[pos:]
            
            if random.random() < 0.2:
                # تغيير الحالة للأسماء الإنجليزية
                if row['language'] == 'english':
                    if random.random() < 0.5:
                        name = name.lower()
                    else:
                        name = name.upper()
            
            augmented.append({
                'name': name,
                'gender': row['gender'],
                'language': row['language']
            })
        
        augmented_df = pd.DataFrame(augmented)
        return pd.concat([df, augmented_df], ignore_index=True)
    
    def generate_synthetic_names(self, count: int, language: str = 'arabic') -> pd.DataFrame:
        """
        توليد أسماء اصطناعية باستخدام Markov Chain
        
        Args:
            count: عدد الأسماء
            language: اللغة المستهدفة
        
        Returns:
            DataFrame مع أسماء اصطناعية
        """
        if language == 'arabic':
            male_names = self.arabic_male_names
            female_names = self.arabic_female_names
        else:
            male_names = self.english_male_names
            female_names = self.english_female_names
        
        def build_markov_chain(names: List[str], order: int = 2) -> dict:
            """بناء سلسلة ماركوف من الأسماء"""
            chain = {}
            for name in names:
                name = '^' * order + name + '$'
                for i in range(len(name) - order):
                    key = name[i:i+order]
                    value = name[i+order]
                    if key not in chain:
                        chain[key] = []
                    chain[key].append(value)
            return chain
        
        def generate_name(chain: dict, order: int = 2, max_len: int = 15) -> str:
            """توليد اسم باستخدام سلسلة ماركوف"""
            name = '^' * order
            while True:
                key = name[-order:]
                if key not in chain:
                    break
                next_char = random.choice(chain[key])
                if next_char == '$' or len(name) - order >= max_len:
                    break
                name += next_char
            return name[order:]
        
        # بناء سلاسل ماركوف
        male_chain = build_markov_chain(male_names)
        female_chain = build_markov_chain(female_names)
        
        names = []
        genders = []
        
        male_count = count // 2
        female_count = count - male_count
        
        for _ in range(male_count):
            name = generate_name(male_chain)
            if len(name) >= 2:
                names.append(name)
                genders.append('male')
        
        for _ in range(female_count):
            name = generate_name(female_chain)
            if len(name) >= 2:
                names.append(name)
                genders.append('female')
        
        return pd.DataFrame({
            'name': names,
            'gender': genders,
            'language': language
        })
    
    def generate_full_dataset(
        self,
        total_count: int = 100000,
        languages: List[str] = ['arabic', 'english'],
        include_synthetic: bool = True,
        augment: bool = True,
        noise_ratio: float = 0.1
    ) -> pd.DataFrame:
        """
        توليد مجموعة بيانات كاملة
        
        Args:
            total_count: العدد الإجمالي للأسماء
            languages: اللغات المدعومة
            include_synthetic: تضمين أسماء اصطناعية
            augment: تطبيق تعزيز البيانات
            noise_ratio: نسبة التعزيز
        
        Returns:
            DataFrame كامل ومتوازن
        """
        dfs = []
        count_per_language = total_count // len(languages)
        
        for lang in languages:
            if lang == 'arabic':
                df = self.generate_arabic_names(count_per_language)
            else:
                df = self.generate_english_names(count_per_language)
            
            dfs.append(df)
            
            # إضافة أسماء اصطناعية
            if include_synthetic:
                synthetic_count = count_per_language // 5
                synthetic_df = self.generate_synthetic_names(synthetic_count, lang)
                dfs.append(synthetic_df)
        
        full_df = pd.concat(dfs, ignore_index=True)
        
        # تعزيز البيانات
        if augment:
            full_df = self.augment_names(full_df, noise_ratio)
        
        # موازنة الفئات
        full_df = self.balance_dataset(full_df)
        
        return full_df.sample(frac=1).reset_index(drop=True)
    
    def balance_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        موازنة توزيع الفئات
        
        Args:
            df: DataFrame غير متوازن
        
        Returns:
            DataFrame متوازن
        """
        gender_counts = df['gender'].value_counts()
        min_count = gender_counts.min()
        
        balanced_dfs = []
        for gender in df['gender'].unique():
            gender_df = df[df['gender'] == gender]
            if len(gender_df) > min_count:
                gender_df = gender_df.sample(min_count)
            balanced_dfs.append(gender_df)
        
        return pd.concat(balanced_dfs, ignore_index=True)
    
    def get_statistics(self, df: pd.DataFrame) -> dict:
        """
        الحصول على إحصائيات البيانات
        
        Args:
            df: DataFrame للتحليل
        
        Returns:
            قاموس الإحصائيات
        """
        stats = {
            'total_samples': len(df),
            'gender_distribution': df['gender'].value_counts().to_dict(),
            'language_distribution': df['language'].value_counts().to_dict(),
            'avg_name_length': df['name'].str.len().mean(),
            'min_name_length': df['name'].str.len().min(),
            'max_name_length': df['name'].str.len().max(),
        }
        
        # توزيع الطول حسب الجنس
        stats['length_by_gender'] = df.groupby('gender')['name'].apply(
            lambda x: x.str.len().mean()
        ).to_dict()
        
        return stats


if __name__ == "__main__":
    # اختبار المولّد
    generator = NameDataGenerator(seed=42)
    
    # توليد مجموعة بيانات صغيرة للاختبار
    df = generator.generate_full_dataset(total_count=1000)
    
    print("=== إحصائيات البيانات ===")
    stats = generator.get_statistics(df)
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print("\n=== عينة من البيانات ===")
    print(df.head(20))
