from google import genai
from google.genai import types
from PIL import Image
import os
from dotenv import load_dotenv

# .env faylından API açarını yüklə
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY ətraf mühit dəyişəni (.env faylında) təyin edilməyib.")

def extract_text_from_image(image_path):
    """
    Gemini API-dan istifadə edərək şəkil üzərindəki əl yazısı mətnini çıxarır.
    """
    try:
        # Gemini Client-i API açarı ilə başlatırıq
        client = genai.Client(api_key=API_KEY)
        
        # Şəkli yüklə
        img = Image.open(image_path)
        
        # İstifadəçi sorğusu: Əl yazısı mətnini çıxarmaq
        prompt = (
            "Sənəddəki bütün əl yazısı mətnini tam və dəqiq şəkildə transkripsiya et. "
            "Azərbaycan dilindədir. Heç bir əlavə şərh və ya izahat vermə, yalnız mətni qaytar."
        )

        # Gemini API çağırışı (Multimodal)
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[prompt, img]
        )
        
        return response.text.strip()
    
    except Exception as e:
        # Xəta olduqda xəta mesajını Streamlit-ə qaytarmaq üçün
        return f"Şəkil emalı zamanı xəta baş verdi: {e}"