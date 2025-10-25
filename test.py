import json
import numpy as np
import os
import base64
import requests
import re
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'mo_hinh_best.h5')
JSON_PATH = os.path.join(os.path.dirname(__file__), 'dieu_tri.json')

GEMINI_API_KEY = "AIzaSyDpcoZtAwSf7kXBJB954SD4pje-bv-XgJ0"

GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-exp:generateContent?key={GEMINI_API_KEY}"

print("Dang load model, cho chut...")
mo_hinh = load_model(MODEL_PATH)
print("Load model xong.")

try:
    INPUT_SHAPE = tuple(mo_hinh.input_shape[1:3])
except Exception:
    INPUT_SHAPE = (320, 320)

cac_lop = [
    'benh_bac_la',
    'benh_dom_nau',
    'benh_than_la',
    'binh_thuong',
    'lua_bi_nam',
    'sau_cuon_la',
    'sau_duc_than'
]

with open(JSON_PATH, "r", encoding="utf-8") as f:
    thong_tin_benh = json.load(f)

NGUONG_TIN_CAY = 0.8

def clean_markdown(text):
    text = re.sub(r'\*\*\*(.+?)\*\*\*', r'\1', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n#{1,6}\s+', '\n', text)
    return text

def extract_key_info(text):
    lines = text.split('\n')
    result = []
    
    capture = False
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        line_lower = line.lower()
        
        if any(keyword in line_lower for keyword in ['ten benh', 'loai benh', 'benh:', 'chan doan']):
            capture = True
            line = re.sub(r'^[-*]\s*', '', line)
            result.append(line)
        elif any(keyword in line_lower for keyword in ['dau hieu', 'trieu chung', 'bieu hien', 'dac diem']):
            capture = True
            line = re.sub(r'^[-*]\s*', '', line)
            result.append(line)
        elif any(keyword in line_lower for keyword in ['dieu tri', 'thuoc', 'phong tri', 'xu ly', 'cach chua', 'bien phap']):
            capture = True
            line = re.sub(r'^[-*]\s*', '', line)
            result.append(line)
        elif capture:
            if any(stop in line_lower for stop in ['luu y', 'ket luan', 'tom lai', 'nguyen nhan']):
                capture = False
            else:
                line = re.sub(r'^[-*]\s*', '', line)
                if line and not line.startswith('http'):
                    result.append(line)
    
    return '\n'.join(result)

def kiem_tra_co_phai_lua(duong_dan_anh):
    try:
        if GEMINI_API_KEY == "PASTE_YOUR_API_KEY_HERE" or not GEMINI_API_KEY:
            return {"is_rice": None, "message": "Chua cau hinh API key Gemini"}
        
        with open(duong_dan_anh, "rb") as img_file:
            image_data = base64.b64encode(img_file.read()).decode('utf-8')
        
        prompt = """Hay phan tich anh nay va tra loi NGAN GON:
Day co phai la anh cua cay LUA (rice plant) khong?
Chi tra loi: "CO" hoac "KHONG" o dong dau tien.
Neu KHONG phai lua, cho biet do la cay gi."""

        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_data
                        }
                    }
                ]
            }]
        }
        
        response = requests.post(
            GEMINI_API_URL,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            ai_text = result['candidates'][0]['content']['parts'][0]['text'].strip()
            
            if ai_text.upper().startswith("CO") or "lua" in ai_text.lower() or "rice" in ai_text.lower():
                return {"is_rice": True, "message": ai_text}
            else:
                return {"is_rice": False, "message": ai_text}
        else:
            return {"is_rice": None, "message": f"Loi API: {response.status_code}"}
            
    except Exception as e:
        return {"is_rice": None, "message": f"Loi: {str(e)}"}

def phan_tich_voi_gemini(duong_dan_anh):
    try:
        if GEMINI_API_KEY == "PASTE_YOUR_API_KEY_HERE" or not GEMINI_API_KEY:
            return {
                "success": False,
                "source": "Gemini AI 2.0",
                "text": "Chua cau hinh API key Gemini!\n\nVui long:\n1. Truy cap: https://aistudio.google.com/app/apikey\n2. Tao API key mien phi\n3. Thay vao file botchat.py dong 14",
                "confidence": None
            }
        
        with open(duong_dan_anh, "rb") as img_file:
            image_data = base64.b64encode(img_file.read()).decode('utf-8')
        
        prompt = """Ban la chuyen gia benh hai cay lua voi kinh nghiem 20 nam. Hay phan tich anh cay lua nay mot cach chi tiet, khoa hoc va thuyet phuc.

Vui long tra loi theo dung dinh dang nay:

TEN BENH: [Neu ro ten benh chinh xac bang tieng Viet va tieng Anh (neu biet). Neu cay khoe manh, ghi "Cay khoe manh - Khong phat hien benh hai"]

DAU HIEU BENH:
- [Mo ta cu the va ro rang tung dau hieu nhin thay tren la, than, hay bong lua]
- [Vi du: mau sac thay doi, hinh dang, vi tri bi benh, muc do nghiem trong]
- [Neu cay khoe, ghi: "La xanh tot, khong co dam, khong co vang la bat thuong"]

CHAN DOAN:
[Giai thich ro rang tai sao ban ket luan day la benh nay, dua tren nhung dau hieu nao. Neu khong chac chan, hay neu cac kha nang va ti le % cho moi benh]

CACH DIEU TRI:
Thuoc: [Liet ke 2-3 loai thuoc hieu qua nhat, bao gom ca thanh phan hoa hoc neu co the]
Lieu luong: [Huong dan cu the: bao nhieu gram/lit nuoc, phun bao nhieu lan]
Huong dan: [Chi dan ro rang cach phun, thoi diem phun tot nhat, luu y khi phun]
Phong ngua: [Cac bien phap phong ngua de khong bi lai lan sau]

Luu y: Neu anh khong ro, hay mo, hay khong phai cay lua, hay noi thang ra va giai thich tai sao khong the chan doan duoc.

Tra loi bang tieng Viet, ro rang, chi tiet va thuyet phuc nhu mot chuyen gia dang tu van truc tiep cho nong dan."""

        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_data
                        }
                    }
                ]
            }]
        }
        
        response = requests.post(
            GEMINI_API_URL,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            ai_text = result['candidates'][0]['content']['parts'][0]['text']
            ai_text = clean_markdown(ai_text)
            return {
                "success": True,
                "source": "Gemini AI 2.0",
                "text": ai_text,
                "confidence": "AI Analysis"
            }
        else:
            return {
                "success": False,
                "source": "Gemini AI 2.0",
                "text": f"Loi API Gemini: {response.status_code} - {response.text}",
                "confidence": None
            }
            
    except Exception as e:
        return {
            "success": False,
            "source": "Gemini AI 2.0",
            "text": f"Loi khi goi Gemini AI: {str(e)}",
            "confidence": None
        }

def du_doan_benh(duong_dan_anh, nguong=NGUONG_TIN_CAY):
    print("Kiem tra loai cay...")
    check_result = kiem_tra_co_phai_lua(duong_dan_anh)
    
    if check_result["is_rice"] is False:
        return {
            "success": False,
            "confidence": 0,
            "label": "NOT_RICE",
            "source": "Gemini AI Verification",
            "text": f"KHONG PHAI CAY LUA!\n\n{check_result['message']}\n\nHe thong chi chan doan benh tren cay lua. Vui long chup anh cay lua.",
            "info": None
        }
    elif check_result["is_rice"] is None:
        print(f"Khong the xac minh loai cay: {check_result['message']}")
    else:
        print("Xac nhan: La cay lua. Tiep tuc chan doan...")
    
    img = image.load_img(duong_dan_anh, target_size=INPUT_SHAPE)
    arr = image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = mo_hinh.predict(arr)
    confidence = float(np.max(preds))
    idx = int(np.argmax(preds[0]))
    label = cac_lop[idx]

    if confidence >= nguong:
        info = thong_tin_benh.get(label, None)
        if info:
            text_lines = []
            
            ten_benh_map = {
                'benh_bac_la': 'Benh bac la',
                'benh_dom_nau': 'Benh dom nau',
                'benh_than_la': 'Benh than la',
                'binh_thuong': 'Cay khoe manh',
                'lua_bi_nam': 'Lua bi nam',
                'sau_cuon_la': 'Sau cuon la',
                'sau_duc_than': 'Sau duc than'
            }
            
            ten_benh_hien_thi = ten_benh_map.get(label, label)
            text_lines.append(f"TEN BENH: {ten_benh_hien_thi}")
            text_lines.append("")
            
            dh = info.get("dau_hieu", [])
            if dh and len(dh) > 0:
                text_lines.append("DAU HIEU BENH:")
                for item in dh:
                    text_lines.append(f"- {item}")
                text_lines.append("")
            
            tt = info.get("ten_thuoc", [])
            ll = info.get("lieu_luong", "")
            hd = info.get("huong_dan_phun", "")
            
            if tt or ll or hd:
                text_lines.append("CACH DIEU TRI:")
                
                if tt and len(tt) > 0:
                    text_lines.append(f"Thuoc: {', '.join(tt)}")
                
                if ll:
                    text_lines.append(f"Lieu luong: {ll}")
                
                if hd:
                    text_lines.append(f"Huong dan: {hd}")

            text = "\n".join(text_lines)
            return {
                "success": True,
                "confidence": round(confidence, 4),
                "label": label,
                "source": "Model",
                "text": text,
                "info": info
            }
        else:
            return {
                "success": True,
                "confidence": round(confidence, 4),
                "label": label,
                "source": "Model",
                "text": f"TEN BENH: {label}\n\nKhong co du lieu tu van trong JSON.",
                "info": None
            }
    else:
        print(f"Do tin cay thap ({confidence:.2%}), chuyen sang Gemini AI...")
        gemini_result = phan_tich_voi_gemini(duong_dan_anh)
        
        if gemini_result["success"]:
            return {
                "success": True,
                "confidence": "AI Analysis",
                "label": "AI_Analysis",
                "source": "Gemini AI 2.0",
                "text": gemini_result['text'],
                "info": None
            }
        else:
            return {
                "success": False,
                "confidence": round(confidence, 4),
                "label": label,
                "source": "Both Failed",
                "text": f"Model khong chac chan ({confidence:.2%}) va Gemini AI gap loi:\n{gemini_result['text']}\n\nDu doan mo hinh: {label}",
                "info": None
            }