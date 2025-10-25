import json
import numpy as np
import os
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'mo_hinh_best.h5')
JSON_PATH = os.path.join(os.path.dirname(__file__), 'dieu_tri.json')

print("Dang load model, cho chut...")
mo_hinh = load_model(MODEL_PATH)
print("Load model xong.")

try:
    INPUT_SHAPE = tuple(mo_hinh.input_shape[1:3])
except Exception:
    INPUT_SHAPE = (320, 320)

# Danh sách tất cả các lớp bệnh (theo thứ tự alphabet - khớp với training)
cac_lop = [
    'benh_loet_chanh',
    'cam_bi_xi_mu',
    'cam_khoe_manh',
    'chanh_khoe_manh',
    'chanh_vang_la',
    'lua_bi_nam',
    'lua_binh_thuong',
    'lua_sau_cuon_la',
    'lua_sau_duc_than',
    'mia_benh_dom_nau',
    'mia_gi_sat',
    'mia_khoe_manh',
    'mia_thoi_do',
    'ngo_chay_la',
    'ngo_khoe_manh'
]

with open(JSON_PATH, "r", encoding="utf-8") as f:
    thong_tin_benh = json.load(f)

def du_doan_benh(duong_dan_anh):
    img = image.load_img(duong_dan_anh, target_size=INPUT_SHAPE)
    arr = image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = mo_hinh.predict(arr)
    confidence = float(np.max(preds))
    idx = int(np.argmax(preds[0]))
    label = cac_lop[idx]

    info = thong_tin_benh.get(label, None)
    
    if info:
        text_lines = []
        
        # Mapping tên bệnh hiển thị đầy đủ
        ten_benh_map = {
            'benh_bac_la': 'Benh bac la',
            'benh_dom_nau': 'Benh dom nau',
            'benh_loet_chanh': 'Benh loet chanh',
            'benh_than_la': 'Benh than la',
            'binh_thuong': 'Cay khoe manh',
            'cam_bi_xi_mu': 'Cam bi xi mu',
            'cam_khoe_manh': 'Cam khoe manh',
            'chanh_khoe_manh': 'Chanh khoe manh',
            'chanh_vang_la': 'Chanh vang la',
            'lua_bi_nam': 'Lua bi nam',
            'lua_binh_thuong': 'Lua binh thuong',
            'mia_benh_dom_nau': 'Mia benh dom nau',
            'mia_gi_sat': 'Mia gi sat',
            'mia_khoe_manh': 'Mia khoe manh',
            'mia_thoi_do': 'Mia thoi do',
            'ngo_chay_la': 'Ngo chay la',
            'ngo_khoe_manh': 'Ngo khoe manh',
            'lua_sau_cuon_la': 'Lua sau cuon la',
            'lua_sau_duc_than': 'Lua sau duc than'
        }
        
        ten_benh_hien_thi = ten_benh_map.get(label, label)
        text_lines.append(f"CHAN DOAN: {ten_benh_hien_thi}")
        text_lines.append("")
        
        nn = info.get("nguyen_nhan", "")
        if nn:
            text_lines.append("NGUYEN NHAN:")
            text_lines.append(nn)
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
            text_lines.append("")
            
            if tt and len(tt) > 0:
                text_lines.append(f"Thuoc dieu tri: {', '.join(tt)}")
                text_lines.append("")
            
            if ll:
                text_lines.append(f"Lieu luong: {ll}")
                text_lines.append("")
            
            if hd:
                text_lines.append(f"Huong dan su dung:")
                text_lines.append(hd)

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
            "text": f"CHAN DOAN: {label}\n\nKhong co du lieu tu van trong JSON.",
            "info": None
        }