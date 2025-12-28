import json
import os
import shutil
from pathlib import Path
import yaml
import cv2
import numpy as np

def convert_custom_json_to_yolo(source_dir, output_dir):
    """
    Özel JSON formatındaki (poligonlar) veri setini YOLO formatına dönüştürür.
    
    Args:
        source_dir (str): 'image-innovators' klasörünün yolu.
        output_dir (str): Çıktı klasörü (yolo_dataset).
    """
    print(f"🔄 Dönüştürme başlıyor: {source_dir} -> {output_dir}")
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Klasör yapısını oluştur
    for split in ['train', 'val']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    # Train ve Test klasörlerini işle
    # Not: Dataset yapısında 'test' klasörü var ama içinde annotations.json yoksa sadece resimleri kopyalarız
    # Ancak eğitim için 'train' klasöründeki veriyi kullanacağız.
    # 'train' verisini %80 train, %20 val olarak bölebiliriz ama şimdilik basitçe hepsini train yapalım
    # veya kullanıcı test klasörünü val olarak kullanmak isteyebilir.
    
    # CSV'den Class ID'leri oku
    csv_path = source_path / 'random_submission.csv'
    class_id_map = {}
    
    if csv_path.exists():
        print(f"📖 Class ID'ler okunuyor: {csv_path}")
        with open(csv_path, 'r') as f:
            lines = f.readlines()
            for line in lines[1:]: # Skip header
                parts = line.strip().split(';')
                if len(parts) >= 2:
                    # Format: image_id;...;class_id
                    try:
                        img_id = parts[0]
                        c_id = int(parts[-1])
                        class_id_map[img_id] = c_id
                    except ValueError:
                        continue
        print(f"   {len(class_id_map)} resim için sınıf bilgisi bulundu.")
    else:
        print("⚠️ random_submission.csv bulunamadı, varsayılan sınıf (0) kullanılacak.")

    splits = ['train']
    total_images = 0
    total_objects = 0

    for split in splits:
        json_path = source_path / 'dataset' / split / 'annotations.json'
        images_dir = source_path / 'dataset' / split / 'frames'
        
        if not json_path.exists():
            print(f"⚠️ {split} için annotations.json bulunamadı, atlanıyor.")
            continue
            
        print(f"📂 İşleniyor: {split}...")
        
        with open(json_path, 'r') as f:
            data = json.load(f)
            
        # JSON yapısı: {"0": [[[x,y],...], ...], "1": ...}
        # Key: Frame ID (dosya adındaki numara)
        # Value: List of Polygons (her poligon bir nesne)
        
        for frame_id, polygons in data.items():
            file_name = f"frame_{frame_id}.jpg"
            src_img_path = images_dir / file_name
            
            if not src_img_path.exists():
                print(f"⚠️ Resim bulunamadı: {src_img_path}")
                continue
                
            # Resim boyutlarını al (Normalizasyon için gerekli)
            img = cv2.imread(str(src_img_path))
            if img is None:
                print(f"❌ Resim okunamadı: {src_img_path}")
                continue
                
            h, w = img.shape[:2]
            
            # Hedef klasör (Şimdilik hepsini train'e atalım, val için ayırma yapılabilir)
            # Basitlik için: Frame ID çift ise Train, tek ise Val olsun (%50-%50) 
            # Ya da %80-%20 rastgele. Şimdilik %20 Val yapalım.
            target_split = 'val' if int(frame_id) % 5 == 0 else 'train'
            
            # Resmi kopyala
            dst_img_path = output_path / 'images' / target_split / file_name
            shutil.copy(src_img_path, dst_img_path)
            
            # Label dosyasını oluştur
            label_name = Path(file_name).stem + '.txt'
            dst_label_path = output_path / 'labels' / target_split / label_name
            
            # Class ID belirle (CSV'den varsa al, yoksa 0)
            # CSV'deki image_id string olarak eşleşmeli
            class_id = class_id_map.get(frame_id, 0)
            
            with open(dst_label_path, 'w') as f_label:
                for poly in polygons:
                    # Poligon: [[x1,y1], [x2,y2], ...]
                    # Bounding Box hesapla
                    poly_np = np.array(poly)
                    x_min = np.min(poly_np[:, 0])
                    y_min = np.min(poly_np[:, 1])
                    x_max = np.max(poly_np[:, 0])
                    y_max = np.max(poly_np[:, 1])
                    
                    # YOLO formatına çevir (x_center, y_center, width, height) - Normalize
                    bbox_w = x_max - x_min
                    bbox_h = y_max - y_min
                    x_center = x_min + bbox_w / 2
                    y_center = y_min + bbox_h / 2
                    
                    x_center_norm = x_center / w
                    y_center_norm = y_center / h
                    bbox_w_norm = bbox_w / w
                    bbox_h_norm = bbox_h / h
                    
                    f_label.write(f"{class_id} {x_center_norm} {y_center_norm} {bbox_w_norm} {bbox_h_norm}\n")
                    total_objects += 1
            
            total_images += 1
            if total_images % 100 == 0:
                print(f"   Processed {total_images} images...")

    # data.yaml oluştur
    yaml_content = {
        'path': str(output_path.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'tank'} # Tek sınıf varsayıyoruz
    }
    
    with open(output_path / 'data.yaml', 'w') as f:
        yaml.dump(yaml_content, f, sort_keys=False)
        
    print(f"✅ Dönüştürme tamamlandı!")
    print(f"📊 Toplam Resim: {total_images}")
    print(f"🎯 Toplam Nesne: {total_objects}")
    print(f"📄 data.yaml: {output_path / 'data.yaml'}")

if __name__ == "__main__":
    proj_dir = Path(__file__).parent
    source = proj_dir / "image-innovators"
    output = proj_dir / "yolo_dataset"
    
    if source.exists():
        convert_custom_json_to_yolo(source, output)
    else:
        print(f"❌ '{source}' klasörü bulunamadı.")

