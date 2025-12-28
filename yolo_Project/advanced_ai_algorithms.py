#!/usr/bin/env python3
"""
Gelişmiş AI Algoritmaları
Makine öğrenmesi, derin öğrenme ve gelişmiş görüntü işleme algoritmaları
"""

import cv2
import numpy as np
import tensorflow as tf
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import joblib
import os
from typing import List, Dict, Tuple, Optional
import logging

class AdvancedCamouflageAI:
    """Gelişmiş kamuflaj tespit AI sistemi"""
    
    def __init__(self, model_path: str = "models/camouflage_model.pkl"):
        self.model_path = model_path
        self.scaler = StandardScaler()
        self.classifier = None
        self.feature_extractor = None
        self.load_or_train_model()
        
    def extract_texture_features(self, img: np.ndarray) -> np.ndarray:
        """Doku özelliklerini çıkar"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Gabor filtreleri
        gabor_features = []
        for angle in [0, 45, 90, 135]:
            for frequency in [0.1, 0.2, 0.3]:
                kernel = cv2.getGaborKernel((21, 21), 5, np.radians(angle), 
                                          frequency, 0.5, 0, ktype=cv2.CV_32F)
                filtered = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
                gabor_features.extend([
                    np.mean(filtered),
                    np.std(filtered),
                    np.var(filtered)
                ])
        
        # LBP (Local Binary Pattern) özellikleri
        lbp = self.compute_lbp(gray)
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
        lbp_features = lbp_hist / np.sum(lbp_hist)
        
        # Haralick özellikleri
        haralick_features = self.compute_haralick_features(gray)
        
        # Wavelet özellikleri
        wavelet_features = self.compute_wavelet_features(gray)
        
        return np.concatenate([
            gabor_features,
            lbp_features,
            haralick_features,
            wavelet_features
        ])
    
    def compute_lbp(self, img: np.ndarray) -> np.ndarray:
        """Local Binary Pattern hesapla"""
        rows, cols = img.shape
        lbp = np.zeros_like(img)
        
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                center = img[i, j]
                binary_string = ""
                
                # 8-komşu LBP
                neighbors = [
                    img[i-1, j-1], img[i-1, j], img[i-1, j+1],
                    img[i, j+1], img[i+1, j+1], img[i+1, j],
                    img[i+1, j-1], img[i, j-1]
                ]
                
                for neighbor in neighbors:
                    binary_string += "1" if neighbor >= center else "0"
                
                lbp[i, j] = int(binary_string, 2)
        
        return lbp
    
    def compute_haralick_features(self, img: np.ndarray) -> np.ndarray:
        """Haralick doku özelliklerini hesapla"""
        # GLCM (Gray-Level Co-occurrence Matrix) hesapla
        glcm = self.compute_glcm(img)
        
        # Haralick özellikleri
        features = []
        
        # Contrast
        contrast = 0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                contrast += glcm[i, j] * (i - j) ** 2
        features.append(contrast)
        
        # Dissimilarity
        dissimilarity = 0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                dissimilarity += glcm[i, j] * abs(i - j)
        features.append(dissimilarity)
        
        # Homogeneity
        homogeneity = 0
        for i in range(glcm.shape[0]):
            for j in range(glcm.shape[1]):
                homogeneity += glcm[i, j] / (1 + (i - j) ** 2)
        features.append(homogeneity)
        
        # Energy
        energy = np.sum(glcm ** 2)
        features.append(energy)
        
        # Entropy
        entropy = -np.sum(glcm * np.log(glcm + 1e-10))
        features.append(entropy)
        
        return np.array(features)
    
    def compute_glcm(self, img: np.ndarray, levels: int = 8) -> np.ndarray:
        """Gray-Level Co-occurrence Matrix hesapla"""
        # Görüntüyü seviyelere böl
        img_quantized = (img // (256 // levels)).astype(np.uint8)
        
        # GLCM hesapla (1 piksel mesafe, 0 derece açı)
        glcm = np.zeros((levels, levels), dtype=np.float32)
        
        for i in range(img_quantized.shape[0]):
            for j in range(img_quantized.shape[1] - 1):
                row = img_quantized[i, j]
                col = img_quantized[i, j + 1]
                glcm[row, col] += 1
        
        # Normalize et
        glcm = glcm / np.sum(glcm)
        
        return glcm
    
    def compute_wavelet_features(self, img: np.ndarray) -> np.ndarray:
        """Wavelet özelliklerini hesapla"""
        # Basit wavelet benzeri özellik çıkarma
        # Gerçek uygulamada PyWavelets kullanılabilir
        
        # Haar wavelet benzeri
        h, w = img.shape
        if h % 2 == 1:
            h -= 1
        if w % 2 == 1:
            w -= 1
        
        img_resized = img[:h, :w]
        
        # 2x2 bloklar halinde işle
        features = []
        for i in range(0, h, 2):
            for j in range(0, w, 2):
                block = img_resized[i:i+2, j:j+2]
                if block.shape == (2, 2):
                    # Haar wavelet katsayıları
                    ll = (block[0, 0] + block[0, 1] + block[1, 0] + block[1, 1]) / 4
                    lh = (block[0, 0] - block[0, 1] + block[1, 0] - block[1, 1]) / 4
                    hl = (block[0, 0] + block[0, 1] - block[1, 0] - block[1, 1]) / 4
                    hh = (block[0, 0] - block[0, 1] - block[1, 0] + block[1, 1]) / 4
                    
                    features.extend([ll, lh, hl, hh])
        
        # İstatistiksel özellikler
        features = np.array(features)
        if len(features) > 0:
            return np.array([
                np.mean(features),
                np.std(features),
                np.var(features),
                np.median(features),
                np.percentile(features, 25),
                np.percentile(features, 75)
            ])
        else:
            return np.zeros(6)
    
    def extract_color_features(self, img: np.ndarray) -> np.ndarray:
        """Renk özelliklerini çıkar"""
        # HSV renk uzayı
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Renk histogramları
        h_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [256], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [256], [0, 256])
        
        # Histogram özellikleri
        h_features = [
            np.mean(h_hist),
            np.std(h_hist),
            np.var(h_hist),
            np.argmax(h_hist) / 180.0  # Dominant hue
        ]
        
        s_features = [
            np.mean(s_hist),
            np.std(s_hist),
            np.var(s_hist),
            np.argmax(s_hist) / 256.0  # Dominant saturation
        ]
        
        v_features = [
            np.mean(v_hist),
            np.std(v_hist),
            np.var(v_hist),
            np.argmax(v_hist) / 256.0  # Dominant value
        ]
        
        # Renk çeşitliliği
        color_diversity = len(np.unique(img.reshape(-1, 3), axis=0)) / (img.shape[0] * img.shape[1])
        
        # Kamuflaj renk oranları
        camouflage_ratios = self.compute_camouflage_color_ratios(hsv)
        
        return np.concatenate([
            h_features,
            s_features,
            v_features,
            [color_diversity],
            camouflage_ratios
        ])
    
    def compute_camouflage_color_ratios(self, hsv: np.ndarray) -> np.ndarray:
        """Kamuflaj renk oranlarını hesapla"""
        ratios = []
        
        # Yeşil tonları
        green_mask = cv2.inRange(hsv, (35, 25, 25), (85, 255, 255))
        green_ratio = np.sum(green_mask > 0) / (hsv.shape[0] * hsv.shape[1])
        ratios.append(green_ratio)
        
        # Kahverengi tonları
        brown_mask = cv2.inRange(hsv, (10, 50, 20), (25, 255, 200))
        brown_ratio = np.sum(brown_mask > 0) / (hsv.shape[0] * hsv.shape[1])
        ratios.append(brown_ratio)
        
        # Gri tonları
        gray_mask = cv2.inRange(hsv, (0, 0, 30), (180, 30, 200))
        gray_ratio = np.sum(gray_mask > 0) / (hsv.shape[0] * hsv.shape[1])
        ratios.append(gray_ratio)
        
        # Toplam kamuflaj oranı
        total_camouflage = np.sum((green_mask + brown_mask + gray_mask) > 0) / (hsv.shape[0] * hsv.shape[1])
        ratios.append(total_camouflage)
        
        return np.array(ratios)
    
    def extract_pattern_features(self, img: np.ndarray) -> np.ndarray:
        """Desen özelliklerini çıkar"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Fourier dönüşümü
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log(np.abs(f_shift) + 1)
        
        # Desen düzenliliği
        center_y, center_x = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
        
        # Merkez çevresindeki enerji dağılımı
        energy_distribution = []
        for radius in [10, 20, 30, 40, 50]:
            mask = np.zeros_like(magnitude_spectrum)
            cv2.circle(mask, (center_x, center_y), radius, 1, -1)
            energy = np.sum(magnitude_spectrum * mask)
            energy_distribution.append(energy)
        
        # Desen karmaşıklığı
        pattern_complexity = np.std(energy_distribution)
        
        # Kenar yoğunluğu
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
        
        # Doku yönlülüğü
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        gradient_direction = np.arctan2(sobel_y, sobel_x)
        
        # Yönlülük ölçüsü
        direction_hist, _ = np.histogram(gradient_direction.ravel(), bins=36, range=(-np.pi, np.pi))
        direction_entropy = -np.sum((direction_hist / np.sum(direction_hist)) * 
                                  np.log(direction_hist / np.sum(direction_hist) + 1e-10))
        
        return np.array([
            pattern_complexity,
            edge_density,
            direction_entropy,
            np.mean(gradient_magnitude),
            np.std(gradient_magnitude)
        ])
    
    def extract_features(self, img: np.ndarray) -> np.ndarray:
        """Tüm özellikleri çıkar"""
        texture_features = self.extract_texture_features(img)
        color_features = self.extract_color_features(img)
        pattern_features = self.extract_pattern_features(img)
        
        return np.concatenate([
            texture_features,
            color_features,
            pattern_features
        ])
    
    def load_or_train_model(self):
        """Modeli yükle veya eğit"""
        if os.path.exists(self.model_path):
            try:
                model_data = joblib.load(self.model_path)
                self.classifier = model_data['classifier']
                self.scaler = model_data['scaler']
                logging.info("✅ Kamuflaj AI modeli yüklendi")
            except Exception as e:
                logging.warning(f"⚠️ Model yüklenemedi: {e}. Yeni model eğitilecek.")
                self.train_model()
        else:
            logging.info("📚 Kamuflaj AI modeli eğitiliyor...")
            self.train_model()
    
    def train_model(self):
        """Modeli eğit"""
        # Bu fonksiyon gerçek veri ile eğitim yapar
        # Şimdilik basit bir model oluşturalım
        
        # Örnek veri oluştur (gerçek uygulamada veri seti kullanılır)
        n_samples = 1000
        n_features = 100  # Özellik sayısı
        
        # Rastgele özellikler oluştur
        X = np.random.randn(n_samples, n_features)
        
        # Rastgele etiketler oluştur (0: kılıfsız, 1: kamuflajlı)
        y = np.random.randint(0, 2, n_samples)
        
        # Özellikleri normalize et
        X_scaled = self.scaler.fit_transform(X)
        
        # Random Forest sınıflandırıcı
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )
        
        # Modeli eğit
        self.classifier.fit(X_scaled, y)
        
        # Modeli kaydet
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler
        }
        joblib.dump(model_data, self.model_path)
        
        logging.info("✅ Kamuflaj AI modeli eğitildi ve kaydedildi")
    
    def predict_camouflage(self, img: np.ndarray) -> Dict:
        """Kamuflaj tespiti yap"""
        try:
            # Özellikleri çıkar
            features = self.extract_features(img)
            features = features.reshape(1, -1)
            
            # Özellikleri normalize et
            features_scaled = self.scaler.transform(features)
            
            # Tahmin yap
            prediction = self.classifier.predict(features_scaled)[0]
            probability = self.classifier.predict_proba(features_scaled)[0]
            
            is_camouflaged = bool(prediction)
            confidence = float(probability[1])  # Kamuflajlı olma olasılığı
            
            return {
                'is_camouflaged': is_camouflaged,
                'confidence': confidence,
                'camouflage_score': confidence,
                'texture_complexity': float(np.std(features)),
                'edge_density': float(np.mean(features[:10])),  # İlk 10 özellik
                'color_similarity': float(np.mean(features[10:20])),
                'pattern_regularity': float(np.mean(features[20:30]))
            }
            
        except Exception as e:
            logging.error(f"❌ Kamuflaj tespit hatası: {e}")
            return {
                'is_camouflaged': False,
                'confidence': 0.0,
                'camouflage_score': 0.0,
                'texture_complexity': 0.0,
                'edge_density': 0.0,
                'color_similarity': 0.0,
                'pattern_regularity': 0.0
            }

class TargetClassificationAI:
    """Hedef sınıflandırma AI sistemi"""
    
    def __init__(self, model_path: str = "models/target_classifier.pkl"):
        self.model_path = model_path
        self.classifier = None
        self.scaler = StandardScaler()
        self.class_names = ['tank', 'armored_vehicle', 'truck', 'car', 'other']
        self.load_or_train_model()
    
    def extract_target_features(self, img: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Hedef özelliklerini çıkar"""
        # Hedef bölgesini kırp
        target_roi = img[y:y+h, x:x+w]
        if target_roi.size == 0:
            return np.zeros(50)  # Varsayılan özellik vektörü
        
        # Boyut özellikleri
        area = w * h
        aspect_ratio = w / h if h > 0 else 1
        perimeter = 2 * (w + h)
        compactness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 0
        
        # Renk özellikleri
        hsv = cv2.cvtColor(target_roi, cv2.COLOR_BGR2HSV)
        mean_color = np.mean(hsv, axis=(0, 1))
        std_color = np.std(hsv, axis=(0, 1))
        
        # Doku özellikleri
        gray = cv2.cvtColor(target_roi, cv2.COLOR_BGR2GRAY)
        texture_features = self.compute_texture_features(gray)
        
        # Şekil özellikleri
        shape_features = self.compute_shape_features(gray)
        
        # Hareket özellikleri (eğer mevcut ise)
        motion_features = np.zeros(5)  # Placeholder
        
        return np.concatenate([
            [area, aspect_ratio, perimeter, compactness],
            mean_color,
            std_color,
            texture_features,
            shape_features,
            motion_features
        ])
    
    def compute_texture_features(self, gray: np.ndarray) -> np.ndarray:
        """Doku özelliklerini hesapla"""
        # LBP özellikleri
        lbp = self.compute_lbp_simple(gray)
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=16, range=(0, 256))
        lbp_hist = lbp_hist / np.sum(lbp_hist)
        
        # Gabor filtreleri
        gabor_features = []
        for angle in [0, 45, 90, 135]:
            kernel = cv2.getGaborKernel((15, 15), 3, np.radians(angle), 0.2, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
            gabor_features.extend([np.mean(filtered), np.std(filtered)])
        
        return np.concatenate([lbp_hist, gabor_features])
    
    def compute_lbp_simple(self, img: np.ndarray) -> np.ndarray:
        """Basit LBP hesapla"""
        rows, cols = img.shape
        lbp = np.zeros_like(img)
        
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                center = img[i, j]
                binary_string = ""
                
                # 8-komşu LBP
                neighbors = [
                    img[i-1, j-1], img[i-1, j], img[i-1, j+1],
                    img[i, j+1], img[i+1, j+1], img[i+1, j],
                    img[i+1, j-1], img[i, j-1]
                ]
                
                for neighbor in neighbors:
                    binary_string += "1" if neighbor >= center else "0"
                
                lbp[i, j] = int(binary_string, 2)
        
        return lbp
    
    def compute_shape_features(self, gray: np.ndarray) -> np.ndarray:
        """Şekil özelliklerini hesapla"""
        # Kenar tespiti
        edges = cv2.Canny(gray, 50, 150)
        
        # Konturları bul
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return np.zeros(10)
        
        # En büyük konturu al
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Şekil özellikleri
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        # Hu momentleri
        moments = cv2.moments(largest_contour)
        hu_moments = cv2.HuMoments(moments).flatten()
        
        # Elips uyumu
        if len(largest_contour) >= 5:
            ellipse = cv2.fitEllipse(largest_contour)
            ellipse_area = np.pi * (ellipse[1][0] / 2) * (ellipse[1][1] / 2)
            ellipse_ratio = area / ellipse_area if ellipse_area > 0 else 0
        else:
            ellipse_ratio = 0
        
        return np.concatenate([
            [area, perimeter],
            hu_moments[:7],
            [ellipse_ratio]
        ])
    
    def load_or_train_model(self):
        """Modeli yükle veya eğit"""
        if os.path.exists(self.model_path):
            try:
                model_data = joblib.load(self.model_path)
                self.classifier = model_data['classifier']
                self.scaler = model_data['scaler']
                logging.info("✅ Hedef sınıflandırma AI modeli yüklendi")
            except Exception as e:
                logging.warning(f"⚠️ Model yüklenemedi: {e}. Yeni model eğitilecek.")
                self.train_model()
        else:
            logging.info("📚 Hedef sınıflandırma AI modeli eğitiliyor...")
            self.train_model()
    
    def train_model(self):
        """Modeli eğit"""
        # Örnek veri oluştur
        n_samples = 2000
        n_features = 50
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, len(self.class_names), n_samples)
        
        X_scaled = self.scaler.fit_transform(X)
        
        self.classifier = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            max_depth=15
        )
        
        self.classifier.fit(X_scaled, y)
        
        # Modeli kaydet
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler
        }
        joblib.dump(model_data, self.model_path)
        
        logging.info("✅ Hedef sınıflandırma AI modeli eğitildi ve kaydedildi")
    
    def classify_target(self, img: np.ndarray, x: int, y: int, w: int, h: int) -> Dict:
        """Hedefi sınıflandır"""
        try:
            features = self.extract_target_features(img, x, y, w, h)
            features = features.reshape(1, -1)
            
            features_scaled = self.scaler.transform(features)
            
            prediction = self.classifier.predict(features_scaled)[0]
            probabilities = self.classifier.predict_proba(features_scaled)[0]
            
            class_name = self.class_names[prediction]
            confidence = float(probabilities[prediction])
            
            return {
                'class_name': class_name,
                'confidence': confidence,
                'probabilities': dict(zip(self.class_names, probabilities))
            }
            
        except Exception as e:
            logging.error(f"❌ Hedef sınıflandırma hatası: {e}")
            return {
                'class_name': 'unknown',
                'confidence': 0.0,
                'probabilities': {name: 0.0 for name in self.class_names}
            }

class ThreatAssessmentAI:
    """Tehdit değerlendirme AI sistemi"""
    
    def __init__(self):
        self.threat_factors = {
            'target_type': {'tank': 1.0, 'armored_vehicle': 0.8, 'truck': 0.6, 'car': 0.4, 'other': 0.2},
            'size': {'large': 1.0, 'medium': 0.7, 'small': 0.4},
            'mobility': {'high': 1.0, 'medium': 0.7, 'low': 0.4, 'stationary': 0.2},
            'camouflage': {'none': 1.0, 'partial': 0.6, 'full': 0.3},
            'proximity': {'close': 1.0, 'medium': 0.7, 'far': 0.4}
        }
    
    def assess_threat(self, target: 'Target', mission_context: Dict) -> Dict:
        """Tehdit değerlendirmesi yap"""
        threat_score = 0.0
        factors = {}
        
        # Hedef tipi faktörü
        target_type_factor = self.threat_factors['target_type'].get(target.class_name, 0.5)
        threat_score += target_type_factor * 0.3
        factors['target_type'] = target_type_factor
        
        # Boyut faktörü
        area = target.w * target.h
        if area > 20000:
            size_factor = self.threat_factors['size']['large']
        elif area > 10000:
            size_factor = self.threat_factors['size']['medium']
        else:
            size_factor = self.threat_factors['size']['small']
        threat_score += size_factor * 0.2
        factors['size'] = size_factor
        
        # Hareket faktörü
        if hasattr(target, 'velocity') and target.velocity:
            speed = np.linalg.norm(target.velocity)
            if speed > 15:
                mobility_factor = self.threat_factors['mobility']['high']
            elif speed > 5:
                mobility_factor = self.threat_factors['mobility']['medium']
            elif speed > 1:
                mobility_factor = self.threat_factors['mobility']['low']
            else:
                mobility_factor = self.threat_factors['mobility']['stationary']
        else:
            mobility_factor = self.threat_factors['mobility']['stationary']
        threat_score += mobility_factor * 0.2
        factors['mobility'] = mobility_factor
        
        # Kamuflaj faktörü
        if target.status.value == 'CAMOUFLAGED':
            camouflage_factor = self.threat_factors['camouflage']['full']
        elif target.camouflage_score > 0.5:
            camouflage_factor = self.threat_factors['camouflage']['partial']
        else:
            camouflage_factor = self.threat_factors['camouflage']['none']
        threat_score += camouflage_factor * 0.15
        factors['camouflage'] = camouflage_factor
        
        # Yakınlık faktörü (misyon bağlamına göre)
        if 'engagement_range' in mission_context:
            distance = np.sqrt((target.x - mission_context.get('uav_x', 0))**2 + 
                             (target.y - mission_context.get('uav_y', 0))**2)
            if distance < mission_context['engagement_range'] * 0.3:
                proximity_factor = self.threat_factors['proximity']['close']
            elif distance < mission_context['engagement_range'] * 0.7:
                proximity_factor = self.threat_factors['proximity']['medium']
            else:
                proximity_factor = self.threat_factors['proximity']['far']
        else:
            proximity_factor = self.threat_factors['proximity']['medium']
        threat_score += proximity_factor * 0.15
        factors['proximity'] = proximity_factor
        
        # Tehdit seviyesi belirle
        if threat_score >= 0.8:
            threat_level = 'CRITICAL'
        elif threat_score >= 0.6:
            threat_level = 'HIGH'
        elif threat_score >= 0.4:
            threat_level = 'MEDIUM'
        else:
            threat_level = 'LOW'
        
        return {
            'threat_score': threat_score,
            'threat_level': threat_level,
            'factors': factors,
            'recommendation': self.get_engagement_recommendation(threat_score, threat_level)
        }
    
    def get_engagement_recommendation(self, threat_score: float, threat_level: str) -> str:
        """Saldırı önerisi al"""
        if threat_level == 'CRITICAL':
            return 'IMMEDIATE_ENGAGEMENT'
        elif threat_level == 'HIGH':
            return 'PRIORITY_TARGET'
        elif threat_level == 'MEDIUM':
            return 'MONITOR_AND_ENGAGE'
        else:
            return 'MONITOR_ONLY'

# Kullanım örneği
if __name__ == "__main__":
    # AI modellerini test et
    camouflage_ai = AdvancedCamouflageAI()
    classification_ai = TargetClassificationAI()
    threat_ai = ThreatAssessmentAI()
    
    print("✅ Gelişmiş AI algoritmaları hazır!")
