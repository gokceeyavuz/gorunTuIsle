import cv2
import numpy as np
import math
import time
from datetime import datetime

class ActionEffects:
    def __init__(self):
        self.effect_timers = {}
        self.explosion_effects = []
        self.target_locks = []
        
    def add_crosshair(self, img, center_x, center_y, size=50, color=(0, 255, 0)):
        """Nişangah ekle"""
        # Ana çizgiler
        cv2.line(img, (center_x - size, center_y), (center_x + size, center_y), color, 2)
        cv2.line(img, (center_x, center_y - size), (center_x, center_y + size), color, 2)
        
        # Köşe çizgileri
        corner_size = size // 3
        cv2.line(img, (center_x - size, center_y - corner_size), (center_x - size, center_y + corner_size), color, 2)
        cv2.line(img, (center_x + size, center_y - corner_size), (center_x + size, center_y + corner_size), color, 2)
        cv2.line(img, (center_x - corner_size, center_y - size), (center_x + corner_size, center_y - size), color, 2)
        cv2.line(img, (center_x - corner_size, center_y + size), (center_x + corner_size, center_y + size), color, 2)
        
        # Merkez nokta
        cv2.circle(img, (center_x, center_y), 3, color, -1)
    
    def add_target_lock_animation(self, img, x, y, w, h, lock_progress=1.0):
        """Hedef kilit animasyonu"""
        center_x, center_y = x + w//2, y + h//2
        
        # Kilit çerçevesi
        lock_size = int(30 * lock_progress)
        cv2.rectangle(img, (center_x - lock_size, center_y - lock_size), 
                     (center_x + lock_size, center_y + lock_size), (0, 255, 0), 2)
        
        # Kilit çizgileri
        if lock_progress > 0.5:
            cv2.line(img, (center_x - lock_size, center_y), (center_x + lock_size, center_y), (0, 255, 0), 2)
            cv2.line(img, (center_x, center_y - lock_size), (center_x, center_y + lock_size), (0, 255, 0), 2)
        
        # Kilit metni
        if lock_progress >= 1.0:
            cv2.putText(img, "LOCKED", (center_x - 30, center_y - lock_size - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def add_scanning_lines(self, img, scan_angle=0):
        """Tarama çizgileri efekti"""
        h, w = img.shape[:2]
        
        # Tarama çizgisi
        line_length = min(w, h)
        center_x, center_y = w // 2, h // 2
        
        # Açıya göre çizgi pozisyonu
        end_x = int(center_x + line_length * math.cos(math.radians(scan_angle)))
        end_y = int(center_y + line_length * math.sin(math.radians(scan_angle)))
        
        # Tarama çizgisi
        cv2.line(img, (center_x, center_y), (end_x, end_y), (0, 255, 0), 2)
        
        # Tarama efekti (şeffaf overlay)
        overlay = img.copy()
        cv2.line(overlay, (center_x, center_y), (end_x, end_y), (0, 255, 0), 10)
        cv2.addWeighted(img, 0.8, overlay, 0.2, 0, img)
    
    def add_radar_sweep(self, img, sweep_angle=0):
        """Radar tarama efekti"""
        h, w = img.shape[:2]
        center = (w - 100, 100)
        radius = 80
        
        # Radar dairesi
        cv2.circle(img, center, radius, (0, 255, 0), 2)
        cv2.circle(img, center, radius//2, (0, 255, 0), 1)
        cv2.circle(img, center, radius//4, (0, 255, 0), 1)
        
        # Tarama çizgisi
        end_x = int(center[0] + radius * math.cos(math.radians(sweep_angle)))
        end_y = int(center[1] + radius * math.sin(math.radians(sweep_angle)))
        
        cv2.line(img, center, (end_x, end_y), (0, 255, 0), 2)
        
        # Radar etiketi
        cv2.putText(img, "RADAR", (center[0] - 30, center[1] - radius - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def add_threat_warning(self, img, threat_level="HIGH"):
        """Tehlike uyarısı"""
        h, w = img.shape[:2]
        
        # Uyarı çerçevesi
        if threat_level == "HIGH":
            color = (0, 0, 255)  # Kırmızı
            text = "HIGH THREAT DETECTED"
        elif threat_level == "MEDIUM":
            color = (0, 255, 255)  # Sarı
            text = "MEDIUM THREAT"
        else:
            color = (0, 255, 0)  # Yeşil
            text = "LOW THREAT"
        
        # Yanıp sönen efekt
        current_time = time.time()
        if int(current_time * 2) % 2 == 0:  # Her 0.5 saniyede bir
            cv2.rectangle(img, (10, h - 100), (400, h - 10), color, 3)
            cv2.putText(img, text, (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    def add_weapon_systems_hud(self, img, weapon_status="READY"):
        """Silah sistemi HUD'u"""
        h, w = img.shape[:2]
        
        # Silah sistemi çerçevesi
        cv2.rectangle(img, (w - 200, 10), (w - 10, 80), (0, 255, 0), 2)
        
        # Silah durumu
        if weapon_status == "READY":
            color = (0, 255, 0)
            text = "WEAPONS READY"
        elif weapon_status == "RELOADING":
            color = (0, 255, 255)
            text = "RELOADING..."
        else:
            color = (255, 0, 0)
            text = "WEAPONS OFFLINE"
        
        cv2.putText(img, text, (w - 190, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, "SYSTEM STATUS: ONLINE", (w - 190, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(img, "AUTO-TARGET: ENABLED", (w - 190, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def add_mission_clock(self, img, mission_time=0):
        """Görev saati"""
        h, w = img.shape[:2]
        
        # Saat çerçevesi
        cv2.rectangle(img, (w - 150, h - 60), (w - 10, h - 10), (0, 255, 0), 2)
        
        # Zaman formatı
        hours = int(mission_time // 3600)
        minutes = int((mission_time % 3600) // 60)
        seconds = int(mission_time % 60)
        
        time_text = f"MISSION TIME: {hours:02d}:{minutes:02d}:{seconds:02d}"
        cv2.putText(img, time_text, (w - 140, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def add_altitude_indicator(self, img, altitude=1000):
        """Yükseklik göstergesi"""
        h, w = img.shape[:2]
        
        # Yükseklik çerçevesi
        cv2.rectangle(img, (10, h - 200), (150, h - 10), (0, 255, 0), 2)
        
        # Yükseklik bilgisi
        cv2.putText(img, f"ALT: {altitude}m", (20, h - 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "UAV STATUS: ACTIVE", (20, h - 160), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(img, "SENSORS: ONLINE", (20, h - 140), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(img, "GPS: LOCKED", (20, h - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def add_thermal_overlay(self, img, intensity=0.5):
        """Termal overlay efekti"""
        # Termal renk haritası
        thermal_colormap = cv2.COLORMAP_HOT
        
        # Gri tonlama
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Termal efekt
        thermal = cv2.applyColorMap(gray, thermal_colormap)
        
        # Overlay
        cv2.addWeighted(img, 1 - intensity, thermal, intensity, 0, img)
    
    def add_night_vision_effect(self, img, intensity=0.3):
        """Gece görüş efekti"""
        # Yeşil tonlama
        green_overlay = img.copy()
        green_overlay[:, :, 0] = 0  # Mavi kanalı sıfırla
        green_overlay[:, :, 2] = 0  # Kırmızı kanalı sıfırla
        
        # Overlay
        cv2.addWeighted(img, 1 - intensity, green_overlay, intensity, 0, img)
        
        # Gürültü efekti
        noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
        cv2.addWeighted(img, 0.9, noise, 0.1, 0, img)
    
    def add_zoom_indicator(self, img, zoom_level=1.0):
        """Zoom göstergesi"""
        h, w = img.shape[:2]
        
        # Zoom çerçevesi
        cv2.rectangle(img, (w - 120, 100), (w - 10, 140), (0, 255, 0), 2)
        
        # Zoom bilgisi
        cv2.putText(img, f"ZOOM: {zoom_level:.1f}x", (w - 110, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    def add_compass(self, img, heading=0):
        """Pusula"""
        h, w = img.shape[:2]
        center = (w - 80, h - 80)
        radius = 40
        
        # Pusula dairesi
        cv2.circle(img, center, radius, (0, 255, 0), 2)
        
        # Yön oku
        arrow_length = radius - 10
        end_x = int(center[0] + arrow_length * math.cos(math.radians(heading)))
        end_y = int(center[1] + arrow_length * math.sin(math.radians(heading)))
        
        cv2.line(img, center, (end_x, end_y), (0, 255, 0), 3)
        cv2.circle(img, (end_x, end_y), 5, (0, 255, 0), -1)
        
        # Yön etiketi
        cv2.putText(img, f"{heading:.0f}°", (center[0] - 20, center[1] - radius - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    def apply_all_effects(self, img, target_count=0, active_targets=None, mission_time=0):
        """Tüm efektleri uygula"""
        current_time = time.time()
        
        # Tarama açısı (animasyon için)
        scan_angle = (current_time * 30) % 360
        
        # Radar tarama
        self.add_radar_sweep(img, scan_angle)
        
        # HUD elementleri
        self.add_weapon_systems_hud(img, "READY")
        self.add_mission_clock(img, mission_time)
        self.add_altitude_indicator(img, 1000)
        self.add_zoom_indicator(img, 2.0)
        self.add_compass(img, 45)
        
        # Tehdit seviyesi
        if target_count > 3:
            threat_level = "HIGH"
        elif target_count > 1:
            threat_level = "MEDIUM"
        else:
            threat_level = "LOW"
        
        self.add_threat_warning(img, threat_level)
        
        # Aktif hedefler için nişangah
        if active_targets:
            for target in active_targets[:3]:  # En fazla 3 hedef
                center_x = target['x'] + target['w'] // 2
                center_y = target['y'] + target['h'] // 2
                
                if target['priority'] == 'high':
                    self.add_crosshair(img, center_x, center_y, 40, (0, 0, 255))
                else:
                    self.add_crosshair(img, center_x, center_y, 30, (0, 255, 0))
        
        # Gece görüş efekti (isteğe bağlı)
        # self.add_night_vision_effect(img, 0.2)
        
        return img
