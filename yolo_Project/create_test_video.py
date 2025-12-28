#!/usr/bin/env python3
"""
Test videosu oluşturucu
Tank tespit sistemi için test videosu oluşturur
"""

import cv2
import numpy as np
import os

def create_test_video():
    """Test videosu oluştur"""
    print("🎬 Test videosu oluşturuluyor...")
    
    # Video parametreleri
    width, height = 640, 480
    fps = 30
    duration = 10  # saniye
    total_frames = fps * duration
    
    # Video yazıcı
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('video.mp4', fourcc, fps, (width, height))
    
    for frame_num in range(total_frames):
        # Boş frame oluştur
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Arka plan (çöl/orman)
        frame[:, :] = [34, 139, 34]  # Orman yeşili
        
        # Tank 1: Kılıfsız (yeşil tonları)
        tank1_x = 100 + int(50 * np.sin(frame_num * 0.1))
        tank1_y = 200
        cv2.rectangle(frame, (tank1_x, tank1_y), (tank1_x + 80, tank1_y + 40), (0, 255, 0), -1)
        cv2.putText(frame, "TANK1", (tank1_x, tank1_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Tank 2: Kılıflı (kamuflaj deseni)
        tank2_x = 400 + int(30 * np.cos(frame_num * 0.15))
        tank2_y = 300
        # Kamuflaj deseni oluştur
        for i in range(0, 80, 10):
            for j in range(0, 40, 10):
                if (i + j) % 20 == 0:
                    cv2.rectangle(frame, (tank2_x + i, tank2_y + j), 
                                 (tank2_x + i + 10, tank2_y + j + 10), (0, 100, 0), -1)
                else:
                    cv2.rectangle(frame, (tank2_x + i, tank2_y + j), 
                                 (tank2_x + i + 10, tank2_y + j + 10), (139, 69, 19), -1)
        cv2.putText(frame, "TANK2", (tank2_x, tank2_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Tank 3: Kılıfsız (mavi tonları)
        tank3_x = 300
        tank3_y = 100 + int(40 * np.sin(frame_num * 0.2))
        cv2.rectangle(frame, (tank3_x, tank3_y), (tank3_x + 60, tank3_y + 30), (255, 0, 0), -1)
        cv2.putText(frame, "TANK3", (tank3_x, tank3_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        # Frame numarası
        cv2.putText(frame, f"Frame: {frame_num}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Video yaz
        out.write(frame)
        
        # İlerleme göster
        if frame_num % 30 == 0:
            progress = (frame_num / total_frames) * 100
            print(f"📊 İlerleme: {progress:.1f}%")
    
    out.release()
    print("✅ Test videosu oluşturuldu: video.mp4")

if __name__ == "__main__":
    create_test_video()
