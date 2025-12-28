#!/usr/bin/env python3
"""
Veri Yönetimi ve Loglama Sistemi
Misyon verileri, hedef takibi ve performans analizi
"""

import json
import sqlite3
import csv
import os
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import numpy as np
import cv2
from pathlib import Path

@dataclass
class MissionRecord:
    mission_id: str
    start_time: float
    end_time: float
    duration: float
    targets_detected: int
    targets_engaged: int
    targets_destroyed: int
    threat_level: str
    mission_status: str
    video_path: str
    output_path: str
    performance_metrics: Dict
    system_config: Dict

@dataclass
class TargetRecord:
    target_id: int
    mission_id: str
    first_detected: float
    last_seen: float
    class_name: str
    status: str
    camouflage_score: float
    priority: int
    trajectory: List[Tuple[int, int]]
    engagement_history: List[Dict]

@dataclass
class PerformanceRecord:
    timestamp: float
    fps: float
    frame_time: float
    detection_time: float
    tracking_time: float
    memory_usage: float
    cpu_usage: float
    gpu_usage: float

class DataManager:
    def __init__(self, db_path: str = "data/missions.db"):
        self.db_path = db_path
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)
        
        # Veritabanı bağlantısı
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.init_database()
        
        # Loglama
        self.setup_logging()
        
        # Mevcut misyon
        self.current_mission = None
        
    def init_database(self):
        """Veritabanını başlat"""
        cursor = self.conn.cursor()
        
        # Misyonlar tablosu
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS missions (
                mission_id TEXT PRIMARY KEY,
                start_time REAL,
                end_time REAL,
                duration REAL,
                targets_detected INTEGER,
                targets_engaged INTEGER,
                targets_destroyed INTEGER,
                threat_level TEXT,
                mission_status TEXT,
                video_path TEXT,
                output_path TEXT,
                performance_metrics TEXT,
                system_config TEXT
            )
        ''')
        
        # Hedefler tablosu
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS targets (
                target_id INTEGER,
                mission_id TEXT,
                first_detected REAL,
                last_seen REAL,
                class_name TEXT,
                status TEXT,
                camouflage_score REAL,
                priority INTEGER,
                trajectory TEXT,
                engagement_history TEXT,
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id)
            )
        ''')
        
        # Performans tablosu
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS performance (
                timestamp REAL,
                fps REAL,
                frame_time REAL,
                detection_time REAL,
                tracking_time REAL,
                memory_usage REAL,
                cpu_usage REAL,
                gpu_usage REAL
            )
        ''')
        
        # Sistem logları tablosu
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_logs (
                timestamp REAL,
                level TEXT,
                message TEXT,
                module TEXT
            )
        ''')
        
        self.conn.commit()
    
    def setup_logging(self):
        """Loglama sistemini kur"""
        log_dir = self.data_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        
        # Log dosyası
        log_file = log_dir / f"tank_detection_{datetime.now().strftime('%Y%m%d')}.log"
        
        # Logging konfigürasyonu
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
    
    def start_mission(self, video_path: str, output_path: str, config: Dict) -> str:
        """Yeni misyon başlat"""
        mission_id = f"mission_{int(time.time())}"
        
        self.current_mission = MissionRecord(
            mission_id=mission_id,
            start_time=time.time(),
            end_time=0,
            duration=0,
            targets_detected=0,
            targets_engaged=0,
            targets_destroyed=0,
            threat_level="LOW",
            mission_status="ACTIVE",
            video_path=video_path,
            output_path=output_path,
            performance_metrics={},
            system_config=config
        )
        
        self.logger.info(f"🎯 Misyon başlatıldı: {mission_id}")
        return mission_id
    
    def end_mission(self, mission_id: str, final_metrics: Dict):
        """Misyonu sonlandır"""
        if self.current_mission and self.current_mission.mission_id == mission_id:
            self.current_mission.end_time = time.time()
            self.current_mission.duration = self.current_mission.end_time - self.current_mission.start_time
            self.current_mission.performance_metrics = final_metrics
            self.current_mission.mission_status = "COMPLETED"
            
            # Veritabanına kaydet
            self.save_mission(self.current_mission)
            
            self.logger.info(f"✅ Misyon tamamlandı: {mission_id} - Süre: {self.current_mission.duration:.1f}s")
            self.current_mission = None
    
    def save_mission(self, mission: MissionRecord):
        """Misyonu veritabanına kaydet"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO missions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            mission.mission_id,
            mission.start_time,
            mission.end_time,
            mission.duration,
            mission.targets_detected,
            mission.targets_engaged,
            mission.targets_destroyed,
            mission.threat_level,
            mission.mission_status,
            mission.video_path,
            mission.output_path,
            json.dumps(mission.performance_metrics),
            json.dumps(mission.system_config)
        ))
        
        self.conn.commit()
    
    def save_target(self, target: TargetRecord):
        """Hedefi veritabanına kaydet"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO targets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            target.target_id,
            target.mission_id,
            target.first_detected,
            target.last_seen,
            target.class_name,
            target.status,
            target.camouflage_score,
            target.priority,
            json.dumps(target.trajectory),
            json.dumps(target.engagement_history)
        ))
        
        self.conn.commit()
    
    def save_performance_metrics(self, metrics: PerformanceRecord):
        """Performans metriklerini kaydet"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            INSERT INTO performance VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            metrics.timestamp,
            metrics.fps,
            metrics.frame_time,
            metrics.detection_time,
            metrics.tracking_time,
            metrics.memory_usage,
            metrics.cpu_usage,
            metrics.gpu_usage
        ))
        
        self.conn.commit()
    
    def log_system_event(self, level: str, message: str, module: str = "SYSTEM"):
        """Sistem olayını logla"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            INSERT INTO system_logs VALUES (?, ?, ?, ?)
        ''', (time.time(), level, message, module))
        
        self.conn.commit()
        
        # Console'a da yazdır
        if level == "ERROR":
            self.logger.error(f"[{module}] {message}")
        elif level == "WARNING":
            self.logger.warning(f"[{module}] {message}")
        else:
            self.logger.info(f"[{module}] {message}")
    
    def get_mission_history(self, limit: int = 10) -> List[MissionRecord]:
        """Misyon geçmişini al"""
        cursor = self.conn.cursor()
        
        cursor.execute('''
            SELECT * FROM missions ORDER BY start_time DESC LIMIT ?
        ''', (limit,))
        
        missions = []
        for row in cursor.fetchall():
            mission = MissionRecord(
                mission_id=row[0],
                start_time=row[1],
                end_time=row[2],
                duration=row[3],
                targets_detected=row[4],
                targets_engaged=row[5],
                targets_destroyed=row[6],
                threat_level=row[7],
                mission_status=row[8],
                video_path=row[9],
                output_path=row[10],
                performance_metrics=json.loads(row[11]) if row[11] else {},
                system_config=json.loads(row[12]) if row[12] else {}
            )
            missions.append(mission)
        
        return missions
    
    def get_target_statistics(self, mission_id: str = None) -> Dict:
        """Hedef istatistiklerini al"""
        cursor = self.conn.cursor()
        
        if mission_id:
            cursor.execute('''
                SELECT COUNT(*), AVG(camouflage_score), AVG(priority)
                FROM targets WHERE mission_id = ?
            ''', (mission_id,))
        else:
            cursor.execute('''
                SELECT COUNT(*), AVG(camouflage_score), AVG(priority)
                FROM targets
            ''')
        
        row = cursor.fetchone()
        
        return {
            'total_targets': row[0] or 0,
            'avg_camouflage_score': row[1] or 0,
            'avg_priority': row[2] or 0
        }
    
    def get_performance_statistics(self, hours: int = 24) -> Dict:
        """Performans istatistiklerini al"""
        cursor = self.conn.cursor()
        
        since_time = time.time() - (hours * 3600)
        
        cursor.execute('''
            SELECT AVG(fps), AVG(frame_time), AVG(memory_usage), AVG(cpu_usage)
            FROM performance WHERE timestamp > ?
        ''', (since_time,))
        
        row = cursor.fetchone()
        
        return {
            'avg_fps': row[0] or 0,
            'avg_frame_time': row[1] or 0,
            'avg_memory_usage': row[2] or 0,
            'avg_cpu_usage': row[3] or 0
        }
    
    def export_mission_data(self, mission_id: str, format: str = "json") -> str:
        """Misyon verilerini dışa aktar"""
        cursor = self.conn.cursor()
        
        # Misyon verilerini al
        cursor.execute('SELECT * FROM missions WHERE mission_id = ?', (mission_id,))
        mission_row = cursor.fetchone()
        
        if not mission_row:
            raise ValueError(f"Misyon bulunamadı: {mission_id}")
        
        # Hedef verilerini al
        cursor.execute('SELECT * FROM targets WHERE mission_id = ?', (mission_id,))
        target_rows = cursor.fetchall()
        
        # Performans verilerini al
        cursor.execute('SELECT * FROM performance WHERE timestamp BETWEEN ? AND ?', 
                      (mission_row[1], mission_row[2]))
        performance_rows = cursor.fetchall()
        
        # Veri yapısını oluştur
        data = {
            'mission': {
                'mission_id': mission_row[0],
                'start_time': mission_row[1],
                'end_time': mission_row[2],
                'duration': mission_row[3],
                'targets_detected': mission_row[4],
                'targets_engaged': mission_row[5],
                'targets_destroyed': mission_row[6],
                'threat_level': mission_row[7],
                'mission_status': mission_row[8],
                'video_path': mission_row[9],
                'output_path': mission_row[10],
                'performance_metrics': json.loads(mission_row[11]) if mission_row[11] else {},
                'system_config': json.loads(mission_row[12]) if mission_row[12] else {}
            },
            'targets': [],
            'performance': []
        }
        
        # Hedef verilerini ekle
        for row in target_rows:
            target = {
                'target_id': row[0],
                'mission_id': row[1],
                'first_detected': row[2],
                'last_seen': row[3],
                'class_name': row[4],
                'status': row[5],
                'camouflage_score': row[6],
                'priority': row[7],
                'trajectory': json.loads(row[8]) if row[8] else [],
                'engagement_history': json.loads(row[9]) if row[9] else []
            }
            data['targets'].append(target)
        
        # Performans verilerini ekle
        for row in performance_rows:
            performance = {
                'timestamp': row[0],
                'fps': row[1],
                'frame_time': row[2],
                'detection_time': row[3],
                'tracking_time': row[4],
                'memory_usage': row[5],
                'cpu_usage': row[6],
                'gpu_usage': row[7]
            }
            data['performance'].append(performance)
        
        # Dosyaya kaydet
        export_dir = self.data_dir / "exports"
        export_dir.mkdir(exist_ok=True)
        
        if format == "json":
            filename = f"mission_{mission_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            filepath = export_dir / filename
            
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
        
        elif format == "csv":
            filename = f"mission_{mission_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            filepath = export_dir / filename
            
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                
                # Misyon verilerini yaz
                writer.writerow(['Mission Data'])
                writer.writerow(['Mission ID', mission_row[0]])
                writer.writerow(['Start Time', mission_row[1]])
                writer.writerow(['End Time', mission_row[2]])
                writer.writerow(['Duration', mission_row[3]])
                writer.writerow(['Targets Detected', mission_row[4]])
                writer.writerow(['Targets Engaged', mission_row[5]])
                writer.writerow(['Targets Destroyed', mission_row[6]])
                writer.writerow(['Threat Level', mission_row[7]])
                writer.writerow(['Mission Status', mission_row[8]])
                writer.writerow([])
                
                # Hedef verilerini yaz
                writer.writerow(['Target Data'])
                writer.writerow(['Target ID', 'Class Name', 'Status', 'Camouflage Score', 'Priority'])
                for row in target_rows:
                    writer.writerow([row[0], row[4], row[5], row[6], row[7]])
                writer.writerow([])
                
                # Performans verilerini yaz
                writer.writerow(['Performance Data'])
                writer.writerow(['Timestamp', 'FPS', 'Frame Time', 'Detection Time', 'Tracking Time', 'Memory Usage', 'CPU Usage', 'GPU Usage'])
                for row in performance_rows:
                    writer.writerow(row)
        
        self.logger.info(f"📊 Misyon verileri dışa aktarıldı: {filepath}")
        return str(filepath)
    
    def generate_report(self, mission_id: str) -> str:
        """Misyon raporu oluştur"""
        mission = self.get_mission_history(1)[0] if self.get_mission_history(1) else None
        
        if not mission:
            raise ValueError("Misyon bulunamadı")
        
        stats = self.get_target_statistics(mission_id)
        perf_stats = self.get_performance_statistics()
        
        report = f"""
# İHA Tank Tespit Sistemi - Misyon Raporu

## Misyon Bilgileri
- **Misyon ID**: {mission.mission_id}
- **Başlangıç**: {datetime.fromtimestamp(mission.start_time).strftime('%Y-%m-%d %H:%M:%S')}
- **Süre**: {mission.duration:.1f} saniye
- **Durum**: {mission.mission_status}
- **Tehdit Seviyesi**: {mission.threat_level}

## Hedef İstatistikleri
- **Tespit Edilen Hedefler**: {mission.targets_detected}
- **Aktif Hedefler**: {mission.targets_engaged}
- **Yok Edilen Hedefler**: {mission.targets_destroyed}
- **Ortalama Kamuflaj Skoru**: {stats['avg_camouflage_score']:.2f}
- **Ortalama Öncelik**: {stats['avg_priority']:.1f}

## Performans İstatistikleri
- **Ortalama FPS**: {perf_stats['avg_fps']:.1f}
- **Ortalama Frame Süresi**: {perf_stats['avg_frame_time']:.3f} saniye
- **Ortalama Bellek Kullanımı**: {perf_stats['avg_memory_usage']:.1f}%
- **Ortalama CPU Kullanımı**: {perf_stats['avg_cpu_usage']:.1f}%

## Sistem Konfigürasyonu
```json
{json.dumps(mission.system_config, indent=2)}
```

## Performans Metrikleri
```json
{json.dumps(mission.performance_metrics, indent=2)}
```

---
Rapor Oluşturulma Tarihi: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        
        # Raporu dosyaya kaydet
        report_dir = self.data_dir / "reports"
        report_dir.mkdir(exist_ok=True)
        
        report_file = report_dir / f"mission_report_{mission_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        self.logger.info(f"📋 Misyon raporu oluşturuldu: {report_file}")
        return str(report_file)
    
    def cleanup_old_data(self, days: int = 30):
        """Eski verileri temizle"""
        cursor = self.conn.cursor()
        
        cutoff_time = time.time() - (days * 24 * 3600)
        
        # Eski performans verilerini sil
        cursor.execute('DELETE FROM performance WHERE timestamp < ?', (cutoff_time,))
        
        # Eski sistem loglarını sil
        cursor.execute('DELETE FROM system_logs WHERE timestamp < ?', (cutoff_time,))
        
        self.conn.commit()
        
        self.logger.info(f"🧹 {days} günden eski veriler temizlendi")
    
    def close(self):
        """Veritabanı bağlantısını kapat"""
        self.conn.close()

# Kullanım örneği
if __name__ == "__main__":
    data_manager = DataManager()
    
    # Test misyonu
    mission_id = data_manager.start_mission("test_video.mp4", "output.mp4", {"test": True})
    
    # Test hedefi
    target = TargetRecord(
        target_id=1,
        mission_id=mission_id,
        first_detected=time.time(),
        last_seen=time.time(),
        class_name="tank",
        status="ACTIVE",
        camouflage_score=0.3,
        priority=80,
        trajectory=[(100, 100), (110, 105)],
        engagement_history=[]
    )
    data_manager.save_target(target)
    
    # Misyonu sonlandır
    data_manager.end_mission(mission_id, {"fps": 30.0})
    
    # Rapor oluştur
    report_path = data_manager.generate_report(mission_id)
    print(f"Rapor oluşturuldu: {report_path}")
    
    data_manager.close()
    print("✅ Veri yönetimi sistemi hazır!")
