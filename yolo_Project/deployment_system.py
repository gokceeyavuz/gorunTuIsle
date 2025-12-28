#!/usr/bin/env python3
"""
Dağıtım ve Konfigürasyon Sistemi
Sistem kurulumu, konfigürasyon yönetimi ve dağıtım araçları
"""

import os
import sys
import json
import subprocess
import platform
import shutil
from pathlib import Path
from typing import Dict, List, Optional
import logging

class DeploymentSystem:
    def __init__(self, project_root: str = "."):
        self.project_root = Path(project_root)
        self.system_info = self.get_system_info()
        self.requirements = self.load_requirements()
        
        # Loglama
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def get_system_info(self) -> Dict:
        """Sistem bilgilerini al"""
        return {
            'platform': platform.system(),
            'platform_version': platform.version(),
            'architecture': platform.machine(),
            'python_version': sys.version,
            'python_executable': sys.executable
        }
    
    def load_requirements(self) -> List[str]:
        """Gereksinimleri yükle"""
        requirements_file = self.project_root / "requirements.txt"
        
        if requirements_file.exists():
            with open(requirements_file, 'r') as f:
                return [line.strip() for line in f.readlines() if line.strip() and not line.startswith('#')]
        else:
            return [
                "opencv-python>=4.5.0",
                "numpy>=1.19.0",
                "scipy>=1.7.0",
                "scikit-learn>=1.0.0",
                "matplotlib>=3.3.0",
                "ultralytics>=8.0.0",
                "tensorflow>=2.8.0",
                "psutil>=5.8.0",
                "GPUtil>=1.4.0"
            ]
    
    def check_dependencies(self) -> Dict[str, bool]:
        """Bağımlılıkları kontrol et"""
        dependencies = {}
        
        for package in self.requirements:
            package_name = package.split('>=')[0].split('==')[0]
            try:
                __import__(package_name.replace('-', '_'))
                dependencies[package_name] = True
            except ImportError:
                dependencies[package_name] = False
        
        return dependencies
    
    def install_dependencies(self, force: bool = False) -> bool:
        """Bağımlılıkları yükle"""
        missing_deps = [pkg for pkg, installed in self.check_dependencies().items() if not installed]
        
        if not missing_deps and not force:
            self.logger.info("✅ Tüm bağımlılıklar yüklü")
            return True
        
        if missing_deps:
            self.logger.info(f"📦 Eksik bağımlılıklar: {', '.join(missing_deps)}")
        
        try:
            # pip ile yükle
            cmd = [sys.executable, "-m", "pip", "install"] + self.requirements
            
            if force:
                cmd.append("--force-reinstall")
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                self.logger.info("✅ Bağımlılıklar başarıyla yüklendi")
                return True
            else:
                self.logger.error(f"❌ Bağımlılık yükleme hatası: {result.stderr}")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ Bağımlılık yükleme hatası: {e}")
            return False
    
    def create_directories(self):
        """Gerekli dizinleri oluştur"""
        directories = [
            "data",
            "data/logs",
            "data/exports",
            "data/reports",
            "models",
            "config",
            "output",
            "temp"
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"📁 Dizin oluşturuldu: {directory}")
    
    def setup_config_files(self):
        """Konfigürasyon dosyalarını kur"""
        # Ana konfigürasyon
        config_file = self.project_root / "config.json"
        if not config_file.exists():
            default_config = {
                "yolo": {
                    "model_path": "yolov8n.pt",
                    "confidence_threshold": 0.6,
                    "iou_threshold": 0.4,
                    "max_detections": 100,
                    "input_size": [640, 640],
                    "gpu_enabled": True
                },
                "camouflage": {
                    "detection_threshold": 0.4,
                    "texture_analysis": True,
                    "color_analysis": True,
                    "pattern_analysis": True,
                    "gabor_filters": True,
                    "fourier_analysis": True,
                    "machine_learning": True
                },
                "tracking": {
                    "max_disappeared": 30,
                    "max_distance": 100,
                    "min_hits": 3,
                    "tracking_algorithm": "kalman",
                    "prediction_frames": 5
                },
                "ui": {
                    "hud_enabled": True,
                    "radar_enabled": True,
                    "threat_warnings": True,
                    "mission_clock": True,
                    "target_trajectories": True,
                    "performance_metrics": True,
                    "color_scheme": "military_green"
                },
                "performance": {
                    "target_fps": 30,
                    "processing_threads": 2,
                    "gpu_enabled": True,
                    "memory_optimization": True,
                    "batch_processing": False
                },
                "logging": {
                    "level": "INFO",
                    "file_enabled": True,
                    "console_enabled": True,
                    "max_file_size": "10MB",
                    "backup_count": 5
                },
                "mission": {
                    "auto_engage": False,
                    "engagement_range": 1000,
                    "threat_assessment": True,
                    "target_prioritization": True,
                    "mission_recording": True
                },
                "alerts": {
                    "high_threat_sound": True,
                    "target_acquired_sound": True,
                    "system_status_alerts": True,
                    "email_notifications": False,
                    "webhook_url": ""
                }
            }
            
            with open(config_file, 'w') as f:
                json.dump(default_config, f, indent=4)
            
            self.logger.info("📋 Konfigürasyon dosyası oluşturuldu")
        
        # Logging konfigürasyonu
        logging_config = self.project_root / "config" / "logging.json"
        logging_config.parent.mkdir(exist_ok=True)
        
        if not logging_config.exists():
            default_logging = {
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {
                    "standard": {
                        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                    },
                    "detailed": {
                        "format": "%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s"
                    }
                },
                "handlers": {
                    "default": {
                        "level": "INFO",
                        "formatter": "standard",
                        "class": "logging.StreamHandler"
                    },
                    "file": {
                        "level": "DEBUG",
                        "formatter": "detailed",
                        "class": "logging.handlers.RotatingFileHandler",
                        "filename": "data/logs/tank_detection.log",
                        "maxBytes": 10485760,
                        "backupCount": 5
                    }
                },
                "loggers": {
                    "": {
                        "handlers": ["default", "file"],
                        "level": "DEBUG",
                        "propagate": False
                    }
                }
            }
            
            with open(logging_config, 'w') as f:
            self.logger.info("📁 Kamuflaj tespit modeli placeholder'ı oluşturuldu")
    
    def create_launcher_scripts(self):
        """Başlatma scriptleri oluştur"""
        # Windows batch dosyası
        if self.system_info['platform'] == 'Windows':
            launcher_bat = self.project_root / "run_tank_detection.bat"
            with open(launcher_bat, 'w') as f:
                f.write(f"""@echo off
echo İHA Tank Tespit Sistemi Başlatılıyor...
cd /d "{self.project_root}"
python professional_tank_detection.py
pause
""")
            self.logger.info("📄 Windows başlatıcı oluşturuldu")
        
        # Linux/Mac shell script
        launcher_sh = self.project_root / "run_tank_detection.sh"
        with open(launcher_sh, 'w') as f:
            f.write(f"""#!/bin/bash
echo "İHA Tank Tespit Sistemi Başlatılıyor..."
cd "{self.project_root}"
python3 professional_tank_detection.py
""")
        
        # Executable yap
        os.chmod(launcher_sh, 0o755)
        self.logger.info("📄 Linux/Mac başlatıcı oluşturuldu")
    
    def create_desktop_shortcut(self):
        """Masaüstü kısayolu oluştur"""
        if self.system_info['platform'] == 'Windows':
            try:
                import winshell
                from win32com.client import Dispatch
                
                desktop = winshell.desktop()
                shortcut_path = os.path.join(desktop, "İHA Tank Tespit Sistemi.lnk")
                
                shell = Dispatch('WScript.Shell')
                shortcut = shell.CreateShortCut(shortcut_path)
                shortcut.Targetpath = str(self.project_root / "run_tank_detection.bat")
                shortcut.WorkingDirectory = str(self.project_root)
                shortcut.IconLocation = str(self.project_root / "assets" / "icon.ico")
                shortcut.save()
                
                self.logger.info("🖥️ Masaüstü kısayolu oluşturuldu")
            except ImportError:
                self.logger.warning("⚠️ Masaüstü kısayolu oluşturulamadı (winshell gerekli)")
    
    def run_system_test(self) -> bool:
        """Sistem testini çalıştır"""
        try:
            # Test scriptini çalıştır
            test_script = self.project_root / "test_system.py"
            if test_script.exists():
                result = subprocess.run([sys.executable, str(test_script)], 
                                      capture_output=True, text=True)
                
                if result.returncode == 0:
                    self.logger.info("✅ Sistem testi başarılı")
                    return True
                else:
                    self.logger.error(f"❌ Sistem testi başarısız: {result.stderr}")
                    return False
            else:
                self.logger.warning("⚠️ Test scripti bulunamadı")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ Sistem testi hatası: {e}")
            return False
    
    def create_installer_script(self):
        """Kurulum scripti oluştur"""
        installer_content = f"""#!/usr/bin/env python3
\"\"\"
İHA Tank Tespit Sistemi - Otomatik Kurulum
\"\"\"

import sys
import os
from pathlib import Path

# Proje dizinini bul
project_root = Path(__file__).parent

# Deployment sistemini import et
sys.path.append(str(project_root))
from deployment_system import DeploymentSystem

def main():
    print("🚀 İHA Tank Tespit Sistemi - Otomatik Kurulum")
    print("=" * 50)
    
    # Deployment sistemini başlat
    deployer = DeploymentSystem(str(project_root))
    
    print("📋 Sistem bilgileri:")
    for key, value in deployer.system_info.items():
        print(f"   {key}: {value}")
    
    print("\\n🔧 Kurulum adımları:")
    
    # 1. Dizinleri oluştur
    print("1. Dizinler oluşturuluyor...")
    deployer.create_directories()
    
    # 2. Konfigürasyon dosyalarını kur
    print("2. Konfigürasyon dosyaları kuruluyor...")
    deployer.setup_config_files()
    
    # 3. Bağımlılıkları yükle
    print("3. Bağımlılıklar yükleniyor...")
    if not deployer.install_dependencies():
        print("❌ Bağımlılık yükleme başarısız!")
        return False
    
    # 4. Modelleri indir
    print("4. AI modelleri indiriliyor...")
    deployer.download_models()
    
    # 5. Başlatıcı scriptleri oluştur
    print("5. Başlatıcı scriptleri oluşturuluyor...")
    deployer.create_launcher_scripts()
    
    # 6. Masaüstü kısayolu oluştur
    print("6. Masaüstü kısayolu oluşturuluyor...")
    deployer.create_desktop_shortcut()
    
    # 7. Sistem testini çalıştır
    print("7. Sistem testi çalıştırılıyor...")
    if deployer.run_system_test():
        print("\\n✅ Kurulum başarıyla tamamlandı!")
        print("\\n🎯 Sistemi başlatmak için:")
        if os.name == 'nt':  # Windows
            print("   run_tank_detection.bat dosyasını çalıştırın")
        else:  # Linux/Mac
            print("   ./run_tank_detection.sh dosyasını çalıştırın")
        return True
    else:
        print("\\n⚠️ Kurulum tamamlandı ancak sistem testi başarısız!")
        print("   Lütfen hataları kontrol edin ve gerekli düzeltmeleri yapın.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
"""
        
        installer_file = self.project_root / "install.py"
        with open(installer_file, 'w', encoding='utf-8') as f:
            f.write(installer_content)
        
        self.logger.info("📄 Kurulum scripti oluşturuldu")
    
    def create_readme(self):
        """README dosyası oluştur"""
        readme_content = f"""# 🎯 İHA Tank Tespit Sistemi v2.0

Profesyonel İHA tank tespit ve kamuflaj filtreleme sistemi.

## 🚀 Hızlı Başlangıç

### Otomatik Kurulum
```bash
python install.py
```

### Manuel Kurulum
1. Bağımlılıkları yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

2. Sistemi çalıştırın:
   ```bash
   python professional_tank_detection.py
   ```

## 📋 Sistem Gereksinimleri

- Python 3.8+
- OpenCV 4.5+
- CUDA (opsiyonel, GPU için)
- 8GB+ RAM (önerilen)
- 2GB+ disk alanı

## 🎯 Özellikler

- **YOLO v8** entegrasyonu
- **Gelişmiş AI** algoritmaları
- **Gerçek zamanlı** performans
- **Profesyonel HUD** arayüzü
- **Veri yönetimi** sistemi
- **Otomatik dağıtım**

## 📁 Proje Yapısı

```
yolo_project/
├── professional_tank_detection.py  # Ana sistem
├── advanced_ai_algorithms.py       # AI algoritmaları
├── performance_optimizer.py        # Performans optimizasyonu
├── professional_ui.py             # Kullanıcı arayüzü
├── data_management.py             # Veri yönetimi
├── deployment_system.py           # Dağıtım sistemi
├── config.json                    # Konfigürasyon
├── requirements.txt               # Bağımlılıklar
├── install.py                     # Kurulum scripti
└── data/                          # Veri dizini
    ├── logs/                      # Log dosyaları
    ├── exports/                   # Dışa aktarılan veriler
    └── reports/                   # Misyon raporları
```

## 🔧 Konfigürasyon

`config.json` dosyasından sistem ayarlarını değiştirebilirsiniz:

- **YOLO ayarları**: Model yolu, güven eşiği
- **Kamuflaj tespiti**: Tespit algoritmaları
- **Performans**: FPS hedefi, thread sayısı
- **UI**: Tema, efektler
- **Misyon**: Otomatik saldırı, tehdit değerlendirmesi

## 📊 Veri Yönetimi

Sistem otomatik olarak:
- Misyon verilerini kaydeder
- Hedef takibini yapar
- Performans metriklerini toplar
- Raporlar oluşturur

## 🎮 Kullanım

1. **Test videosu oluşturun**:
   ```bash
   python create_test_video.py
   ```

2. **Sistemi çalıştırın**:
   ```bash
   python professional_tank_detection.py
   ```

3. **Sonuçları görüntüleyin**:
   - Çıkış videosu: `professional_tank_detection_result.mp4`
   - Misyon raporu: `data/reports/`

## 🐛 Sorun Giderme

### Yaygın Hatalar

1. **GPU bulunamadı**: CPU modunda çalışır
2. **Model indirilemedi**: Manuel indirme gerekebilir
3. **Bellek hatası**: Performans modunu düşürün

### Log Dosyaları

- Sistem logları: `data/logs/tank_detection.log`
- Performans logları: `data/logs/performance.log`

## 📈 Performans

- **Hedef FPS**: 30
- **Gecikme**: <100ms
- **Doğruluk**: %90+
- **Bellek kullanımı**: <2GB

## 🤝 Katkıda Bulunma

1. Fork yapın
2. Feature branch oluşturun
3. Değişikliklerinizi commit edin
4. Pull request oluşturun

## 📄 Lisans

Bu proje eğitim ve araştırma amaçlıdır.

---

**🎯 İHA Tank Tespit Sistemi v2.0 - Profesyonel AI Destekli Tank Tespit ve Kamuflaj Filtreleme**
"""
        
        readme_file = self.project_root / "README.md"
        with open(readme_file, 'w', encoding='utf-8') as f:
            f.write(readme_content)
        
        self.logger.info("📄 README dosyası oluşturuldu")
    
    def deploy_system(self, full_install: bool = True) -> bool:
        """Sistemi dağıt"""
        self.logger.info("🚀 İHA Tank Tespit Sistemi dağıtımı başlatılıyor...")
        
        try:
            # 1. Dizinleri oluştur
            self.create_directories()
            
            # 2. Konfigürasyon dosyalarını kur
            self.setup_config_files()
            
            # 3. Bağımlılıkları yükle
            if not self.install_dependencies():
                return False
            
            # 4. Modelleri indir
            self.download_models()
            
            # 5. Başlatıcı scriptleri oluştur
            self.create_launcher_scripts()
            
            # 6. Masaüstü kısayolu oluştur
            self.create_desktop_shortcut()
            
            # 7. Kurulum scripti oluştur
            self.create_installer_script()
            
            # 8. README oluştur
            self.create_readme()
            
            # 9. Sistem testini çalıştır
            if full_install:
                if not self.run_system_test():
                    self.logger.warning("⚠️ Sistem testi başarısız, ancak kurulum tamamlandı")
                    return False
            
            self.logger.info("✅ Sistem başarıyla dağıtıldı!")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Dağıtım hatası: {e}")
            return False

# Kullanım örneği
if __name__ == "__main__":
    deployer = DeploymentSystem()
    
    print("🎯 İHA Tank Tespit Sistemi - Dağıtım Sistemi")
    print("=" * 50)
    
    # Sistem bilgilerini göster
    print("📋 Sistem Bilgileri:")
    for key, value in deployer.system_info.items():
        print(f"   {key}: {value}")
    
    # Bağımlılıkları kontrol et
    print("\\n🔍 Bağımlılık Kontrolü:")
    deps = deployer.check_dependencies()
    for pkg, installed in deps.items():
        status = "✅" if installed else "❌"
        print(f"   {status} {pkg}")
    
    # Sistemi dağıt
    print("\\n🚀 Sistem Dağıtımı:")
    success = deployer.deploy_system()
    
    if success:
        print("\\n✅ Dağıtım başarıyla tamamlandı!")
        print("\\n🎯 Sistemi başlatmak için:")
        print("   python professional_tank_detection.py")
    else:
        print("\\n❌ Dağıtım başarısız!")
        print("   Lütfen hataları kontrol edin.")

