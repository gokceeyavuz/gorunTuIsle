import cv2
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

class AdvancedCamouflageDetector:
    def __init__(self):
        self.camouflage_patterns = {
            'digital_camo': {
                'colors': [(35, 25, 25), (85, 255, 255)],  # Yeşil tonları
                'texture_threshold': 0.3,
                'pattern_complexity': 0.4
            },
            'desert_camo': {
                'colors': [(10, 50, 20), (25, 255, 200)],  # Kahverengi tonları
                'texture_threshold': 0.25,
                'pattern_complexity': 0.35
            },
            'urban_camo': {
                'colors': [(0, 0, 30), (180, 30, 200)],  # Gri tonları
                'texture_threshold': 0.4,
                'pattern_complexity': 0.5
            }
        }
    
    def detect_texture_patterns(self, img):
        """Doku analizi ile kamuflaj desenlerini tespit et"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Gabor filtreleri - farklı yönlerde doku analizi
        gabor_responses = []
        for angle in [0, 45, 90, 135]:
            kernel = cv2.getGaborKernel((21, 21), 5, np.radians(angle), 10, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
            gabor_responses.append(filtered)
        
        # Doku karmaşıklığı hesapla
        texture_complexity = np.std(gabor_responses)
        
        # Kenar yoğunluğu
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        return texture_complexity, edge_density
    
    def analyze_color_distribution(self, img):
        """Renk dağılımı analizi"""
        # HSV renk uzayına çevir
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Renk histogramı
        hist_h = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [256], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [256], [0, 256])
        
        # Renk çeşitliliği
        color_diversity = np.std(hist_h) + np.std(hist_s) + np.std(hist_v)
        
        # K-means ile dominant renkleri bul
        data = img.reshape((-1, 3))
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        kmeans.fit(data)
        
        # Kamuflaj renklerine benzerlik
        camouflage_similarity = self.calculate_camouflage_similarity(kmeans.cluster_centers_)
        
        return color_diversity, camouflage_similarity
    
    def calculate_camouflage_similarity(self, colors):
        """Renklerin kamuflaj renklerine benzerliğini hesapla"""
        total_similarity = 0
        
        for camo_type, params in self.camouflage_patterns.items():
            lower, upper = params['colors']
            similarity = 0
            
            for color in colors:
                # HSV'ye çevir
                color_bgr = np.uint8([[color]])
                color_hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)[0][0]
                
                # Renk aralığında mı kontrol et
                if (lower[0] <= color_hsv[0] <= upper[0] and
                    lower[1] <= color_hsv[1] <= upper[1] and
                    lower[2] <= color_hsv[2] <= upper[2]):
                    similarity += 1
            
            total_similarity += similarity / len(colors)
        
        return total_similarity / len(self.camouflage_patterns)
    
    def detect_pattern_regularity(self, img):
        """Desen düzenliliği analizi"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Fourier dönüşümü ile desen analizi
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log(np.abs(f_shift) + 1)
        
        # Düzenli desenler (kamuflaj) genellikle belirli frekanslarda yoğunlaşır
        center_y, center_x = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
        
        # Merkez çevresindeki enerji dağılımı
        energy_distribution = []
        for radius in [10, 20, 30, 40]:
            mask = np.zeros_like(magnitude_spectrum)
            cv2.circle(mask, (center_x, center_y), radius, 1, -1)
            energy = np.sum(magnitude_spectrum * mask)
            energy_distribution.append(energy)
        
        # Düzenlilik skoru
        regularity_score = np.std(energy_distribution)
        
        return regularity_score
    
    def detect_digital_camouflage(self, img):
        """Dijital kamuflaj tespiti"""
        # Doku analizi
        texture_complexity, edge_density = self.detect_texture_patterns(img)
        
        # Renk analizi
        color_diversity, camouflage_similarity = self.analyze_color_distribution(img)
        
        # Desen analizi
        regularity_score = self.detect_pattern_regularity(img)
        
        # Kamuflaj skoru hesapla
        camouflage_score = (
            texture_complexity * 0.3 +
            edge_density * 0.25 +
            camouflage_similarity * 0.3 +
            (1 - regularity_score) * 0.15  # Düzensiz desenler kamuflaj işareti
        )
        
        # Kamuflaj tespiti
        is_camouflaged = camouflage_score > 0.4
        
        return {
            'is_camouflaged': is_camouflaged,
            'camouflage_score': camouflage_score,
            'texture_complexity': texture_complexity,
            'edge_density': edge_density,
            'color_similarity': camouflage_similarity,
            'regularity_score': regularity_score
        }
    
    def visualize_detection(self, img, detection_result, x, y, w, h):
        """Tespit sonuçlarını görselleştir"""
        # Kamuflaj analiz sonuçları
        result = detection_result
        
        # Tank bölgesini vurgula
        if result['is_camouflaged']:
            color = (0, 0, 255)  # Kırmızı - kamuflajlı
            status = "CAMOUFLAGED"
        else:
            color = (0, 255, 0)  # Yeşil - hedef
            status = "TARGET"
        
        # Çerçeve çiz
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
        
        # Durum metni
        text = f"{status} - Score: {result['camouflage_score']:.2f}"
        cv2.putText(img, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Detaylı bilgiler
        details = [
            f"Texture: {result['texture_complexity']:.2f}",
            f"Edges: {result['edge_density']:.2f}",
            f"Color: {result['color_similarity']:.2f}",
            f"Pattern: {result['regularity_score']:.2f}"
        ]
        
        for i, detail in enumerate(details):
            cv2.putText(img, detail, (x, y + h + 20 + i * 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return img

# Test fonksiyonu
def test_camouflage_detector():
    """Kamuflaj tespit sistemini test et"""
    detector = AdvancedCamouflageDetector()
    
    # Test resmi yükle
    test_img = cv2.imread("test_tank.jpg")
    if test_img is None:
        print("❌ Test resmi bulunamadı")
        return
    
    # Kamuflaj tespiti
    result = detector.detect_digital_camouflage(test_img)
    
    print("🔍 Kamuflaj Tespit Sonuçları:")
    print(f"   Kamuflajlı: {result['is_camouflaged']}")
    print(f"   Skor: {result['camouflage_score']:.3f}")
    print(f"   Doku Karmaşıklığı: {result['texture_complexity']:.3f}")
    print(f"   Kenar Yoğunluğu: {result['edge_density']:.3f}")
    print(f"   Renk Benzerliği: {result['color_similarity']:.3f}")
    print(f"   Desen Düzenliliği: {result['regularity_score']:.3f}")

if __name__ == "__main__":
    test_camouflage_detector()
