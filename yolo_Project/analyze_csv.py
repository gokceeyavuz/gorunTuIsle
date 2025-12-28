import csv
import json
from pathlib import Path

def analyze_csv():
    csv_path = Path('image-innovators/random_submission.csv')
    
    class_ids = set()
    rows = []
    
    with open(csv_path, 'r') as f:
        lines = f.readlines()
        
    print(f"Total lines: {len(lines)}")
    
    for i, line in enumerate(lines[1:]): # Skip header
        parts = line.strip().split(';')
        if not parts: continue
        
        # Last element is presumably class_id
        c_id = parts[-1]
        class_ids.add(c_id)
        
        if i < 5:
            print(f"Line {i}: {line.strip()}")
            
    print(f"\nUnique Class IDs found: {class_ids}")
    
    if len(class_ids) == 1 and '0' in class_ids:
        print("⚠️ WARNING: All class IDs are 0!")
    
if __name__ == "__main__":
    analyze_csv()
