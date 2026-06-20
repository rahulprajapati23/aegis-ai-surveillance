"""License plate recognizer."""

import easyocr
import cv2

class LicensePlateRecognizer:
    def __init__(self, db_path: str):
        self.db_path = db_path
        # Initialize easyocr reader lazily or in init
        try:
            self.reader = easyocr.Reader(['en'], gpu=True)
        except Exception as e:
            print(f"Failed to load easyocr with GPU, falling back to CPU. {e}")
            try:
                self.reader = easyocr.Reader(['en'], gpu=False)
            except:
                self.reader = None

    def _clean_plate(self, text: str) -> str:
        """Clean and validate Indian license plate format."""
        import re
        
        # Remove whitespace and special chars
        text = re.sub(r'[^A-Z0-9]', '', text.upper())
        if len(text) < 8 or len(text) > 10:
            return ""
            
        # Common OCR mistakes
        char_map = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}
        num_map = {'O': '0', 'I': '1', 'S': '5', 'B': '8', 'A': '4', 'Z': '2'}
        
        def fix_chars(s, is_num):
            mapping = num_map if is_num else char_map
            return ''.join(mapping.get(c, c) for c in s)
            
        # Try to fix based on standard format: AA 11 BB 2222
        # First 2 must be letters
        p1 = fix_chars(text[:2], is_num=False)
        # Next 1 or 2 are numbers
        p2 = ""
        rest = text[2:]
        if len(rest) >= 2 and rest[:2].isdigit() or (len(rest) >= 2 and rest[1] in num_map):
            p2 = fix_chars(rest[:2], is_num=True)
            rest = rest[2:]
        elif len(rest) >= 1:
            p2 = fix_chars(rest[:1], is_num=True)
            rest = rest[1:]
            
        # Last 4 must be numbers
        p4 = fix_chars(rest[-4:], is_num=True) if len(rest) >= 4 else ""
        # Middle 1-2 must be letters
        p3 = fix_chars(rest[:-4], is_num=False) if len(rest) > 4 else ""
        
        cleaned = p1 + p2 + p3 + p4
        
        # Validate against standard Indian plate regex (e.g. MH12AB1234, RJ14C1111)
        if re.match(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{4}$', cleaned):
            return cleaned
            
        return ""

    def recognize(self, frame, bbox) -> str:
        """Crop plate and run OCR."""
        if not self.reader:
            return "PLATE READ FAILED"
            
        try:
            x1, y1 = int(bbox.left), int(bbox.top)
            x2, y2 = int(bbox.right), int(bbox.bottom)
            
            # Bound crop coords
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return "PLATE READ FAILED"
                
            crop = frame[y1:y2, x1:x2]
            
            results = self.reader.readtext(crop)
            if results:
                # Get the highest confidence read
                best_read = max(results, key=lambda x: x[2])
                if best_read[2] > 0.4:
                    raw_text = best_read[1]
                    cleaned = self._clean_plate(raw_text)
                    if cleaned:
                        return cleaned
        except Exception as e:
            pass
            
        return "PLATE READ FAILED"

