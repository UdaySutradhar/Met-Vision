import cv2
import numpy as np
import matplotlib.pyplot as plt

class GrainAnalyzer:
    def __init__(self, image_path, calibration_factor=1.0):
        """
        calibration_factor: microns per pixel (depends on microscope magnification)
        """
        self.image_path = image_path
        self.calibration = calibration_factor
        self.original_image = None
        self.processed_image = None
        self.grains = []

    def load_and_preprocess(self):
        # 1. Load Image
        self.original_image = cv2.imread(self.image_path)
        if self.original_image is None:
            raise ValueError("Image not found.")
        
        # 2. Convert to Grayscale
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        
        # 3. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # This helps reveal grain boundaries in unevenly lit images
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # 4. Gaussian Blur to reduce noise (scratches/dust)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
        
        # 5. Otsu's Thresholding (Automatic binary separation)
        _, self.processed_image = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        
        # 6. Morphological Operations to close gaps in boundaries
        kernel = np.ones((3,3), np.uint8)
        self.processed_image = cv2.morphologyEx(
            self.processed_image, cv2.MORPH_CLOSE, kernel, iterations=2
        )

    def analyze_grains(self):
        # Find contours (the grains)
        contours, _ = cv2.findContours(
            self.processed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter out extremely small noise (e.g., area < 50 pixels)
        self.grains = [c for c in contours if cv2.contourArea(c) > 50]
        
        return len(self.grains)

    def calculate_astm_size(self):
        """
        Calculates ASTM Grain Size Number (G) roughly based on Area.
        Note: Real ASTM E112 uses intercept method, this is an area-based approximation.
        """
        if len(self.grains) == 0:
            return 0
            
        # Average Area in Pixels
        areas = [cv2.contourArea(c) for c in self.grains]
        avg_area_pixels = np.mean(areas)
        
        # Convert to real units (microns^2)
        avg_area_microns = avg_area_pixels * (self.calibration ** 2)
        
        # Approximate G = -3.322 * log10(Area_in_mm2) - 2.95 (simplified formula)
        # Converting microns to mm
        avg_area_mm = avg_area_microns / 1e6
        
        if avg_area_mm > 0:
            ASTM_G = -3.322 * np.log10(avg_area_mm) - 2.95
        else:
            ASTM_G = 0
            
        return ASTM_G, avg_area_microns

    def visualize_results(self):
        # Draw contours on original image
        output_img = self.original_image.copy()
        cv2.drawContours(output_img, self.grains, -1, (0, 255, 0), 2)
        
        # Display
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.title("Processed Binary (Boundaries)")
        plt.imshow(self.processed_image, cmap='gray')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title(f"Detected Grains: {len(self.grains)}")
        plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()

# --- Example Usage ---
if __name__ == "__main__":
    # You need a sample image named 'microstructure.jpg' in the same folder
    # For now, this is a placeholder path
    try:
        # Example calibration: 1 pixel = 2 microns
        analyzer = GrainAnalyzer("microstructure.jpg", calibration_factor=2.0) 
        analyzer.load_and_preprocess()
        count = analyzer.analyze_grains()
        astm, avg_area = analyzer.calculate_astm_size()
        
        print(f"--- Analysis Results ---")
        print(f"Grain Count: {count}")
        print(f"Avg Grain Area: {avg_area:.2f} sq. microns")
        print(f"Estimated ASTM Size (G): {astm:.2f}")
        
        analyzer.visualize_results()
        
    except Exception as e:
        print(f"Error: {e}")
        print("Please ensure you have an image file named 'microstructure.jpg' in the directory.")
