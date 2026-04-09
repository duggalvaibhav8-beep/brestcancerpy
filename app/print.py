from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from datetime import datetime
import io


def generate_report(input_data, prediction, probabilities, logo_path="assets/logo.png"):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    # ---- Header ----
    if logo_path:
        try:
            c.drawImage(logo_path, 40, height - 80, width=60, height=60, mask='auto')
        except:
            pass  # Skip logo if not found

    c.setFont("Helvetica-Bold", 18)
    c.drawString(120, height - 50, "Breast Cancer Prediction Report")
    c.setFont("Helvetica", 10)
    c.drawString(120, height - 65, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ---- Prediction Summary ----
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, height - 120, "Prediction Result:")

    result_text = "Malignant" if prediction == 1 else "Benign"
    color_rgb = (1, 0, 0) if prediction == 1 else (0, 0.6, 0)
    c.setFillColorRGB(*color_rgb)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(200, height - 120, result_text)
    c.setFillColorRGB(0, 0, 0)

    c.setFont("Helvetica", 11)
    c.drawString(40, height - 150, f"Probability of Benign: {probabilities[0]:.2f}")
    c.drawString(40, height - 165, f"Probability of Malignant: {probabilities[1]:.2f}")

    # ---- Input Data Section ----
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, height - 200, "Input Parameters:")
    c.setFont("Helvetica", 9)

    y = height - 220
    for key, value in input_data.items():
        c.drawString(60, y, f"{key}: {value:.2f}")
        y -= 12
        if y < 60:
            c.showPage()
            y = height - 60

    # ---- Footer ----
    c.setFont("Helvetica-Oblique", 10)
    c.setFillColorRGB(0.3, 0.3, 0.3)
    c.drawString(40, 40, "Note: This AI-assisted report is for research and educational purposes only, not a medical diagnosis.")

    c.save()
    buffer.seek(0)
    return buffer
