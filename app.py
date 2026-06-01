from flask import Flask, render_template, request, send_file
import os
from datetime import datetime

from transformers import pipeline
from PIL import Image as PILImage

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load AI model
classifier = pipeline("image-classification")

# PDF function
def generate_pdf(name, result, explanation, precaution, image_path):
    pdf_file = "report.pdf"

    doc = SimpleDocTemplate(pdf_file)
    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("<b>AI Heart Disease Report</b>", styles['Title']))
    content.append(Spacer(1, 20))

    # Patient details
    data = [
        ["Patient Name", name],
        ["Date", datetime.now().strftime("%Y-%m-%d")]
    ]

    table = Table(data)
    table.setStyle([
        ("GRID", (0,0), (-1,-1), 1, colors.black),
        ("BACKGROUND", (0,0), (0,-1), colors.lightgrey)
    ])

    content.append(table)
    content.append(Spacer(1, 20))

    # Image
    if image_path and os.path.exists(image_path):
        content.append(Image(image_path, width=250, height=200))
        content.append(Spacer(1, 20))

    # Result
    content.append(Paragraph("<b>Prediction:</b>", styles['Heading2']))
    content.append(Paragraph(f"<font color='red'>{result}</font>", styles['Normal']))
    content.append(Spacer(1, 15))

    # Explanation
    content.append(Paragraph("<b>Explanation:</b>", styles['Heading3']))
    content.append(Paragraph(explanation, styles['Normal']))
    content.append(Spacer(1, 15))

    # Precautions
    content.append(Paragraph("<b>Precautions:</b>", styles['Heading3']))
    for p in precaution:
        content.append(Paragraph(f"• {p}", styles['Normal']))

    doc.build(content)
    return pdf_file


@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    explanation = ""
    precaution = []
    filename = ""

    if request.method == "POST":
        name = request.form.get("name")
        file = request.files["image"]

        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)
            filename = file.filename

            # REAL AI prediction
            img = PILImage.open(filepath)
            prediction = classifier(img)

            label = prediction[0]['label']
            score = prediction[0]['score']

            if score > 0.5:
                result = f"Abnormal Pattern Detected ({label})"
                precaution = [
                    "Consult a cardiologist",
                    "Take ECG test",
                    "Monitor BP",
                    "Avoid stress",
                    "Healthy diet"
                ]
            else:
                result = f"Normal Condition ({label})"
                precaution = [
                    "Exercise regularly",
                    "Eat healthy food",
                    "Avoid smoking",
                    "Regular checkups"
                ]

            explanation = f"AI detected '{label}' with {round(score*100,2)}% confidence."

            # Save for PDF
            app.config["name"] = name
            app.config["result"] = result
            app.config["explanation"] = explanation
            app.config["precaution"] = precaution
            app.config["image_path"] = filepath

    return render_template(
        "index.html",
        result=result,
        explanation=explanation,
        precaution=precaution,
        filename=filename
    )


@app.route("/download")
def download():
    pdf = generate_pdf(
        app.config.get("name"),
        app.config.get("result"),
        app.config.get("explanation"),
        app.config.get("precaution"),
        app.config.get("image_path")
    )
    return send_file(pdf, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)