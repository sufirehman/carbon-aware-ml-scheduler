from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


def generate_report(savings, best, run_now, source="live"):
    """savings is measured against run_now (starting immediately)."""
    file = "carbon_report.pdf"
    doc = SimpleDocTemplate(file)

    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("Carbon-Aware ML Training Report", styles["Title"]))
    content.append(Spacer(1, 12))

    content.append(Paragraph(f"Carbon savings vs running now: {savings:.2f}%", styles["Normal"]))
    content.append(Paragraph(f"Chosen window average intensity: {best['avg_carbon']:.1f} gCO2/kWh", styles["Normal"]))
    content.append(Paragraph(f"Run-now average intensity: {run_now['avg_carbon']:.1f} gCO2/kWh", styles["Normal"]))
    content.append(Paragraph(f"Signal: average carbon intensity (NESO), {source} data", styles["Normal"]))

    doc.build(content)
    return file
