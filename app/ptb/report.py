"""PDF report for one assessment, built with Qt (QTextDocument -> QPdfWriter); no extra PDF library needed."""
from datetime import datetime
from html import escape

from PySide6.QtCore import QMarginsF, QUrl
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument

from .charts import figure_png, shap_figure


def write_pdf_report(path, model, result, patient_id, notes="", ga_sample=None, created_at=None):
    created_at = created_at or datetime.now().isoformat(timespec="seconds")
    verdict = "HIGHER RISK of spontaneous preterm delivery" if result.high_risk else "LOWER RISK of spontaneous preterm delivery"
    colour = "#c0392b" if result.high_risk else "#2e86c1"
    b = model.meta["benchmark"]

    img = QImage.fromData(figure_png(shap_figure(result.contributions, n=12)))
    rows = "".join(
        f"<tr><td>{i + 1}</td><td><b>{escape(r.label)}</b><br><span style='color:#64748b'>{escape(r.name[:60])}</span></td>"
        f"<td align='right'>{r.value:.2f}</td><td align='right'>{r.p05:.2f} – {r.p95:.2f}</td>"
        f"<td align='right' style='color:{'#c0392b' if r.contribution > 0 else '#2e86c1'}'>{r.contribution:+.3f}</td></tr>"
        for i, r in enumerate(result.contributions.head(10).itertuples()))
    ga_txt = f"{ga_sample:.1f} weeks" if ga_sample else "not recorded"
    ga_warn = ("<p style='color:#b45309'><b>Note:</b> the model was built for blood drawn at 27–33 weeks; this sample is outside "
               "that window, so the result is less reliable.</p>") if ga_sample and not (27 <= ga_sample <= 33) else ""

    html = f"""
<html><body style="font-family:Helvetica,Arial; font-size:10pt; color:#1e293b">
<table width="100%"><tr>
 <td><span style="font-size:18pt; font-weight:bold; color:#0f766e">PTB Risk Assist</span><br>
     <span style="color:#64748b">Preterm birth risk assessment report</span></td>
 <td align="right" style="color:#64748b">Generated {datetime.now():%d %b %Y, %H:%M}</td></tr></table>
<hr>
<table cellpadding="3">
 <tr><td style="color:#64748b">Patient ID</td><td><b>{escape(patient_id)}</b></td></tr>
 <tr><td style="color:#64748b">Assessed on</td><td>{escape(created_at.replace('T', ' '))}</td></tr>
 <tr><td style="color:#64748b">Gestational age at blood draw</td><td>{ga_txt}</td></tr>
 <tr><td style="color:#64748b">Notes</td><td>{escape(notes) or '—'}</td></tr>
</table>
{ga_warn}
<h2 style="color:{colour}; margin-top:14px">{verdict}</h2>
<table cellpadding="4" style="background:#f1f5f9">
 <tr><td>Model probability of sPTD</td><td><b>{result.probability:.0%}</b></td>
     <td>Risk score</td><td><b>{result.risk_score:+.2f}</b></td>
     <td>Decision threshold</td><td><b>{model.threshold:+.2f}</b></td></tr></table>
<p style="color:#64748b; font-size:8.5pt">The model probability is relative to the study cohort, in which {model.base_rate:.0%} of
women delivered preterm; it is not a population risk.</p>
<h3>Why: proteins that drove this result (SHAP)</h3>
<p><img src="shap.png" width="900"></p>
<table width="100%" cellpadding="3" cellspacing="0" border="0" style="font-size:9pt">
 <tr style="background:#e2e8f0"><th>#</th><th align="left">Protein</th><th align="right">Level (log2)</th>
     <th align="right">Typical range (5–95%)</th><th align="right">Contribution</th></tr>
 {rows}
</table>
<h3>About the model</h3>
<p>Random Forest + Extra Trees ensemble on 50 maternal plasma proteins (SomaLogic), blood drawn at 27–33 weeks.
Trained on {model.meta['n_train']} women of the Detroit cohort (GEO GSE150167). Benchmark (DREAM challenge protocol):
AUROC <b>{b['ours_auroc']}</b> vs {b['paper_auroc']} for the published winning method; accuracy {b['accuracy']},
sensitivity {b['sensitivity']}, specificity {b['specificity']}.</p>
<p style="color:#b91c1c"><b>Research prototype — not a medical device and not for clinical decisions.</b>
Not validated outside the study population.</p>
</body></html>"""

    doc = QTextDocument()
    doc.addResource(QTextDocument.ImageResource, QUrl("shap.png"), img)
    doc.setHtml(html)
    writer = QPdfWriter(str(path))
    writer.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Portrait, QMarginsF(15, 15, 15, 15), QPageLayout.Millimeter))
    writer.setResolution(150)
    writer.setTitle(f"PTB risk report - {patient_id}")
    doc.setPageSize(writer.pageLayout().paintRectPixels(writer.resolution()).size().toSizeF())
    doc.print_(writer)
    return path
