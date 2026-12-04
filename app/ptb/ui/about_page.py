"""About the model: benchmark, how it works, important proteins, limitations."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QTextBrowser, QVBoxLayout, QWidget

from ..charts import importance_figure
from .widgets import ChartCanvas, card, page_header


class AboutPage(QWidget):
    def __init__(self, model):
        super().__init__()
        m, b = model.meta, model.meta["benchmark"]
        root = QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        root.addWidget(page_header("About the model", "What the model is, how well it works, and its limits."))
        row = QHBoxLayout(); row.setSpacing(12)

        f1, l1 = card()
        tb = QTextBrowser(); tb.setOpenExternalLinks(True)
        tb.setHtml(f"""
<h3 style="color:#0f766e">How well does it work?</h3>
<p>Tested with the DREAM challenge protocol ({b['protocol']}) on women the model had not seen:</p>
<table cellpadding="5" cellspacing="0" style="border:1px solid #e2e8f0">
<tr style="background:#f1f5f9"><th align="left">Method</th><th>AUROC</th></tr>
<tr><td>Published winning method (Tarca et al. 2021)</td><td align="center">{b['paper_auroc']}</td></tr>
<tr><td>Published method re-run by us on the same splits</td><td align="center">{b['team1_rerun']}</td></tr>
<tr><td><b>Our model</b></td><td align="center"><b>{b['ours_auroc']}</b> (95% CI {b['ours_ci']})</td></tr></table>
<p>Accuracy <b>{b['accuracy']}</b> · sensitivity <b>{b['sensitivity']}</b> · specificity <b>{b['specificity']}</b></p>
<h3 style="color:#0f766e">How does it work?</h3>
<ol>
<li><b>Input:</b> 50 maternal plasma proteins (SomaLogic, log2) from one blood sample at 27–33 weeks.</li>
<li><b>Standardise</b> each protein with the training women's mean and SD.</li>
<li><b>Two tree models</b>, Random Forest and Extra Trees (500 trees each), each give a probability of sPTD.</li>
<li><b>Scale-corrected ensemble:</b> each probability is z-scored against that model's out-of-fold training scores, then averaged into the <b>risk score</b>.</li>
<li><b>Decision:</b> a risk score above the threshold (Youden's J on training data) means <i>higher risk</i>.</li>
<li><b>Explanation:</b> exact TreeSHAP splits the risk score into per-protein contributions.</li>
</ol>
<h3 style="color:#0f766e">Limitations</h3>
<ul>
<li>Small study: {m['n_train']} training women ({m['n_train_sptd']} sPTD) from one US hospital (Detroit). Not validated in Indian or other populations.</li>
<li>The cohort is enriched for preterm births ({model.base_rate:.0%}), so the model probability is not a population risk.</li>
<li>Spontaneous preterm delivery vs term only; blood at 27–33 weeks; SomaLogic platform values.</li>
<li>SHAP shows what the model relies on, not what causes preterm birth.</li>
</ul>
<p style="color:#b91c1c"><b>Research prototype, not a medical device and not for clinical decisions.</b></p>
<p style="color:#64748b; font-size:11px">Data: {m['dataset']}. Model built {m['created']} (scikit-learn {m['sklearn']}).</p>
""")
        l1.addWidget(tb)
        f2, l2 = card()
        canvas = ChartCanvas(6.0, 5.4)
        importance_figure(model.proteins, model.labels, fig=canvas.figure); canvas.draw()
        l2.addWidget(canvas, 1)
        row.addWidget(f1, 1); row.addWidget(f2, 1)
        root.addLayout(row, 1)
