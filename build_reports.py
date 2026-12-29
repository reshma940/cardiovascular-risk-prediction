"""Builds the DOCX report and PPTX deck. Results are read from real training output only."""
import json
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.util import Inches as I, Pt as P
import config as C

done = (C.RESULTS/"metrics.csv").exists()
PENDING = "Pending: run `python -m src.train` and then `python build_reports.py`. No values are stated until measured."
TITLE = "Explainable Ensemble Learning for Early Detection of Cardiovascular Risk"
S = [
("Abstract", "This project is an academic prototype that estimates the presence of heart disease from 13 clinical and demographic attributes. Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and XGBoost are compared, and SHAP explains global and individual predictions. A Streamlit dashboard presents the outputs. It is not a diagnostic device."),
("Introduction", "Cardiovascular diseases are a leading cause of death worldwide. Machine learning can combine several attributes into one estimate, but users need to see why a model produced it."),
("Problem statement", "Build a reproducible, leakage-free and explainable classifier that assigns a record to a Low, Moderate or High category."),
("Objectives", "Preprocess public data; train and compare five models; select one by cross-validated ROC-AUC; explain predictions with SHAP; deliver a web interface."),
("Existing system", "Conventional risk scores such as the Framingham general risk profile [8] use a small set of predictors in a fixed statistical form. They are clinically studied but model limited interactions."),
("Proposed system", "Scikit-learn pipelines join preprocessing and classifier, compare linear, tree and ensemble methods, and attach SHAP explanations. It has not been shown to outperform clinical risk scores."),
("Literature review", "Detrano et al. [1] studied a probability algorithm for coronary artery disease diagnosis using the source data. Breiman [3] introduced random forests; Friedman [4] gradient boosting; Chen and Guestrin [5] XGBoost. Weng et al. [7] reported that machine learning improved cardiovascular risk prediction on routine UK clinical records. Lundberg and Lee [6] proposed SHAP."),
("System architecture", "UCI data -> cleaning -> stratified split -> pipeline (impute, encode, scale) -> model training and cross-validation -> evaluation -> saved best model -> SHAP -> Streamlit dashboard."),
("Methodology", "An 80:20 stratified split with seed 42 is used. Five-fold cross-validation on the training part selects the model; the test part is used only for reporting. Hyperparameters are fixed, not tuned."),
("Dataset description", "UCI Heart Disease, Cleveland processed file [2], 303 instances, 13 predictors and target num (0 to 4), binarised as num > 0. Licensed CC BY 4.0. Predictors: " + ", ".join(C.LABELS.values()) + "."),
("Data preprocessing", "'?' is read as missing; duplicate rows are removed. Numeric features use median imputation and standardisation; categorical features use mode imputation and one-hot encoding. All are fitted on training folds only. Stratification preserves class proportions; no resampling is applied."),
("Algorithm explanations", "Logistic Regression maps a weighted sum through a sigmoid. A Decision Tree splits data by feature thresholds. Random Forest averages many trees built on bootstrap samples. Gradient Boosting adds shallow trees that correct earlier errors. XGBoost is a regularised, efficient form of boosting."),
("Implementation details", "Python with pandas, scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, Streamlit and Joblib. Modules in src/ cover preprocessing, training, evaluation, explanation and prediction. Bands: Low below 0.33, Moderate below 0.66, otherwise High."),
("SHAP explanations", "SHAP assigns each feature a contribution relative to the average prediction on a training background sample. A permutation explainer works with every model and reports effects on the original 13 features. Positive values raise the estimate. Contributions are not causal effects."),
("Advantages and limitations", "Advantages: reproducible, leakage-aware, explainable, easy to demonstrate. Limitations: small single-centre historical data, no external validation or calibration, illustrative bands, and diagnostic data that cannot establish early prediction."),
("Future enhancements", "Larger longitudinal cohorts, external validation, calibration, nested cross-validation for tuning, subgroup fairness analysis and clinician review."),
("Conclusion", "The prototype provides a complete, explainable workflow for comparing classifiers. Performance claims are limited to the measured results in this report, and clinical use would need further validation."),
]
REFS = [
"Detrano, R. et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. American Journal of Cardiology, 64(5), 304-310.",
"Janosi, A., Steinbrunn, W., Pfisterer, M. & Detrano, R. (1989). Heart Disease. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X",
"Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32.",
"Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics, 29(5), 1189-1232.",
"Chen, T. & Guestrin, C. (2016). XGBoost: a scalable tree boosting system. Proc. KDD, 785-794.",
"Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS 30.",
"Weng, S. F. et al. (2017). Can machine-learning improve cardiovascular risk prediction using routine clinical data? PLOS ONE, 12(4), e0174944.",
"D'Agostino, R. B. et al. (2008). General cardiovascular risk profile for use in primary care. Circulation, 117(6), 743-753.",
"Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. JMLR, 12, 2825-2830."]
FIGS = [("class_distribution.png", "Class distribution"), ("model_comparison.png", "Model comparison"),
        ("roc_curves.png", "ROC curves"), ("confusion_matrices.png", "Confusion matrices"), ("shap_global.png", "Global SHAP importance")]

df = pd.read_csv(C.RESULTS/"metrics.csv") if done else None
if done:
    info = json.loads((C.RESULTS/"summary.json").read_text())
    r = df.set_index("Model").loc[info["best"]]
    finding = (f"{info['rows']} records ({info['train']} train, {info['test']} test). {info['best']} had the highest "
               f"cross-validated ROC-AUC ({r['CV ROC-AUC']:.3f}). Test accuracy {r['Accuracy']:.3f}, precision {r['Precision']:.3f}, "
               f"recall {r['Recall']:.3f}, F1 {r['F1']:.3f}, ROC-AUC {r['ROC-AUC']:.3f}. With a small test set, small differences are not conclusive.")
else:
    finding = PENDING

d = Document()
d.styles["Normal"].font.name = "Times New Roman"; d.styles["Normal"].font.size = Pt(12)
d.add_heading(TITLE, 0); d.add_paragraph("Final-year AIML project report\nStudent name: ________   Guide: ________   Institution: ________")
d.add_page_break()
for h, t in S:
    d.add_heading(h, 1); d.add_paragraph(t)
    if h == "SHAP explanations":
        d.add_heading("Results and discussion", 1); d.add_paragraph(finding)
        d.add_heading("Model comparison", 1)
        if done:
            tb = d.add_table(rows=1, cols=len(df.columns), style="Light Grid Accent 1")
            for i, c in enumerate(df.columns): tb.rows[0].cells[i].text = c
            for row in df.itertuples(index=False):
                for cell, v in zip(tb.add_row().cells, row): cell.text = str(v)
            for f, cap in FIGS:
                if (C.RESULTS/f).exists():
                    d.add_picture(str(C.RESULTS/f), width=Inches(5.8)); d.add_paragraph("Figure: " + cap)
            d.add_heading("Classification reports", 2); d.add_paragraph((C.RESULTS/"classification_reports.txt").read_text()).runs[0].font.name = "Courier New"
        else:
            d.add_paragraph(PENDING)
d.add_heading("References", 1)
for i, x in enumerate(REFS, 1): d.add_paragraph(f"[{i}] {x}")
z = d.settings.element.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}zoom")
if z is not None: z.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}percent", "100")
d.save(C.ROOT/"reports"/"project_report.docx")

p = Presentation(); p.slide_width, p.slide_height = I(13.333), I(7.5)
def slide(title, body=None, pic=None):
    s = p.slides.add_slide(p.slide_layouts[5])
    s.shapes.title.text = title; s.shapes.title.text_frame.paragraphs[0].font.size = P(32)
    if body:
        tf = s.shapes.add_textbox(I(.8), I(1.8), I(11.7), I(5)).text_frame; tf.word_wrap = True
        for i, line in enumerate(body):
            q = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            q.text = line; q.font.size = P(22); q.space_after = P(14)
    if pic:
        x = s.shapes.add_picture(str(pic), 0, I(1.7), height=I(5.4)); x.left = (p.slide_width - x.width)//2
slide("Cardiovascular Risk: Explainable Ensembles", [TITLE, "Final-year AIML project", "Academic prototype, not a diagnostic tool"])
slide("Problem and objectives", ["Estimate heart disease presence from 13 attributes", "Compare baseline, tree and ensemble models", "Explain each prediction"])
slide("Dataset", ["UCI Heart Disease, Cleveland: 303 records", "Target: num > 0", "Source: doi.org/10.24432/C52P4X"])
slide("Architecture and method", ["Clean, then stratified 80:20 split", "Impute, encode, scale inside each pipeline", "5-fold CV selects the model", "SHAP and Streamlit present results"])
slide("Models", ["Logistic Regression (baseline)", "Decision Tree, Random Forest", "Gradient Boosting, XGBoost"])
slide("Results", [finding])
if done:
    for f, cap in FIGS[1:]:
        if (C.RESULTS/f).exists(): slide(cap, pic=C.RESULTS/f)
slide("Limitations and future work", ["Small, historical, single-centre data", "No external validation or calibration", "Next: larger longitudinal cohorts and tuning"])
slide("Conclusion", ["Complete and explainable comparison workflow", "Clinical use needs further validation"])
p.save(C.ROOT/"reports"/"project_presentation.pptx")
print("Reports built", "with results" if done else "(results pending)")
