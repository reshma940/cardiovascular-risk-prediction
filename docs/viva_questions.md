# Viva questions and answers
1. **Why Logistic Regression?** It provides a simple, interpretable binary probability model and a compact baseline for this small academic dataset.
2. **How is the pipeline protected from leakage?** Imputation, encoding and scaling are fitted within the training folds and applied to holdout data only through the fitted pipeline.
3. **What is data leakage?** Test information influencing training. Here imputers, encoder and scaler are fitted inside pipelines.
4. **Why ROC-AUC for selection?** It measures ranking quality across thresholds.
5. **Why is recall important?** Low recall means missed disease cases.
6. **Precision?** The share of predicted positives that are truly positive.
7. **F1?** Harmonic mean of precision and recall.
8. **Why stratify?** To keep class proportions in each split.
9. **Why scale?** Logistic Regression is sensitive to feature scale; trees generally are not.
10. **What is SHAP?** Shapley-value based attribution of a prediction to features.
11. **Is SHAP causal?** No, it explains the model.
12. **Is this really early detection?** Not proven: the data is diagnostic and cross-sectional. It is a screening-style demonstration.
13. **How are risk categories formed?** Probability bands at 0.33 and 0.66, not clinically validated.
14. **Why a fixed seed?** Reproducibility.
15. **Main limitation?** About 300 records from one centre.
16. **Why choose the model by cross-validation?** Choosing on the test set would bias the reported result.
