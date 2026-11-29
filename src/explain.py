import pandas as pd
import matplotlib.pyplot as plt
import shap
from src.data import FEATURES


def explain_prediction(pipeline, customer, background_df):
    """Generate a local TreeSHAP waterfall plot for the selected customer."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["classifier"]
    background = background_df[FEATURES].sample(
        min(100, len(background_df)), random_state=42
    )
    row = pd.DataFrame([customer])[FEATURES]
    X_background = preprocessor.transform(background)
    X_row = preprocessor.transform(row)
    feature_names = preprocessor.get_feature_names_out()
    explainer = shap.TreeExplainer(estimator, data=X_background, feature_perturbation="interventional")
    shap_values = explainer(X_row)
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]
    explanation = shap.Explanation(
        values=shap_values.values[0],
        base_values=shap_values.base_values[0],
        data=X_row[0],
        feature_names=feature_names
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.sca(ax)
    shap.plots.waterfall(explanation, show=False, max_display=10)
    fig.tight_layout()
    return fig, (
        "Positive SHAP values push this model prediction toward churn; negative values "
        "push it away. These are model explanations, not causal reasons or proof of intent."
    )
