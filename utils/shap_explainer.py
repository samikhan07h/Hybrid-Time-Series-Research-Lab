import shap
import numpy as np


def generate_shap(model, X_sample):

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    return shap_values