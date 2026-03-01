import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import numpy as np

def analyze_residuals(actual, predicted):

    residuals = actual - predicted

    fig, ax = plt.subplots(1,2, figsize=(12,4))

    sns.histplot(residuals, kde=True, ax=ax[0])
    ax[0].set_title("Residual Distribution")

    stats.probplot(residuals, dist="norm", plot=ax[1])
    ax[1].set_title("QQ Plot")

    plt.tight_layout()
    plt.show()

    return residuals