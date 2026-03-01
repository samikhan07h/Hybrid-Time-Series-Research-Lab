import numpy as np

def weighted_ensemble(pred1, pred2, w1=0.6):

    w2 = 1 - w1
    return (w1 * pred1) + (w2 * pred2)