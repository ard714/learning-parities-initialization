"""Losses L(yhat, y), mean-reduced.  Conventions follow the paper:
corr  : -y*yhat
hinge : max(0, 1 - y*yhat)
sq    : (yhat - y)^2          (NOT halved; GAL_sq = 4 GAL_corr under this convention)
l1    : |yhat - y|
"""
import torch


def corr(yhat, y):
    return -(y * yhat).mean()


def hinge(yhat, y):
    return torch.clamp(1 - y * yhat, min=0).mean()


def sq(yhat, y):
    return ((yhat - y) ** 2).mean()


def l1(yhat, y):
    return (yhat - y).abs().mean()


LOSSES = {"corr": corr, "hinge": hinge, "sq": sq, "l1": l1}
