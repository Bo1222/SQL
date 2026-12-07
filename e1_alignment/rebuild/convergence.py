"""Report a noise-aware plateau in epoch-level supervised training loss.

This is a practical stopping signal, not proof of generalization or optimality.
"""
from __future__ import annotations

import math


def can_extend_epoch_budget(saved_config, requested_epochs, constant_lr):
    """Only extend a resumed run when the learning-rate schedule is unchanged."""
    saved_epochs = saved_config.get('epochs')
    return (constant_lr and saved_config.get('constant_lr') is True
            and isinstance(saved_epochs, int) and requested_epochs >= saved_epochs)


def assess_loss_plateau(epoch_losses, window=5):
    """Detect a period without a new loss minimum and without a rising trend.

    No absolute loss threshold is imposed. The slope uncertainty is estimated
    from residual variation between epoch means. It is a practical stopping
    signal, not proof that the model will generalize or cannot improve later.
    """
    if window < 3:
        raise ValueError('window must be at least 3')
    if len(epoch_losses) < window + 1:
        return {'plateau': False, 'epochs': len(epoch_losses)}
    history = [float(value) for value in epoch_losses]
    if not all(math.isfinite(value) for value in history):
        raise ValueError('nonfinite epoch loss')
    values = history[-window:]
    prior_best = min(history[:-window])
    no_improvement = min(values) >= prior_best
    xbar = (window - 1) / 2
    ybar = sum(values) / window
    sxx = sum((x - xbar) ** 2 for x in range(window))
    slope = sum((x - xbar) * (y - ybar) for x, y in enumerate(values)) / sxx
    residual = sum((y - ybar - slope * (x - xbar)) ** 2
                   for x, y in enumerate(values))
    stderr = math.sqrt(max(residual, 0.0) / (window - 2) / sxx)
    not_worsening = slope <= 2 * stderr
    return {'plateau': no_improvement and not_worsening, 'epochs': len(history),
            'prior_best': prior_best, 'recent_losses': values, 'slope': slope,
            'slope_stderr': stderr, 'no_improvement': no_improvement,
            'not_worsening': not_worsening}
