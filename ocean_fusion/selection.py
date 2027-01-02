"""Fixed source stopping rules and equal-cell/member holdout budget audit."""

import numpy as np


EPOCHS = (1, 2, 4, 8, 12, 16, 24, 32)
BANDS = {'short': (4,), 'medium': (10,), 'long': (16, 22)}
HOLDOUT_MEMBERS = (7, 14, 21)


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must be real numeric data')
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} contains nonfinite data')
    return array


def _inputs(pred, truth, snapshots, members, years):
    pred = _real_array(pred, 'pred')
    truth = _real_array(truth, 'truth')
    if pred.ndim != 5 or pred.shape[0] not in (12, 24) or pred.shape[1:] != (
            5, snapshots, members, years):
        raise ValueError(f'expected pred[12 or 24,5,{snapshots},{members},{years}]')
    if truth.shape != (pred.shape[0], members, years):
        raise ValueError(f'expected truth[{pred.shape[0]},{members},{years}]')
    return pred, truth


def _rmse(errors):
    return np.sqrt(np.square(errors).mean(axis=-1))


def select_source(pred, truth):
    """Select both locked budgets on the 18 fitting members' late 25 years.

    Axis order is cell, initial seed, epoch in EPOCHS, member, year.
    The single-seed curve averages individual seed/member/cell RMSEs.
    """
    pred, truth = _inputs(pred, truth, len(EPOCHS), 18, 25)
    with np.errstate(over='raise', invalid='raise'):
        ensemble = _rmse(pred.mean(axis=1) - truth[:, None]).mean(axis=(0, 2))
        individual = _rmse(pred - truth[:, None, None]).mean(axis=(0, 1, 3))
    return {
        'e16': EPOCHS[int(np.argmin(ensemble[:6]))],
        'e32': EPOCHS[int(np.argmin(ensemble))],
        'epochs': list(EPOCHS),
        'ensemble_rmse': ensemble.tolist(),
        'single_seed_rmse': individual.tolist(),
    }


def _correlation(pred, truth):
    # Constant series are undefined, including constants affected by mean roundoff.
    valid = (np.any(pred != pred[..., :1], axis=-1) &
             np.any(truth != truth[..., :1], axis=-1))
    p = pred - pred.mean(axis=-1, keepdims=True)
    y = truth - truth.mean(axis=-1, keepdims=True)
    p_norm = np.linalg.norm(p, axis=-1)
    y_norm = np.linalg.norm(y, axis=-1)
    valid &= (p_norm > 0) & (y_norm > 0)
    p = np.divide(p, p_norm[..., None], out=np.zeros_like(p), where=valid[..., None])
    y = np.divide(y, y_norm[..., None], out=np.zeros_like(y), where=valid[..., None])
    return np.where(valid, np.clip((p * y).sum(axis=-1), -1, 1), np.nan)


def _nullable(value):
    return float(value) if np.isfinite(value) else None


def _period(pred, truth):
    ensemble = pred.mean(axis=1)
    rmse = _rmse(ensemble - truth[:, None]).mean(axis=0)
    center = (truth - ensemble[:, 1]).var(axis=-1).mean(axis=0)
    r_grid = _correlation(ensemble[:, 1], truth)
    r = r_grid.mean(axis=0)
    return rmse, center, r, int(np.isnan(r_grid).sum())


def _period_summary(rmse, center, r, undefined):
    difference = rmse[0] - rmse[1]
    rmse16, rmse32 = float(rmse[0].mean()), float(rmse[1].mean())
    return {
        'rmse16': rmse16,
        'rmse32': rmse32,
        'D': rmse16 - rmse32,
        'member_rmse16': rmse[0].tolist(),
        'member_rmse32': rmse[1].tolist(),
        'member_D': difference.tolist(),
        'final_r': _nullable(r.mean()),
        'final_center': float(center.mean()),
        'member_final_r': [_nullable(value) for value in r],
        'member_final_center': center.tolist(),
        'undefined_r_count': undefined,
    }


def budget_audit(pred_early, pred_late, truth_early, truth_late, e16, e32):
    """Compare locked snapshots on holdout members 7, 14, 21 in that order.

    Predictions have shape [cell,5,2,3,109 or 25] with budget axis [e16,e32].
    Both periods, all members, and all cells are equiweighted after per-series
    RMSE, correlation and population error variance. Undefined correlations
    propagate as JSON null without erasing other scores.
    """
    if (any(isinstance(e, (bool, np.bool_)) or not isinstance(e, (int, np.integer))
            for e in (e16, e32)) or
            e16 not in EPOCHS[:6] or e32 not in EPOCHS or
            (e32 <= 16 and e16 != e32)):
        raise ValueError('inconsistent locked source epochs')
    pred_early, truth_early = _inputs(pred_early, truth_early, 2, 3, 109)
    pred_late, truth_late = _inputs(pred_late, truth_late, 2, 3, 25)
    if pred_early.shape[0] != pred_late.shape[0]:
        raise ValueError('early and late holdout cells differ in number')
    if e16 == e32 and any(not np.array_equal(p[:, :, 0], p[:, :, 1])
                          for p in (pred_early, pred_late)):
        raise ValueError('the same locked epoch must have identical predictions')

    with np.errstate(over='raise', invalid='raise'):
        early = _period(pred_early, truth_early)
        late = _period(pred_late, truth_late)
        rmse = (early[0] + late[0]) / 2
        center = (early[1] + late[1]) / 2
        r = (early[2] + late[2]) / 2
        undefined = early[3] + late[3]
    total = _period_summary(rmse, center, r, undefined)
    return {
        'e16': int(e16), 'e32': int(e32), 'members': list(HOLDOUT_MEMBERS),
        'J16': total['rmse16'], 'J32': total['rmse32'], 'D': total['D'],
        'member_J16': total['member_rmse16'], 'member_J32': total['member_rmse32'],
        'member_D': total['member_D'], 'final_r': total['final_r'],
        'final_center': total['final_center'], 'member_final_r': total['member_final_r'],
        'member_final_center': total['member_final_center'], 'undefined_r_count': undefined,
        'early': _period_summary(*early), 'late': _period_summary(*late),
    }
