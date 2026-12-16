"""ACC / BWT / FWT definitions for the SMACSequence continual sequences.

Pure arithmetic so the reported numbers can be checked against the project's
metric definitions (docs/实验管理「持续学习评测」) without running a driver.

Notation (R[t, j] = win rate on task j evaluated at the end of stage t,
S_t = tasks trained up to and including stage t, j_t = task trained in stage t,
l_t(j) = the most recent stage before t that trained j):

    ACC = mean_{j in S_t} R[t, j]
    BWT = mean_{j in S_t - {j_t}} (R[t, j] - R[l_t(j), j])
    FWT = mean_{j: f(j) > 1} (R[f(j)-1, j] - b_j)

``win_rates`` holds R[t, ·] for every seen task, ``latest`` holds each old
task's R at its own most recent stage end, ``before`` holds R[f(j)-1, j]
(the next-unseen evaluation at the previous stage end) and ``initial`` holds
b_j (the untrained model's win rate on that task). Accuracies are percentages
and BWT/FWT differences are percentage points; both keep their sign. Tasks are
weighted equally, never by episode count or revisit count.
"""
from statistics import fmean


def mean_or_none(values):
    values = list(values)
    return fmean(values) if values else None


def percent(values):
    """Scale a mean to percent, preserving ``None`` for an empty sample."""
    mean = mean_or_none(values)
    return None if mean is None else 100.0 * mean


def win_rate(failures_or_wins, episodes):
    """Win rate in [0, 1]; ``None`` when no episode was evaluated."""
    if not episodes:
        return None
    return failures_or_wins / episodes


def retention_row(*, phase, task, start, t_env, win_rates, latest, before, initial, extra=None):
    """Compute one stage summary and the updated per-task ``latest`` map.

    The caller passes the win rates of *all* seen tasks for this stage end,
    including the task just trained. Budgets and episode counts are not used
    for weighting, so stage length cannot change the metric definitions.
    """
    win_rates = dict(win_rates)
    missing = [seen for seen, value in win_rates.items() if value is None]
    if missing:
        raise ValueError(f"stage {phase} has no win rate for {missing}")
    latest = dict(latest)
    latest[task] = win_rates[task]
    bwt_values = [win_rates[seen] - latest[seen]
                  for seen in win_rates if seen != task]
    fwt_values = [before[seen] - initial[seen]
                  for seen in win_rates if seen in before and seen in initial]
    row = dict(phase=phase, task=task, start=start, t_env=t_env,
               win_rates=win_rates,
               acc_percent=percent(win_rates.values()),
               bwt_pp=percent(bwt_values),
               fwt_pp=percent(fwt_values))
    if extra:
        row.update(extra)
    return row, latest