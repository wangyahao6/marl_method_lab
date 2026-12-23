"""Static VDN TRHR settings."""
import yaml



def trhr_settings(parser, overrides):
    settings = dict(target_rate=0.05, window_updates=100, low_windows=3,
                    min_condition_samples=128, ema_weight=0.25, gain=0.1, max_offset=0.25)
    for item in overrides:
        key, separator, value = item.partition('=')
        name = key[5:]
        if not separator or not key.startswith('trhr.') or name not in settings:
            parser.error('TRHR overrides require --set trhr.FIELD=VALUE (see docs/TRHR.md)')
        settings[name] = yaml.safe_load(value)
    for name in ('window_updates', 'low_windows', 'min_condition_samples'):
        if type(settings[name]) is not int or settings[name] <= 0:
            parser.error(f'trhr.{name} must be a positive integer')
    for name in ('target_rate', 'ema_weight', 'gain', 'max_offset'):
        value = settings[name]
        if type(value) not in (int, float) or not 0 < value < float('inf'):
            parser.error(f'trhr.{name} must be finite and positive')
    if settings['target_rate'] >= 1 or settings['ema_weight'] > 1:
        parser.error('trhr.target_rate must be below 1 and trhr.ema_weight at most 1')
    return settings


def method_options(a, p):
    trhr_overrides = [item for item in a.set if item.split('=', 1)[0].split('.')[0] == 'trhr']
    trhr = None
    if a.method == 'trhr':
        if (a.algorithm, a.suite) != ('vdn', 'smac'):
            p.error('TRHR requires static SMAC with VDN')
        trhr = trhr_settings(p, trhr_overrides)
    elif trhr_overrides:
        p.error('trhr.* overrides require --method trhr')
    return trhr, trhr_overrides
