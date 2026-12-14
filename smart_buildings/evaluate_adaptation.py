"""Train-only, leave-building-out replay of causal per-zone thermal adaptation.

Forecasts use recorded controls and persistent weather. This diagnostic is not
an online control score. It never opens validation or local holdout episodes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from smart_buildings.fit_thermal import action_at, episode_training_arrays, load_dataset
from smart_buildings.thermal.model import AdaptiveThermalModel, ThermalModel, fit_ridge, with_time_context


def replay_episode(prior, episode, settings, max_starts=8):
    adapter, observations = episode['adapter'], episode['observations']
    model = AdaptiveThermalModel(prior, **settings)
    steps = len(episode['rewards'])
    starts = set(np.unique(np.linspace(24, steps - 13, max_starts).astype(int)))
    errors = {minutes: {'prior': [], 'adaptive': [], 'persistence': []} for minutes in (5, 30, 60)}
    one_step = {key: [0.0, 0] for key in ('prior', 'adaptive', 'persistence')}
    for t in range(2, steps):
        previous = observations[t - 1]
        learned_start = with_time_context(adapter, previous, observations[t - 2])
        model.observe(adapter, learned_start, observations[t - 2], action_at(episode, t - 2), observations[t])
        current = with_time_context(adapter, observations[t], previous)
        delta = adapter.zone_temperatures(observations[t + 1]) - adapter.zone_temperatures(current)
        for key, predicted in (('prior', prior.predict_delta(adapter, current, previous, action_at(episode, t - 1))),
                               ('adaptive', model.predict_delta(adapter, current, previous, action_at(episode, t - 1))),
                               ('persistence', np.zeros_like(delta))):
            one_step[key][0] += float(np.sum(np.abs(predicted - delta)))
            one_step[key][1] += len(delta)
        if t not in starts:
            continue
        persistent = adapter.zone_temperatures(current)
        before_updates = model.updates
        for key, predictor in (('prior', prior), ('adaptive', model)):
            state, past = current.copy(), previous.copy()
            for offset in range(12):
                following, _ = predictor.predict_next(adapter, state, past, action_at(episode, t + offset - 1),
                                                      metadata=episode['metadata'])
                past, state = state, following
                minutes = (offset + 1) * 5
                if minutes in errors:
                    target = adapter.zone_temperatures(observations[t + offset + 1])
                    errors[minutes][key].extend(np.abs(adapter.zone_temperatures(state) - target).tolist())
                    if key == 'prior':
                        errors[minutes]['persistence'].extend(np.abs(persistent - target).tolist())
        if model.updates != before_updates:
            raise AssertionError('Imagined forecasts changed adaptive state')
    return {'building': episode['building'], 'weather': episode['weather'],
            'profile': episode['record']['profile'], 'adaptation_updates': model.updates,
            'one_step_mae_kelvin': {key: total / count for key, (total, count) in one_step.items()},
            'forecast_mae_kelvin': {str(minutes): {key: float(np.mean(values)) for key, values in row.items()}
                                    for minutes, row in errors.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--alpha', type=float, default=10.0)
    parser.add_argument('--forgetting', type=float, default=0.995)
    parser.add_argument('--correction-limit', type=float, default=0.75)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Choose a new output path; diagnostic reports are immutable')
    if not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error('alpha must be positive and finite')
    manifest, episodes, dataset_hash = load_dataset(args.dataset)
    base = ThermalModel.load(args.prior)
    settings = dict(forgetting=args.forgetting, correction_limit=args.correction_limit)
    AdaptiveThermalModel(base, **settings)  # Validate before the expensive pass.
    blocks = []
    for index, episode in enumerate(episodes, 1):
        x, y, _, _ = episode_training_arrays(episode)
        blocks.append((x, y))
        print(f'features {index}/{len(episodes)}', flush=True)
    buildings = sorted({episode['building'] for episode in episodes})
    if len(buildings) < 2:
        parser.error('Leave-building-out diagnostics require at least two train buildings')
    results = []
    for building in buildings:
        other = [block for episode, block in zip(episodes, blocks) if episode['building'] != building]
        parameters = fit_ridge(np.concatenate([block[0] for block in other]),
                               np.concatenate([block[1] for block in other]), args.alpha)
        prior = ThermalModel(*parameters, base.component_mean, base.component_scale, base.component_coef)
        for episode in episodes:
            if episode['building'] != building:
                continue
            row = replay_episode(prior, episode, settings)
            results.append(row)
            print(f"replay {len(results)}/{len(episodes)} {building}/{episode['weather']}: "
                  f"{row['one_step_mae_kelvin']}", flush=True)
    report = {'split': 'train', 'diagnostic_only': True,
              'prior_fitting': 'leave_one_train_building_out',
              'adaptive_fitting': 'only revealed past observations from the replayed episode',
              'future_control_assumption': 'recorded actions; persistent outside weather',
              'dataset_manifest_sha256': dataset_hash, 'alpha': args.alpha, 'settings': settings,
              'episodes': len(results), 'per_episode': results,
              'mean_episode_one_step_mae_kelvin': {
                  key: float(np.mean([row['one_step_mae_kelvin'][key] for row in results]))
                  for key in ('prior', 'adaptive', 'persistence')},
              'mean_episode_forecast_mae_kelvin': {
                  str(minutes): {key: float(np.mean([row['forecast_mae_kelvin'][str(minutes)][key] for row in results]))
                                 for key in ('prior', 'adaptive', 'persistence')} for minutes in (5, 30, 60)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('mean_episode_one_step_mae_kelvin',
                                                 'mean_episode_forecast_mae_kelvin')}), flush=True)


if __name__ == '__main__':
    main()
