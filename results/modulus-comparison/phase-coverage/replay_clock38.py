"""Count every native update call, including both rejected starts on clock 38.

Use the trainer and observation patch linked in the study README. The output CSV
describes the model immediately after each restoration or the terminal save.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'


def replay(trainer, records):
    sys.path[:0] = [str(trainer / 'scripts'), str(trainer)]
    import numpy as np
    import run_grokking_long as native

    stem = 'grok_p38_f0.4_g1000.0_wd0.0_N512_s0_long'
    original = json.loads((records / (stem + '.json')).read_bytes())
    config, log, events = original['config'], original['log'], original['rollback_events']
    assert (config['p'], config['gamma'], config['seed'], config['frac'], config['wd'], config['N']) == (38, 1000, 0, .4, 0, 512)
    assert config['finished'] and config['resumed_from'] is None
    assert len(events) == 2 and all(e['restored_step'] == e['restored_tau'] == 0 for e in events)

    next_calls = {}
    discarded = 0
    rows = []
    total = config['p'] ** 2 - round(config['frac'] * config['p'] ** 2)
    for event in events:
        block = event['attempted_step'] - event['restored_step']
        discarded += block
        next_calls[discarded + 1] = event['next_eta']
        rows.append(dict(event='rollback', interval_calls=block, total_calls=discarded,
                         discarded_so_far=discarded, retained_updates=0, retained_tau=0.,
                         held_correct=round(log['acc_te'][0] * total), held_total=total))

    calls = 0
    initial = None
    observed_restorations = set()
    original_step = native.step

    def count_call(model, data, eta, wd):
        nonlocal calls, initial
        calls += 1
        if initial is None:
            initial = (model.W.copy(), model.A.copy())
        if calls in next_calls:
            assert eta == next_calls[calls]
            for actual, expected in zip((model.W, model.A), initial):
                assert actual.tobytes() == expected.tobytes()
            observed_restorations.add(calls)
        return original_step(model, data, eta, wd)

    with TemporaryDirectory() as directory, patch.object(native, 'step', count_call), np.errstate(over='ignore', invalid='ignore'):
        output = Path(native.run(p=38, frac=.4, gamma=1000., seed=0, N=512, wd=0., tau_max=10000.,
                                 stop_factor=3., stop_when_saturated=False, save_every_s=float('inf'),
                                 quiet=True, outdir=directory))
        repeated = json.loads(output.read_bytes())
        assert repeated['rollback_events'] == events
        assert observed_restorations == next_calls.keys()
        assert repeated['config']['stop_reason'] == config['stop_reason']
        assert repeated['config']['stop_90_tau'] == config['stop_90_tau']
        assert repeated['log'] == log
        assert calls == log['step'][-1] + discarded
        with np.load(output.with_name(stem + '_weights.npz'), allow_pickle=False) as fresh, \
             np.load(records / (stem + '_weights.npz'), allow_pickle=False) as saved:
            for key in ('W', 'A'):
                assert fresh[key].tobytes() == saved[key].tobytes()
    rows.append(dict(event='terminal save', interval_calls=log['step'][-1], total_calls=calls,
                     discarded_so_far=discarded, retained_updates=log['step'][-1], retained_tau=log['tau'][-1],
                     held_correct=round(log['acc_te'][-1] * total), held_total=total))
    return rows


def plot_attempts(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    first, second, final = [int(r['total_calls']) for r in rows]
    kept = int(rows[-1]['retained_updates'])
    fig, (early, all_calls) = plt.subplots(1, 2, figsize=(10.5, 4.1), layout='constrained')
    for ax in (early, all_calls):
        for start, end in ((0, first), (first, second)):
            size = end - start
            ax.plot([start, end], [0, size], color='#9e4b28', lw=2)
            ax.plot([end, end], [size, 0], ':', color='#9e4b28', lw=1.4)
            ax.scatter(end, 0, marker='o', color='white', edgecolor='#9e4b28', zorder=3)
        ax.set_xlabel('Cumulative update calls')
        ax.set_ylabel('Updates since initialization')
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.grid(axis='y', alpha=.2)
        ax.spines[['right', 'top']].set_visible(False)
    early.set_title('A. Each failed attempt returned to zero', loc='left', fontweight='bold', fontsize=10)
    for start, end in ((0, first), (first, second)):
        early.annotate(f'{end-start:,} calls', (end, end-start), xytext=(-4, 5), textcoords='offset points', ha='right', color='#713218', fontsize=9)
    early.set(xticks=[0, first, second], xlim=(-10, second+14), ylim=(-12, second-first+42))
    all_calls.plot([second, final], [0, kept], color='#176b6c', lw=2)
    all_calls.scatter(final, kept, color='#176b6c', zorder=3)
    all_calls.annotate(f'{kept:,} retained\n{rows[-1]["held_correct"]}/{rows[-1]["held_total"]} held-out sums correct', (final, kept),
                       xytext=(.36, .94), textcoords='axes fraction', ha='left', va='top', fontsize=9, color='#125556',
                       arrowprops=dict(arrowstyle='-', color='#176b6c', lw=.7, shrinkA=5, shrinkB=6))
    all_calls.set_title('B. The full training run', loc='left', fontweight='bold', fontsize=10)
    all_calls.set(xticks=[0, second, 1200, final], xlim=(-75, final+110), ylim=(-95, kept+140))
    fig.suptitle('Clock 38 restored its starting weights twice at γ = 1,000', fontweight='bold', fontsize=15)
    fig.savefig(table.with_suffix('.png'), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trainer-root', type=Path, required=True)
    parser.add_argument('--records', type=Path, default=Path(__file__).resolve().parent / 'runs')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'clock38-update-attempts.csv')
    args = parser.parse_args()
    rows = replay(args.trainer_root.resolve(), args.records.resolve())
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    plot_attempts(args.out)
    print(f"Reproduced both restorations and the final weights. Counted {rows[-1]['total_calls']:,} native update calls.")


if __name__ == '__main__':
    main()
