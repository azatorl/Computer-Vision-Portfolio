#!/usr/bin/env python3
"""MEE404 HW3: compare checker outcomes without altering detector outputs.
Run after method1_v2.py. Data for evaluation only; NEVER used to train/select
frame-specific detector decisions.
"""
import csv
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
CHECKER = ROOT / 'tools' / 'check_detections.py'
OPTIONS = {
    'M1_old': RESULTS / 'method1.csv',
    'M2_HSV': RESULTS / 'method2.csv',
    'M1_v2': RESULTS / 'method1_v2.csv',
    'SIFT_optional': RESULTS / 'method3_sift.csv',
}
FRAMES = [f'{f}_{i:03d}' for f in 'ABC' for i in range(50)]


def run_checker(csv_file):
    proc = subprocess.run(
        [sys.executable, str(CHECKER), str(csv_file), '--details'],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        cwd=ROOT, check=False
    )
    outcome = {}
    for line in proc.stdout.splitlines():
        match = re.match(r'^([ABC]_\d{3})\s+(.+)$', line.strip())
        if not match:
            continue
        frame, desc = match.groups()
        desc = desc.lower()
        if desc.startswith('correct'):
            label = 'correct_no_pad' if 'no pad' in desc else 'correct'
        elif 'wrong' in desc:
            label = 'wrong_place'
        elif 'missed' in desc:
            label = 'missed'
        elif 'false' in desc:
            label = 'false_alarm'
        else:
            label = 'unknown'
        outcome[frame] = label
    if len(outcome) != len(FRAMES):
        raise RuntimeError(
            f'{csv_file} - Checker returned {len(outcome)} / {len(FRAMES)} frame rows.\n'
            f'Checker output:\n{proc.stdout[:2500]}'
        )
    return outcome, proc.stdout


def successful(label):
    return label in ('correct', 'correct_no_pad')


def summary(name, labels):
    lines = [f'\n{name}']
    for flight in 'ABC':
        counts = Counter(labels[f] for f in FRAMES if f.startswith(flight))
        n = counts['correct'] + counts['correct_no_pad']
        lines.append(
            f'  {flight}: {n:2}/50 = {2*n:3}%  | '
            f'wrong={counts["wrong_place"]}, missed={counts["missed"]}, '
            f'false={counts["false_alarm"]}'
        )
    n = sum(successful(labels[f]) for f in FRAMES)
    lines.append(f'  TOTAL: {n}/150 = {100*n/150:.1f}%')
    return '\n'.join(lines)


def main():
    if not CHECKER.exists():
        raise FileNotFoundError(f'Missing official checker: {CHECKER}')
    RESULTS.mkdir(exist_ok=True)
    outputs = {}
    checked = {}
    for name, path in OPTIONS.items():
        if not path.is_file():
            print(f'SKIP {name}: {path} not found')
            continue
        labels, raw_output = run_checker(path)
        outputs[name] = labels
        checked[name] = raw_output
        (RESULTS / f'{name}_checker_details.txt').write_text(raw_output, encoding='utf-8')

    if 'M1_v2' not in outputs:
        raise FileNotFoundError('First run: python3 method1_v2.py')

    report = ['=== MEE404 HW3 - CHECKER FEEDBACK ===',
              'Results are measured with instructor\'s checker. No model training.']
    for name, labels in outputs.items():
        report.append(summary(name, labels))

    if 'M1_old' in outputs:
        old, new = outputs['M1_old'], outputs['M1_v2']
        gains = [f for f in FRAMES if not successful(old[f]) and successful(new[f])]
        losses = [f for f in FRAMES if successful(old[f]) and not successful(new[f])]
        remains = [f for f in FRAMES if not successful(new[f])]
        report.append('\n--- M1_old -> M1_v2 CHANGES ---')
        report.append(f'Fixed frames: {len(gains)} | {", ".join(gains[:30]) or "none"}')
        report.append(f'Regressions:   {len(losses)} | {", ".join(losses[:30]) or "none"}')
        report.append(f'V2 still wrong: {len(remains)} | {", ".join(remains[:30]) or "none"}')
        report.append('If regressions occur, do not overwrite the original method.')

    new = outputs['M1_v2']
    by_error = {
        'wrong_place': [f for f in FRAMES if new[f] == 'wrong_place'],
        'missed': [f for f in FRAMES if new[f] == 'missed'],
        'false_alarm': [f for f in FRAMES if new[f] == 'false_alarm']
    }
    report.extend([
        '\n--- DIAGNOSTIC NEXT ACTIONS (NOT AUTOMATIC FIXES) ---',
        f'Wrong location ({len(by_error["wrong_place"])}): review ellipse/box scaling and red roof/signs.',
        f'Missed ({len(by_error["missed"])}): review distant pads, oblique views and border clipping.',
        f'False alarm ({len(by_error["false_alarm"])}): raise full white-ring / circular-edge acceptance.',
        'Use visual outputs + checker results; do not tune separately per frame.',
    ])
    text_report = '\n'.join(report) + '\n'
    print(text_report)
    (RESULTS / 'hw3_feedback.txt').write_text(text_report, encoding='utf-8')

    csv_path = RESULTS / 'hw3_feedback.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', *outputs.keys(), 'M1_v2_correct', 'M1_v2_error_type'])
        for frame in FRAMES:
            status = new[frame]
            writer.writerow([frame, *(outputs[n][frame] for n in outputs),
                             int(successful(status)), '' if successful(status) else status])
    print('Feedback files: results/hw3_feedback.txt, results/hw3_feedback.csv')


if __name__ == '__main__':
    main()
