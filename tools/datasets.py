"""Inventory offline inputs, or replay same-step training captures on CPU."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'ascend-sparse-attn-bench'
TRAIN = BENCH / '.cache/training'
PAIRS = {'short': TRAIN, 'packed': TRAIN / 'packed'}
CATALOG = ROOT / 'datasets.csv'
DIMS = ('B', 'H_q', 'H_kv', 'L_q', 'L_kv', 'D_qk', 'D_v')


def records():
    with (ROOT / 'fixtures/controls.csv').open() as f:
        for row in csv.DictReader(f):
            name = row['case']
            yield ('control', name, 'P1' if name in ('shared', 'interleaved') else 'P2',
                   'synthetic', 'fp16', 1, 4, 1, 2048, 2048, 128, 128, 'block:128',
                   'kv', 'logical_kv', 'main', f'fixtures/{name}.npz', '')
    for group, directory in PAIRS.items():
        manifest = directory / 'manifest.json'
        data = json.loads(manifest.read_text())
        if (data['layout'], data['scale'], data['log_base'], data['dtype']) != ('BHLD', .25, 'e', 'float64'):
            raise ValueError(f'{group}: unexpected tensor convention')
        for x in data['samples']:
            b, h, q, d = x['q_shape']
            _, hk, k, _ = x['k_shape']
            name = Path(x['file']).stem
            unit = x.get('index_unit')
            how = f"{unit}:{x['index_width']}" if unit else x.get('branch', 'cu_seqlens')
            yield (group, name, 'train_replay', 'toy_step_' + str(x['step_id']), 'fp64',
                   b, h, hk, q, k, d, x['v_shape'][-1], how, 'kv' if unit else 'shared',
                   'pooled_kv' if how == 'pooled' else 'logical_kv',
                   'packed' if group == 'packed' else 'small',
                   (directory / x['file']).relative_to(ROOT), manifest.relative_to(ROOT))
    for path in sorted((BENCH / 'metadata').glob('*/meta.json')):
        m = json.loads(path.read_text())
        name, mask = m['case_id'], m['mask']
        payload = BENCH / '.cache' / name / 'payload.npz' if 'payload' in m else None
        if name.startswith(('text_flashinfer_', 'text_mooncake_', 'text_serving_', 'text_streaming_sinkwindow_')):
            use = 'inference_trace_or_rule'
        elif name.startswith('text_train_'):
            use = 'train_template'
        elif name.startswith(('text_reference_', 'text_dsa_selected_')):
            use = 'unit_test'
        else:
            use = 'shape_stress'
        how = mask['family'] if 'index_unit' not in mask else f"{mask['index_unit']}:{mask.get('block_size', 1)}"
        yield ('metadata', name, use, m['source']['kind'], m['dtype'], *(m['shape'][k] for k in DIMS),
               how, mask.get('head_axis', 'shared'), mask.get('coordinate', 'logical_kv'),
               'small' if payload else 'main', (payload or path).relative_to(ROOT),
               path.relative_to(ROOT) if payload else '')


def write_catalog():
    rows = list(records())  # fail before opening the tracked file if manifests are absent
    with CATALOG.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('suite', 'id', 'use', 'source', 'dtype', *DIMS, 'selection', 'head_axis',
                         'coordinate', 'package', 'input', 'descriptor'))
        writer.writerows(rows)


def check(required):
    with CATALOG.open() as f:
        rows = list(csv.DictReader(f))
    for suite in ('control', 'short', 'packed', 'metadata'):
        items = [r for r in rows if r['suite'] == suite]
        missing = [r for r in items if any(p and not (ROOT / p).is_file()
                                           for p in (r['input'], r['descriptor']))]
        print(f'{suite}: {len(items)-len(missing)}/{len(items)} 文件齐全', flush=True)
        if missing:
            print('  缺少:', ', '.join(r['id'] for r in missing), flush=True)
        if not items or missing and (suite == 'control' or required in (suite, 'all')):
            raise SystemExit(f'{suite} 不完整，见 DATASETS.md；未执行回放')
    return rows


def replay(suite, out, rows):
    sys.path[:0] = [str(ROOT / 'ascend-sparse-attn/python'), str(BENCH / 'scripts')]
    import torch
    import packed_training
    import training_pairs
    directory = PAIRS[suite]
    expected = sorted(r['id'] + '.npz' for r in rows if r['suite'] == suite)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if sorted(x['file'] for x in manifest['samples']) != expected:
        raise SystemExit(f'{suite}: manifest.json 与 datasets.csv 文件名不一致')
    out = out.resolve()
    if (ROOT / 'runs') not in out.parents or out.exists():
        raise SystemExit('--out 请指定 runs/ 下的新目录')
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    module = training_pairs if suite == 'short' else packed_training
    module.verify(directory, report_dir=out)
    print(f'{suite}: {len(expected)} 份 CPU 回放通过，误差见 {out.relative_to(ROOT)}/errors.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--require', choices=['short', 'packed', 'metadata', 'all'])
    action.add_argument('--replay', choices=PAIRS)
    action.add_argument('--write-catalog', action='store_true', help='maintainer: needs both training manifests')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if bool(args.out) != bool(args.replay):
        parser.error('--replay 与 --out 必须一起使用')
    if args.write_catalog:
        write_catalog()
    inventory = check(args.require or args.replay)
    if args.replay:
        replay(args.replay, args.out, inventory)
