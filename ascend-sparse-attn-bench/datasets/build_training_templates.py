"""Rebuild the 4K training controls from local lengths and explicit mask parameters."""
import json
from itertools import accumulate
from pathlib import Path

from fineweb_pack import DEFAULT

ROOT = Path(__file__).resolve().parents[1]
N = 4096
REV = '9bb295ddab0e05d785b879661af7260fed5140fc'
SCRIPT = 'datasets/build_training_templates.py'


def triangle(n):
    return n * (n + 1) // 2


def packs(rows):
    # Each document ID is consumed by one pack only; discard its truncated suffix.
    start, lengths, result = 0, [], []
    for i, row in enumerate(rows):
        lengths.append(min(row['token_count'], N - sum(lengths)))
        if sum(lengths) == N:
            result.append((sum(map(triangle, lengths)), len(lengths), max(lengths), start, lengths))
            start, lengths = i + 1, []
    return sorted(result)


def case(name, purpose, mask, count, source=None):
    return dict(schema_version='1.1', case_id=f'text_train_{name}_4k', purpose=purpose,
                source=source or dict(kind='synthetic', reference=SCRIPT, revision='train-v1'),
                shape=dict(B=1, H_q=32, H_kv=8, L_q=N, L_kv=N, D_qk=128, D_v=128),
                inputs=dict(seed=41, distribution='torch_cpu_standard_normal', dtype='bf16'),
                dtype='bf16', q_start=0, mask=dict(semantics='visible', empty_rows='forbid', **mask),
                stats=dict(sparsity_baseline='dense_q_by_kv', visible_elements=count))


def composite(*nodes):
    return dict(family='composite', encoding='parameters', combine_op='union', components=list(nodes))


def local_total(lengths, width):
    return sum(triangle(n) - triangle(max(n - width, 0)) for n in lengths)


def make_cases():
    ordered = packs(json.loads(DEFAULT.read_text()))
    for i in range(4):
        lo, hi = i * len(ordered) // 4, (i + 1) * len(ordered) // 4
        area, docs, _, start, lengths = ordered[(lo + hi) // 2]
        cu = list(accumulate(lengths, initial=0))
        source = dict(kind='corpus_derived', reference='datasets/fineweb_lengths.json',
                      revision=f'{REV}; rows [{start},{start+docs}); {SCRIPT} train-v1')
        yield case(f'pack{i}_doc', f'因果面积第 {i+1} 档：{docs} 篇文档，篇间隔离。',
                   dict(family='document_causal', encoding='cu_seqlens', cu_seqlens=cu), area, source)
        window = dict(kind='causal_window', width=256)
        yield case(f'pack{i}_window', '保持文档边界，只看篇内最近 256 个位置（含自身）。',
                   composite(dict(kind='within_document', cu_seqlens=cu, rule=window)),
                   local_total(lengths, 256), source)
        if i == 3:
            rule = dict(combine_op='union', components=[window, dict(kind='causal_sink', count=4)])
            yield case('pack3_sink', '第 4 档逐篇重置前 4 个位置，与篇内窗口重叠时只计一次。',
                       composite(dict(kind='within_document', cu_seqlens=cu, rule=rule)),
                       local_total(lengths, 260), source)

    causal = dict(kind='causal')
    yield case('causal', '单篇全因果对照。', dict(family='causal', encoding='parameters'), triangle(N))
    yield case('window', '单篇因果窗口，含自身共 256 个位置。',
               composite(dict(kind='causal_window', width=256)), local_total([N], 256))
    yield case('band', '双向局部注意力，左 128、右 127，越界截断。',
               composite(dict(kind='band', left=128, right=127)), 256*N - triangle(128) - triangle(127))
    yield case('prefixlm', '前 1024 个位置双向可见，后续文本按因果规则读取。',
               composite(causal, dict(kind='bidirectional_spans', spans=[[0, 1024]])),
               triangle(N) + triangle(1023))
    yield case('pair', '偏好训练：两条回答共用因果提示，回答间隔离，检查提示梯度累加。',
               composite(dict(kind='causal_sink', count=1024),
                         dict(kind='within_document', cu_seqlens=[0, 1024, 2560, N], rule=causal)),
               triangle(1024) + 3072*1024 + 2*triangle(1536))
    spans = [[i, i+256] for i in range(0, N, 256)]
    yield case('chunk', '每 256 个位置内双向可见，可读全部历史段，不能读后续段。',
               composite(causal, dict(kind='bidirectional_spans', spans=spans)),
               triangle(N) + len(spans)*triangle(255))

    for name, rows, step, shift, counts, purpose in [
        ('row4', 4, 8, 0, [8], '相邻 4 行、同组 4 个 Q 头共享历史块。'),
        ('row1', 1, 8, 0, [8], '逐行轮换历史块，保持每行和每列可见数。'),
        ('hot', 4, 0, 0, [8], '所有后半段查询都选前 8 个历史块，检查反向热点。'),
        ('ragged', 4, 8, 0, [4, 12], '历史预算逐行交替为 4、12，平均仍为 8。'),
        ('partial', 4, 8, 2, [8], '同组 Q 头的起点依次错开 2 块，历史列部分重叠。'),
        ('disjoint', 4, 8, 8, [8], '同组 Q 头的起点依次错开 8 块，历史列互斥。'),
    ]:
        cfg = dict(kind='cyclic_history', history_blocks=128, group_rows=rows,
                   step=step, head_shift=shift, counts=counts)
        mask = dict(family='selected_blocks', encoding='generated', index_unit='block',
                    coordinate='logical_kv', order='index_asc', head_axis='query', invalid_index=-1,
                    block_size=16, topk=13, causal=True, generator=cfg)
        total = N//16 * triangle(16) + 16 * sum(counts[i % len(counts)] for i in range(N//2))
        yield case(name, purpose, mask, total)


if __name__ == '__main__':
    for meta in make_cases():
        directory = ROOT / 'metadata' / meta['case_id']
        directory.mkdir(exist_ok=True)
        (directory / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
