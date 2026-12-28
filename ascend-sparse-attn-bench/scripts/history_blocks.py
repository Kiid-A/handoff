"""Deterministic training controls. No selection scores or model trace required."""
import numpy as np


def generate(m):
    s, mask = m['shape'], m['mask']
    cfg = mask['generator']
    n, width, cap = s['L_q'], mask['block_size'], mask['topk']
    pool = cfg['history_blocks']
    split = pool * width
    if m['source']['kind'] != 'synthetic' or m['q_start'] or n != s['L_kv']:
        raise ValueError('cyclic_history 只用于合成全序列自注意力')
    if split >= n or max(cfg['counts']) > pool or max(cfg['counts']) >= cap:
        raise ValueError('历史池需短于序列，历史预算不得超过池大小，topk 须为当前块留一位')
    # Every row sees its own causal block. Only rows after the split add history.
    row = np.arange(n)
    head = np.arange(s['H_q'])[:, None] % (s['H_q'] // s['H_kv'])
    offset = row - split
    count = np.where(offset < 0, 0, np.take(cfg['counts'], offset % len(cfg['counts'])))
    start = (offset // cfg['group_rows'] * cfg['step'] + head * cfg['head_shift']) % pool
    slot = np.arange(cap)
    ids = np.where(slot < count[:, None], (start[..., None] + slot) % pool, pool)
    ids.sort(axis=-1)  # wrapped ranges must still be ascending before padding
    ids = np.where(slot == count[:, None], (row // width)[:, None],
                   np.where(slot < count[:, None], ids, -1)).astype(np.int32)
    total = int((count * width + row % width + 1).sum())
    if m['stats'].get('visible_elements', total) != total:
        raise ValueError('visible_elements 与历史预算和当前因果块不一致')
    return np.broadcast_to(ids, (s['B'], *ids.shape)).copy()
