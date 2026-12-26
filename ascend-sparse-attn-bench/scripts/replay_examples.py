"""从三个教学用例生成输入，用预先写下的可见位置独立核对输出。"""
import torch

from cases import load_case
from golden_ref import reference

# 每行列出原始 KV 坐标，不调用掩码转换函数。
ROWS = {
    "text_reference_causal_8": [list(range(i + 1)) for i in range(8)],
    "text_reference_sinkwindow_8": [
        [0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 2, 3, 4],
        [0, 3, 4, 5], [0, 4, 5, 6], [0, 5, 6, 7]],
    "text_dsa_selected_8": [[0, 3], [1, 3, 4], [0, 4, 5], [2, 4, 6], [0, 6, 7]],
}

def selected_attention(q, k, v, rows):
    outputs, normalizers = [], []
    for row, ids in enumerate(rows):
        keys = k[:, :, ids].repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        values = v[:, :, ids].repeat_interleave(q.shape[1] // v.shape[1], dim=1)
        scores = (q[:, :, row, None] * keys).sum(-1) / q.shape[-1] ** 0.5
        outputs.append((scores.softmax(-1)[..., None] * values).sum(-2))
        normalizers.append(scores.logsumexp(-1))
    return torch.stack(outputs, dim=2), torch.stack(normalizers, dim=2)

def replay(case, rows):
    meta, indices = load_case(case, require_payloads=True)
    s = meta["shape"]
    generator = torch.Generator().manual_seed(meta["inputs"]["seed"])
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[meta["dtype"]]
    def tensor(heads, length, width):
        x = torch.randn(s["B"], heads, length, width, generator=generator)
        return x.to(dtype).float()

    q = tensor(s["H_q"], s["L_q"], s["D_qk"])
    k = tensor(s["H_kv"], s["L_kv"], s["D_qk"])
    v = tensor(s["H_kv"], s["L_kv"], s["D_v"])
    out, lse = reference(meta, indices, q, k, v)
    expected, expected_lse = selected_attention(q, k, v, rows)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, expected_lse, atol=1e-5, rtol=1e-5)
    print(f"{case}  O 最大绝对误差 {(out-expected).abs().max():.3g}  LSE {(lse-expected_lse).abs().max():.3g}")
    if case == "text_reference_sinkwindow_8":
        wrong = rows.copy()
        wrong[5] = [3, 4, 5]
        bad_out, _ = selected_attention(q, k, v, wrong)
        if torch.allclose(out, bad_out, atol=1e-5, rtol=1e-5):
            raise AssertionError("漏掉 sink 后仍通过")
        print(f"query 5 漏掉 sink 后被检出，O 最大绝对误差 {(out-bad_out).abs().max():.3g}")

if __name__ == "__main__":
    for name, rows in ROWS.items():
        replay(name, rows)
