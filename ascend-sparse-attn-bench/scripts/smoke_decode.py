"""Materialize and replay the 4K sink/window decode fixture on CPU."""
import torch
from torch.nn.functional import scaled_dot_product_attention

from cases import ROOT, load_case, visible
from replay_examples import selected_attention


def main():
    case = "text_streaming_sinkwindow_128k"
    meta, idx = load_case(case, length=4096, dtype="bf16", require_payloads=True)
    s, spec = meta["shape"], meta["inputs"]
    rng = torch.Generator().manual_seed(spec["seed"])
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[spec["dtype"]]
    def sample(heads, length, width):
        return torch.randn(s["B"], heads, length, width, generator=rng,
                           dtype=torch.float32).to(dtype)

    q = sample(s["H_q"], s["L_q"], s["D_qk"])
    k = sample(s["H_kv"], s["L_kv"], s["D_qk"])
    v = sample(s["H_kv"], s["L_kv"], s["D_v"])
    mask = torch.from_numpy(visible(meta, idx, 0, 0, 0))
    # Independent expected positions for the chosen case, not from visible().
    ids = list(range(4)) + list(range(3072, 4096))
    assert mask.nonzero().flatten().tolist() == ids
    expected, lse = selected_attention(q.float(), k.float(), v.float(), [ids])
    path = ROOT / ".cache" / case / "decode_4k_bf16.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(dict(meta=meta, q=q, k=k, v=v, mask=mask, O=expected, LSE=lse), path)

    data = torch.load(path, map_location="cpu", weights_only=True)
    def run(keep):
        return scaled_dot_product_attention(data["q"].float(), data["k"].float(),
                                            data["v"].float(), attn_mask=keep,
                                            enable_gqa=True, dropout_p=0.)
    actual = run(data["mask"])
    torch.testing.assert_close(actual, data["O"], atol=1e-5, rtol=1e-5)
    wrong = data["mask"].clone()
    wrong[:4] = False
    bad = run(wrong)
    if torch.allclose(bad, data["O"], atol=1e-5, rtol=1e-5):
        raise AssertionError("missing sink went undetected")
    print(f"{path} ({path.stat().st_size} bytes)")
    print(f"visible={int(data['mask'].sum())}, O={list(actual.shape)}, "
          f"max_abs={(actual-data['O']).abs().max():.6g}, "
          f"without_sink_max_abs={(bad-data['O']).abs().max():.6g}")


if __name__ == "__main__":
    main()
