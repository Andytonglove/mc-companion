# B1 frozen artifacts

These are the exact files used by `docs/NVN_B1_REPRODUCTION_2026-11-21.md`.

- `v1-1v2-b12.pt`: v1 577 1v2 B12 checkpoint
- `v2-base-1v2.pt`: v2 717 1v2 base checkpoint
- `dual-bc-dataset.npz`: 100-episode dual scripted teacher dataset (2909 samples)
- `b1-adapter.pt`: final A2-adapter checkpoint (2v2 45/50, 3v3 48/50, 4v4 50/50)

Verify:

```bash
cd artifacts/nvn-b1 && shasum -a 256 -c SHA256SUMS
```
