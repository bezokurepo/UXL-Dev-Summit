# CPU oneDNN sLSTM — presentation example
A minimal, standalone demonstration of sLSTM affine forward/backward operations using CPU oneDNN through PyTorch, with dense tensor state updates and autograd.
Open **`02_CPU_oneDNN_sLSTM.ipynb`** and run its cells in order.
## Requirements
- Python 3.10 or newer.
- PyTorch with CPU oneDNN/MKLDNN support. The reference environment used PyTorch 2.6.0; exact versions from the public-copy validation are recorded in `validation.json`.
- Jupyter Notebook or JupyterLab to run interactively. GitHub can render the saved notebook without either.
`requirements.txt` records the tested Torch version. Install dependencies in your own environment as appropriate for your platform; no CUDA toolkit, GPU, NX-AI checkout, corpus download or other project files are required.
## What it demonstrates
- Exponential input gating, sigmoid forget gating, stabilized c/n/m/h updates, zero initial state.
- Reference-informed small-normal input projection, zero recurrent weights and distributed forget biases.
- Explicit oneDNN linear forward and backward dispatch, confirmed by CPU profiler events.
- Output, input-gradient and parameter-gradient agreement with the same recurrence using native dense PyTorch affines.
- A finite synthetic projected-late-state sensitivity at the early input.
The example uses one direction, batch two, 17 positions (lag T=16), 128 input features and 256 hidden units. It has no training loop, task head or optimizer.
## Limits
This is **not** a specialized fused oneDNN sLSTM kernel, direct SYCL implementation, full xLSTM architecture, trained coreference model, long-context benchmark or Intel Arc validation.
Saved elapsed time is an illustrative single invocation under profiling, not a throughput benchmark or oneDNN speedup measurement. Native and oneDNN branches share the same recurrence; parity does not independently prove the recurrence against upstream CUDA.
Some CUDA-enabled Torch builds emit a CPU-profiler GPU discovery warning even when only CPU activities are requested. The preserved private execution retains historical diagnostics; this public copy omits that unrelated saved warning. There is no silent backend fallback: required oneDNN operations are asserted.
## Provenance and changes
The CPU recurrence/adapter originates in the project's `matched_coref/models.py` and `slstm_init_compare.py`, extracted into a standalone notebook. Their source hashes and the original notebook hash are retained as provenance in notebook metadata.
The initialization follows the NX-AI/xlstm reference at commit **`ab22eadbd245f293dd8dec38ed29963d73758a12`**, adapted to a single dense direction. This does not reproduce the full residual/multi-head xLSTM block.
- [xLSTM paper](https://arxiv.org/abs/2405.04517)
- [Pinned reference initialization](https://github.com/NX-AI/xlstm/blob/ab22eadbd245f293dd8dec38ed29963d73758a12/xlstm/blocks/slstm/cell.py)
- [Pinned CUDA implementation](https://github.com/NX-AI/xlstm/tree/ab22eadbd245f293dd8dec38ed29963d73758a12/xlstm/blocks/slstm/src/cuda)
Public-copy changes: corrected the checkout-dependency statement, added requirements and licensing, removed local execution timestamps, regenerated successful outputs, and recorded the actual validation runtime versions. The recurrence and affine mathematics are unchanged.
## License and attribution
**SPDX-License-Identifier: CC-BY-SA-4.0**
The original presentation material and original notebook contributions in this folder are licensed under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). Full text: `LICENSE`.
Suggested attribution: **“CPU oneDNN sLSTM — presentation example, Bezoku contributors, CC BY-SA 4.0.”** Retain attribution, link to the license, and identify modifications when sharing adaptations.
Third-party rights are not relicensed: see `THIRD_PARTY_NOTICES.md` and `LICENSES/Apache-2.0.txt` for NX-AI reference provenance. PyTorch and Jupyter are external dependencies under their own licenses and are not bundled here.
## Upload scope
Upload **only the contents of this folder** to the public presentation repository. No corpus examples, vocabulary, checkpoints, private probes, VM backups, credentials or local reference inventory are included.
`SHA256SUMS` inventories the public files. This preparation does not publish or push anything to GitHub.
