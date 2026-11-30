# Third-party notices
## NX-AI/xlstm reference
Reference revision: `ab22eadbd245f293dd8dec38ed29963d73758a12`.
Upstream: https://github.com/NX-AI/xlstm
Upstream license: Apache License, Version 2.0. A copy of the pinned upstream LICENSE is retained at `LICENSES/Apache-2.0.txt`.
Upstream copyright notice:
> Copyright 2024 NXAI GmbH and its affiliates 2024
The notebook's initialization is reference-informed: small-normal input weights, zero recurrent weights and power-law distributed forget biases, adapted for one dense direction. It is not the complete upstream block. The scalar recurrence and CPU adapter were extracted from the local prototype; no upstream CUDA/C++ kernel files or checkout are bundled or required.
The CC BY-SA 4.0 license covers the original presentation/notebook contributions, not an exclusive replacement for applicable upstream notices or rights. Retain this notice and the upstream license alongside this reference-informed example.
No endorsement by NXAI, Intel, PyTorch or Creative Commons is implied.
## External dependencies
PyTorch and Jupyter are installed separately, not redistributed in this folder. Their licenses and third-party notices continue to apply to those packages.
