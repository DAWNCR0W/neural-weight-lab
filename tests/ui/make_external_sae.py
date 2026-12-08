"""Create an explicitly authored external-format fixture for the real UI flow."""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=False)
config = {"architecture": "standard", "dtype": "float32", "d_in": 48, "d_sae": 6,
          "normalize_activations": "none", "apply_b_dec_to_input": True,
          "activation_fn_str": "relu", "activation_fn_kwargs": {},
          "model_name": "authored-ui-fixture", "hook_name": "mlp"}
rng = np.random.default_rng(81)
(destination / "cfg.json").write_text(json.dumps(config), encoding="utf-8")
save_file({"W_enc": rng.normal(0, 0.02, (48, 6)).astype("float32"),
           "W_dec": rng.normal(0, 0.02, (6, 48)).astype("float32"),
           "b_enc": np.ones(6, dtype="float32"), "b_dec": np.zeros(48, dtype="float32")},
          str(destination / "sae_weights.safetensors"))
