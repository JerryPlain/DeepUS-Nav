# SonoGym config files, vendored unmodified

From <https://github.com/SonoGym/SonoGym> (MIT), commit `e67be58`, path
`source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/`.

These are **not read at runtime** — `deepusnav.probe.acoustics` and
`deepusnav.us.sonogym_mb` carry the same numbers as Python literals so that rendering
needs no YAML parse per patient. They are here so that `tests/test_sonogym_mb.py` can
check those literals against the source of truth. If we ever edit a tissue parameter,
that test fails and forces the edit to be a deliberate, documented divergence.

Two gotchas if you parse them yourself:

- impedances are written like `0.04e5`, which is **not** a legal YAML 1.1 float, so
  `yaml.safe_load` returns strings for the whole `label_to_ac_params_dict`;
- `resolution: 0.0005` carries the comment "0.0005 for learning-based 0.0004 for
  model-based". 0.0005 is the committed value and the one we match.
