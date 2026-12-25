### The GPT-OSS loader takes the expert gate from the model's config

transformers 5.19.0 moved the two constants of GPT-OSS's expert gate into the model's config (`swiglu_alpha`, `swiglu_limit`). `build_native_qlora_model` kept its own fixed values, 1.702 and 7.0.
Those are the config's defaults, so nothing changes for a checkpoint that uses them; one with other values was computed wrongly. The loader now reads both fields when they are there.
