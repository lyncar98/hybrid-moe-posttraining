# Contributing

Contributions, bug reports, and quantization/post-training reproductions on hybrid linear-attention + GQA MoE models (`Qwen3.5` / `Qwen3.6` / Mamba-Transformer hybrids) are welcome.

## Design principles

1. **Zero-GPU local auditability:** All pre-training mixture auditors (`scripts/mix_audit.py`), statistical release gates (`scripts/eval_gate.py`), and PTQ module-policy verifiers (`scripts/quantize_nvfp4_modelopt.py --dry-run-config`) must remain Python 3.11+ standard-library only so CI and laptop pre-flight checks run in under a second without CUDA dependencies.
2. **Statistical honesty over dashboard numbers:** Always report Wilson 95% confidence intervals, exact two-sided McNemar p-values on paired binary comparisons, and explicit sample-size power (`MDE` at 80% power).
3. **Sanitized & genericized:** Never commit tenant data, internal endpoints, credentials, or proprietary datasets.

## Running tests

```bash
pip install -e ".[dev]"
pytest -q
```
