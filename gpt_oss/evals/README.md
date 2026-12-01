# `gpt_oss.evals`

This module is a reincarnation of [simple-evals](https://github.com/openai/simple-evals) adapted for gpt-oss. It lets you
run GPQA and HealthBench against a runtime that supports Responses API on `localhost:8080/v1`.

The evaluation CLI writes its HTML report, summary metrics, and full results to the
system temporary directory. Set `TMPDIR` to an existing writable directory to choose
where these files are saved.
