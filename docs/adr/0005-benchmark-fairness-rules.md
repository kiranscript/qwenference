# Benchmark rules: fixed grid, default baseline, publish every cell

A speed claim against llama.cpp is only worth making if it survives hostile reading, so the comparison follows these rules:

- **The grid is committed before any benchmark runs.** Every cell is published, including losses. Cells we don't support yet are published as "not yet supported", not left out.
- **The baseline is llama.cpp at its default settings.** It is built from a pinned commit for each GPU's exact architecture. The tuned baseline, with llama.cpp's fastest settings for the cell found by sweeping, is shown next to it. Our engine runs one fixed configuration for every cell, with no per-cell tuning.
- **A win** means our median beats the baseline's over 5 runs and the min–max ranges don't overlap. A cell that beats only the baseline is worded "faster than llama.cpp's defaults". Only a cell that also beats the tuned baseline may say "faster than llama.cpp".
- **Both engines load the same GGUF file** (ADR 0004). For MTP rows on the dev checkpoint, where no published GGUF includes the MTP head, we convert and quantize one with llama.cpp's own tools and publish it along with the commands that made it.
- **Both engines are measured by llama-bench's definitions** of `pp` and `tg`, on the same machine in the same session, and the results are saved in llama-bench's JSON format.

## Considered Options

We considered headlining only the cells we win, and comparing only against llama.cpp's tuned settings. The first reads as cherry-picking. The second would hide the result most users actually experience, since most people run llama.cpp at its defaults.
