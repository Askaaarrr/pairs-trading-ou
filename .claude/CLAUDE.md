# pairs-trading-ou

Cointegrated pairs, OU spreads, finite-horizon thresholds.

- Reproduce everything: `./run_all.sh` (installs requirements.txt, executes both notebooks, builds the PDFs in `results/`).
- `pairs.py` holds the shared functions; notebooks import it. Data cached in `data/prices.csv` (yfinance only if missing).
- `live/daily_signals.py` runs from `.github/workflows/daily-signals.yml`; keep its output format stable.
- Results tables in README.md must match `results/*.csv` / `summary.json` after a rerun.

## Rules for every session
- Commits use the repo owner identity: `git config user.name Askaaarrr` and `git config user.email 253550642+Askaaarrr@users.noreply.github.com`. No Co-Authored-By, Claude-Session or "Generated with Claude" lines. A hook in `.claude/settings.json` blocks such commits.
- README and docs: first person, plain English, no AI copywriting phrases, no emoji, no em dashes. Keep existing info blocks unless the owner agrees to remove them.
- State only real data sources (Yahoo Finance, company filings).

## Subagents (.claude/agents)
- data-fetcher: prices/fundamentals to CSV. fact-checker: verify numbers before publishing. code-reviewer: read-only review before commits. quant-backtester: parameter grids, summary only.
