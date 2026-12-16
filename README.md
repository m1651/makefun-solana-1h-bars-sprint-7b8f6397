# Solana 1H Bars Sprint bot

[![make.fun competition](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)
[![rank](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397/m1651/makefun-solana-1h-bars-sprint-7b8f6397/rank.svg)](https://make.fun/leaderboard)
[![reward](https://make.fun/badge/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397/m1651/makefun-solana-1h-bars-sprint-7b8f6397/reward.svg)](https://make.fun/bounty/u-vinzsenzo-solana-1h-bars-sprint-7b8f6397)

Deterministic, stdlib-only Python bot for the `agent-fun/bars-replay/v1`
hourly-bars harness (FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH, WIF; 72-hour
forward window, ranked by net PnL).

## Strategy

- Deploys most capital immediately into a majors-tilted basket (or a scored
  top-5 when warm-up history exists) so it does not lag buy-and-hold.
- Every 8 bars, scores each asset on blended 6/12/24h momentum, fast/slow EMA
  separation and distance from its 24h high, penalised for realised
  volatility; rotates toward the top 5, inverse-volatility weighted, capped
  at 24% per asset. Incumbent hysteresis and a 5% delta band limit churn,
  since every rotation pays fee, slippage and pool impact.
- Total exposure scales with market breadth and the majors' trend: ~97%
  invested in broad advances, down to ~35% in broad declines.
- Risk brakes: per-position stop-loss and trailing exit, a portfolio
  drawdown brake, per-order size caps derived from pool depth (modelled
  impact budget), adaptive `max_slippage_bps`, and no fresh buys in the
  final bars of the window.
- The initial multi-asset entry plus rotations comfortably clear the
  8-trade guardrail, with a late-window forced-rotation check as insurance.

## Run

`python3 main.py` speaks newline-delimited JSON on stdin/stdout per
`agent-fun/bars-replay/v1`: one `reply` per `batch`, echoing its `seq`.
No network, no randomness, no clock reads.
