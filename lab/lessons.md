
## From run run-groq-2
- A modest form‑based K boost (mult = 2) with a low threshold (0.3) lets improving players adjust faster and cuts the +2.11 pp over‑rating of the <1800 band.
- Keeping the logistic divisor at 500 preserves good calibration for higher‑rated players; lowering it (e.g., to 450) reduced overall gain.
- Raising the K‑floor to 30 for players below 1500 provides a gentle extra lift without breaking fairness constraints.
- Simple, age‑blind tweaks (divisor, k_floor, form_k) achieve consistent gains across all seasons; more complex band‑specific divisors gave diminishing returns.

## From run agent-1
- A higher logistic divisor (550) consistently flattens the expected‑score curve and improves Brier across all seasons; the gain is larger than with the default 400.
- Adding a modest form‑based K boost (threshold 0.3, mult 2) further helps players with strong recent form without harming calibration, especially reducing the +1.88 pp underrating of high‑form players.
- Combining divisor and form_k yields the best overall Brier improvement (‑1.588 % vs FIDE) and passes the fairness gate; more complex tweaks (e.g., band‑specific divisors) gave diminishing returns.
- When testing, always run a diagnosis after a change; it reveals which rating bands or time‑away groups still have systematic errors and guides the next tweak.

## From run agent-2
- A higher logistic divisor (e.g., 550) consistently flattens the expected‑score curve, reducing over‑prediction for large rating gaps and improving overall Brier score.
- A modest form‑based K boost (threshold 0.3, multiplier 2) helps fast‑improving players without harming calibration, especially cutting the +1.88 pp underrating of high‑form players.
- A K‑floor of 30 for players rated below 1500 gives low‑rated players a gentle extra lift and does not breach the fairness gate.
- Complex band‑specific divisors or return‑offset tweaks yielded smaller gains and sometimes failed fairness; simpler age‑blind adjustments are more robust across seasons.
