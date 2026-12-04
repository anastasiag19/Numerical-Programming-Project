# AI usage log (keep updating; this feeds the "AI Usage and Transparency" section)

Tool: Claude (Anthropic), chat assistant.

| Step | What the AI did | What I did to review / validate |
|---|---|---|
| Topic | Gave feedback on the title and risks (Runge phenomenon, need for a reference solution, feature choice) | Decided to keep the title and to add related baselines (spline, Chebyshev nodes, least squares) |
| Model | Proposed the minimum-jerk lunge model and three lunge types | Checked analytic v, a against a fine numerical derivative (`code/verify.py`) |
| Code | Generated first versions of: lunge_model, generate_data, numerics (barycentric Lagrange, stencils), analysis (features, k-means, ARI), experiments, run_all | Compared Lagrange with SciPy, checked stencil orders, checked determinism; ran everything |
| Correction | First step-size study used the piecewise-quintic model, where 4th-order stencils are exact | Replaced by a smooth tanh S-curve test function |
| Correction | Expectation that float32 would degrade acceleration at h = 1/240 s | Falsified by experiment (precision table); reported as such |
| Report/slides | Generated LaTeX report and Beamer slides from the results files | Re-read all claims against results/*.csv and tables; **edit this log and the report to match what you actually did and understood** |

Limitations / risks noticed: AI can give wrong equations, error bounds or norm interpretations;
all formulas must be re-derived by me before the defense.
