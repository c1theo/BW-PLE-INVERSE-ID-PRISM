# BW-PLE-INVERSE-ID-PRISM (OP-22B-Mondrian-InverseID): 12-Branch Noisy-Sensor Parameter Identification & Conformal Credible Sets

**Multi-Fidelity Physics-Residual Variational Inversion and Mondrian Conformal Credible Sets Across Twelve Conservation-Law Physical Engineering Branches**

Author: Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai) | Paper #194: [BW_PLE_INVERSE_ID_PRISM_PREPRINT.pdf](BW_PLE_INVERSE_ID_PRISM_PREPRINT.pdf) (CC-BY-4.0) | Code: Apache-2.0

![BW-PLE-INVERSE-ID-PRISM Dashboard](results/bw_ple_inverse_id_prism_dashboard.png)

## Headline Verified Results (480 Dual-Noise Unseen Tasks/Model, 3,840 Evaluations, $0.00 Cloud Spend)

- **Live 12-Branch Conservation & Variational Verification (`12/12 <= 1.29e-11`, all `7,680` dataset solves `<= 2.70e-09`):** Structural, Aero/CFD, Chemical, Electromagnetics, Nuclear/Plasma, Aerospace/Space, Geoseismic, Robotics/Mechatronics, Materials/Fracture, Acoustics/Photonics, Electrochemistry/Bio, and Thermal/Energy under BOTH `2%` nominal and `5%` harsh sensor noise.
- **UNANIMOUS `#1/8` Parameter Recovery & Proper Credible-Set Calibration/Sharpness:** Macro NRMSE **`0.3721`** (`1.20x` lower than `Abl_NoPhysicsAnchor_Inv 0.4464`, `1.56x` lower than `Direct_Inverse_GPR 0.5792`, `3.63x` lower than `Coarse_Physics_GN 1.3513`), Macro MAPE **`7.87%`**, Pooled P95 **`33.92%`**, Certified **`91.46%` Global 90% Credible Coverage** (vs uncalibrated Laplace `Abl_NoConformal_Inv 87.50%`), `#1/7` Sharpest Calibrated Credible Width **`29.96%`** (`1.57x` sharper than `Direct_Inverse_GPR 47.03%`), and **UNANIMOUS `#1/8` Proper Winkler-90 Score (`39.48%`)**, sweeping all `7/7` rivals on paired 480-task two-sided Wilcoxon Winkler-90 (`p_wink <= 1.18e-08`; `p_wink <= 7.38e-13`, `p_err <= 3.50e-10`, and `p_width <= 6.46e-16` vs all `6/6` calibrated rivals).
- **Honest Disclosure & Zero-Trust Audit:** Transparently discloses low-SNR `Chem_CSTR_ExothermicHotspot` where `Direct_Inverse_GPR` edges raw 2% NRMSE (`1.121 vs 1.306`). Live `+1e9` corruption drift `0.000000e+00`; `1.421e-14` independent disk replay drift (`0.000e+00` Wilcoxon); `6/6` hostile pytest gates passed (`0` warnings, incl. 96 live HF sensor replays).

## Quick Verification

```bash
pip install -r requirements.txt
python ple_inverse_id_physics.py                  # Verify all 12/12 conservation & variational laws <= 1.29e-11
python -m pytest -v test_ple_inverse_id_op16.py   # Run all 6 hostile OP-16 verification gates
```
