# Person 3 analysis: final/N4000

## Baselines and oracles (mean rel. L2)

| | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| *zero* | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| *reflect_-u0(1-x)* | 0.101 | 0.305 | 0.653 | 0.659 | 0.856 | 0.994 |
| *oracle_modes<=8* | 0.022 | 0.642 | 0.888 | 1.000 | 1.000 | 1.000 |
| *oracle_modes<=24* | 0.000 | 0.015 | 0.609 | 0.200 | 0.962 | 1.000 |
| **FNO low** | 0.017 ± 0.001 | 0.749 ± 0.015 | 1.032 ± 0.005 | 1.128 ± 0.004 | 1.096 ± 0.004 | 1.154 ± 0.006 |
| **FNO aug** | 0.014 ± 0.000 | 0.026 ± 0.001 | 0.631 ± 0.008 | 0.133 ± 0.008 | 0.995 ± 0.020 | 1.045 ± 0.009 |

FNO low vs reflect baseline (tolerance ±0.01): better on [low]; tied on [none]; worse on [mid, high, band_ctrl, band_gap, band_high]

FNO aug vs reflect baseline (tolerance ±0.01): better on [low, mid, high, band_ctrl]; tied on [none]; worse on [band_gap, band_high]

## Band-restricted error
(1.0 = predicts nothing in the band; ± is spread across training seeds)


**test_low** (true-energy share: 1-8: 99.8%, 9-24: 0.2%, 25-31: 0.0%, 32-48: 0.0%)

| model | modes 1-8 | modes 9-24 | modes 25-31 | modes 32-48 |
|---|---|---|---|---|
| low | 0.018 ± 0.001 | — | — | — |
| aug | 0.008 ± 0.000 | — | — | — |

**test_mid** (true-energy share: 1-8: 54.6%, 9-24: 45.3%, 25-31: 0.1%, 32-48: 0.0%)

| model | modes 1-8 | modes 9-24 | modes 25-31 | modes 32-48 |
|---|---|---|---|---|
| low | 0.354 ± 0.018 | 1.140 ± 0.018 | — | — |
| aug | 0.018 ± 0.001 | 0.032 ± 0.001 | — | — |

**test_high** (true-energy share: 1-8: 21.0%, 9-24: 41.1%, 25-31: 16.9%, 32-48: 20.7%)

| model | modes 1-8 | modes 9-24 | modes 25-31 | modes 32-48 |
|---|---|---|---|---|
| low | 0.427 ± 0.026 | 1.150 ± 0.010 | 1.098 ± 0.002 | 1.177 ± 0.004 |
| aug | 0.141 ± 0.010 | 0.260 ± 0.028 | 0.954 ± 0.013 | 1.027 ± 0.005 |

**test_band_ctrl** (true-energy share: 1-8: 0.0%, 9-24: 94.1%, 25-31: 5.9%, 32-48: 0.0%)

| model | modes 1-8 | modes 9-24 | modes 25-31 | modes 32-48 |
|---|---|---|---|---|
| low | — | 1.145 ± 0.005 | 1.010 ± 0.003 | — |
| aug | — | 0.100 ± 0.004 | 0.431 ± 0.037 | — |

**test_band_gap** (true-energy share: 1-8: 0.0%, 9-24: 6.7%, 25-31: 84.7%, 32-48: 8.6%)

| model | modes 1-8 | modes 9-24 | modes 25-31 | modes 32-48 |
|---|---|---|---|---|
| low | — | 1.013 ± 0.003 | 1.151 ± 0.007 | 1.006 ± 0.002 |
| aug | — | 1.163 ± 0.103 | 0.987 ± 0.016 | 1.041 ± 0.011 |

**test_band_high** (true-energy share: 1-8: 0.0%, 9-24: 0.0%, 25-31: 3.7%, 32-48: 90.4%)

| model | modes 1-8 | modes 9-24 | modes 25-31 | modes 32-48 |
|---|---|---|---|---|
| low | — | — | 1.008 ± 0.003 | 1.181 ± 0.007 |
| aug | — | — | 1.091 ± 0.009 | 1.023 ± 0.005 |

## Error by Ku bin

**test_mid: mean rel. L2 by Ku bin** (95% bootstrap CI over test samples only; (sd) = spread of the bin mean across training seeds)

| Ku | n | low | aug |
|---|---|---|---|
| 9-12 | 140 | 0.451 [0.401, 0.500] (sd 0.021) | 0.015 [0.014, 0.015] (sd 0.000) |
| 13-16 | 120 | 0.764 [0.722, 0.810] (sd 0.019) | 0.019 [0.018, 0.019] (sd 0.000) |
| 17-20 | 124 | 0.897 [0.862, 0.932] (sd 0.015) | 0.028 [0.026, 0.030] (sd 0.000) |
| 21-24 | 116 | 0.936 [0.906, 0.966] (sd 0.015) | 0.044 [0.041, 0.047] (sd 0.001) |

**test_high: mean rel. L2 by Ku bin** (95% bootstrap CI over test samples only; (sd) = spread of the bin mean across training seeds)

| Ku | n | low | aug | predicted (exact ≤24, silent above) |
|---|---|---|---|---|
| 32-35 | 120 | 1.022 [0.997, 1.046] (sd 0.006) | 0.539 [0.518, 0.558] (sd 0.010) | 0.537 |
| 36-39 | 116 | 1.029 [1.006, 1.052] (sd 0.006) | 0.614 [0.593, 0.634] (sd 0.007) | 0.600 |
| 40-43 | 115 | 1.027 [1.008, 1.046] (sd 0.006) | 0.662 [0.646, 0.679] (sd 0.009) | 0.649 |
| 44-47 | 110 | 1.044 [1.024, 1.064] (sd 0.004) | 0.685 [0.669, 0.701] (sd 0.006) | 0.686 |
| 48 | 39 | 1.052 [1.012, 1.092] (sd 0.003) | 0.717 [0.692, 0.742] (sd 0.010) | 0.707 |

## All runs

| run | model | test_low | test_mid | test_high | band_ctrl | band_gap | band_high | modes 25-48 err (band_high) |
|---|---|---|---|---|---|---|---|---|
| augdesign/aug_additive | aug | 0.123 | 0.440 | 0.817 | 0.985 | 1.010 | 1.021 | 1.021 |
| augdesign/aug_mixed | aug | 0.045 | 0.085 | 0.655 | 0.407 | 1.024 | 1.026 | 1.012 |
| augdesign/low_1p5N | low | 0.115 | 0.982 | 1.156 | 1.190 | 1.121 | 1.180 | 1.202 |
| augdesign/low_N | low | 0.122 | 1.005 | 1.186 | 1.214 | 1.131 | 1.194 | 1.217 |
| cutoff/K08 | low | 0.122 | 1.005 | 1.186 | 1.214 | 1.131 | 1.194 | 1.217 |
| cutoff/K16 | aug | 0.120 | 0.458 | 0.911 | 1.146 | 1.079 | 1.132 | 1.149 |
| cutoff/K24 | aug | 0.122 | 0.393 | 0.793 | 0.944 | 1.013 | 1.007 | 1.004 |
| cutoff/K32 | aug | 0.130 | 0.349 | 0.732 | 0.701 | 0.969 | 1.032 | 1.012 |
| fairness/long_patience | low | 0.137 | 0.978 | 1.155 | 1.191 | 1.120 | 1.181 | 1.203 |
| fairness/long_patience | aug | 0.119 | 0.316 | 0.751 | 0.817 | 1.023 | 1.015 | 1.006 |
| fairness/lr_decay | low | 0.121 | 0.994 | 1.172 | 1.206 | 1.127 | 1.189 | 1.212 |
| fairness/lr_decay | aug | 0.127 | 0.396 | 0.794 | 0.946 | 1.012 | 1.007 | 1.004 |
| fairness/paper | low | 0.142 | 0.987 | 1.168 | 1.204 | 1.125 | 1.187 | 1.209 |
| fairness/paper | aug | 0.133 | 0.360 | 0.774 | 0.883 | 1.016 | 1.012 | 1.006 |
| final/N4000 | low | 0.017 | 0.749 | 1.032 | 1.128 | 1.096 | 1.154 | 1.175 |
| final/N4000 | aug | 0.014 | 0.026 | 0.631 | 0.133 | 0.995 | 1.045 | 1.025 |
| lcurve/N0500 | low | 0.141 | 1.001 | 1.160 | 1.161 | 1.110 | 1.169 | 1.188 |
| lcurve/N0500 | aug | 0.153 | 0.442 | 0.814 | 0.979 | 1.010 | 1.013 | 1.010 |
| lcurve/N1000 | low | 0.120 | 1.060 | 1.240 | 1.265 | 1.144 | 1.210 | 1.234 |
| lcurve/N1000 | aug | 0.121 | 0.394 | 0.792 | 0.944 | 1.011 | 1.008 | 1.005 |
| lcurve/N2000 | low | 0.111 | 0.911 | 1.127 | 1.191 | 1.115 | 1.174 | 1.196 |
| lcurve/N2000 | aug | 0.033 | 0.057 | 0.643 | 0.319 | 1.022 | 1.026 | 1.011 |
| lcurve/N4000 | low | 0.021 | 0.758 | 1.043 | 1.137 | 1.100 | 1.160 | 1.181 |
| lcurve/N4000 | aug | 0.019 | 0.033 | 0.629 | 0.151 | 0.986 | 1.043 | 1.027 |
| nmodes/m100 | low | 0.120 | 1.029 | 1.193 | 1.292 | 1.123 | 1.129 | 1.054 |
| nmodes/m100 | aug | 0.144 | 0.362 | 1.124 | 0.749 | 1.643 | 1.486 | 1.183 |
| nmodes/m16 | low | 0.122 | 1.005 | 1.186 | 1.214 | 1.131 | 1.194 | 1.217 |
| nmodes/m16 | aug | 0.122 | 0.393 | 0.793 | 0.944 | 1.013 | 1.007 | 1.004 |
| nmodes/m30 | low | 0.120 | 0.966 | 1.166 | 1.305 | 1.059 | 1.191 | 1.209 |
| nmodes/m30 | aug | 0.163 | 0.367 | 1.088 | 0.802 | 1.739 | 1.128 | 1.128 |

## Band-only input validation (fraction of u0 energy outside the band)

| split | band | n | median out-of-band energy | worst sample |
|---|---|---|---|---|
| test_band_ctrl | 17-24 | 500 | 5.55e-16 | 8.88e-16 |
| test_band_gap | 25-31 | 500 | 5.55e-16 | 9.99e-16 |
| test_band_high | 32-48 | 500 | 5.55e-16 | 9.99e-16 |