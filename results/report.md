# Results summary

## Experiment: fairness

### fairness/paper

n_modes=16, lr=0.001, patience=10, scheduler=none, n_train={'low': 1000, 'aug': 1000}, seeds=3

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1416 ± 0.003 | 0.9867 ± 0.051 | 1.1677 ± 0.051 | 1.2035 ± 0.049 | 1.1245 ± 0.014 | 1.1866 ± 0.017 |
| aug | 0.1333 ± 0.026 | 0.3596 ± 0.060 | 0.7739 ± 0.033 | 0.8830 ± 0.112 | 1.0161 ± 0.011 | 1.0125 ± 0.007 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 45, mean time 1.8 min/model; aug: mean epochs 59, mean time 2.4 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.190 | 1.173 | 1.209 |
| aug | 1.007 | 1.003 | 1.006 |

### fairness/long_patience

n_modes=16, lr=0.001, patience=30, scheduler=none, n_train={'low': 1000, 'aug': 1000}, seeds=3

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1373 ± 0.004 | 0.9778 ± 0.039 | 1.1554 ± 0.034 | 1.1912 ± 0.032 | 1.1195 ± 0.007 | 1.1807 ± 0.009 |
| aug | 0.1190 ± 0.024 | 0.3161 ± 0.061 | 0.7511 ± 0.033 | 0.8172 ± 0.103 | 1.0232 ± 0.010 | 1.0152 ± 0.005 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 71, mean time 2.9 min/model; aug: mean epochs 86, mean time 3.5 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.184 | 1.167 | 1.203 |
| aug | 1.007 | 1.005 | 1.006 |

### fairness/lr_decay

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1000, 'aug': 1000}, seeds=3

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1214 ± 0.002 | 0.9940 ± 0.048 | 1.1721 ± 0.048 | 1.2057 ± 0.043 | 1.1267 ± 0.012 | 1.1894 ± 0.015 |
| aug | 0.1274 ± 0.008 | 0.3957 ± 0.003 | 0.7939 ± 0.001 | 0.9463 ± 0.004 | 1.0120 ± 0.002 | 1.0074 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 4.0 min/model; aug: mean epochs 87, mean time 3.6 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.192 | 1.175 | 1.212 |
| aug | 1.007 | 1.004 | 1.004 |

## Experiment: augdesign

### augdesign/low_N

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1223 ± 0.002 | 1.0046 ± 0.056 | 1.1861 ± 0.054 | 1.2137 ± 0.051 | 1.1313 ± 0.013 | 1.1940 ± 0.016 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 4.0 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.195 | 1.181 | 1.217 |

### augdesign/low_1p5N

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1500}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1150 ± 0.001 | 0.9819 ± 0.016 | 1.1561 ± 0.016 | 1.1901 ± 0.004 | 1.1209 ± 0.002 | 1.1802 ± 0.003 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 4.5 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.189 | 1.167 | 1.202 |

### augdesign/aug_mixed

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'aug': 1500}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| aug | 0.0446 ± 0.007 | 0.0851 ± 0.008 | 0.6551 ± 0.002 | 0.4072 ± 0.012 | 1.0241 ± 0.004 | 1.0259 ± 0.001 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: aug: mean epochs 100, mean time 4.3 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| aug | 1.001 | 0.996 | 1.012 |

### augdesign/aug_additive

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'aug': 1500}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| aug | 0.1227 ± 0.005 | 0.4400 ± 0.007 | 0.8169 ± 0.001 | 0.9847 ± 0.002 | 1.0100 ± 0.001 | 1.0214 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: aug: mean epochs 100, mean time 4.8 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| aug | 1.012 | 1.012 | 1.021 |

## Experiment: nmodes

### nmodes/m100

n_modes=100, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1000, 'aug': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1200 ± 0.003 | 1.0286 ± 0.063 | 1.1928 ± 0.055 | 1.2917 ± 0.014 | 1.1228 ± 0.060 | 1.1289 ± 0.061 |
| aug | 0.1436 ± 0.003 | 0.3620 ± 0.001 | 1.1243 ± 0.045 | 0.7490 ± 0.003 | 1.6431 ± 0.100 | 1.4863 ± 0.047 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 2.2 min/model; aug: mean epochs 56, mean time 1.4 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.077 | 1.051 | 1.054 |
| aug | 1.271 | 1.403 | 1.183 |

### nmodes/m16

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1000, 'aug': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1223 ± 0.002 | 1.0046 ± 0.056 | 1.1861 ± 0.054 | 1.2137 ± 0.051 | 1.1313 ± 0.013 | 1.1940 ± 0.016 |
| aug | 0.1220 ± 0.001 | 0.3934 ± 0.001 | 0.7933 ± 0.001 | 0.9436 ± 0.000 | 1.0127 ± 0.002 | 1.0074 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 3.4 min/model; aug: mean epochs 96, mean time 2.4 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.195 | 1.181 | 1.217 |
| aug | 1.008 | 1.004 | 1.004 |

### nmodes/m30

n_modes=30, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1000, 'aug': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1204 ± 0.002 | 0.9656 ± 0.019 | 1.1660 ± 0.001 | 1.3049 ± 0.032 | 1.0586 ± 0.024 | 1.1907 ± 0.006 |
| aug | 0.1633 ± 0.002 | 0.3673 ± 0.002 | 1.0881 ± 0.009 | 0.8019 ± 0.017 | 1.7386 ± 0.011 | 1.1282 ± 0.015 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 5.1 min/model; aug: mean epochs 56, mean time 1.0 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.166 | 1.025 | 1.209 |
| aug | 1.278 | 1.408 | 1.128 |

## Experiment: cutoff

### cutoff/K08

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1223 ± 0.002 | 1.0046 ± 0.056 | 1.1861 ± 0.054 | 1.2137 ± 0.051 | 1.1313 ± 0.013 | 1.1940 ± 0.016 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 2.2 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.195 | 1.181 | 1.217 |

### cutoff/K16

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'aug': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| aug | 0.1202 ± 0.000 | 0.4585 ± 0.005 | 0.9108 ± 0.001 | 1.1462 ± 0.002 | 1.0789 ± 0.004 | 1.1317 ± 0.006 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: aug: mean epochs 83, mean time 1.9 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| aug | 1.130 | 1.115 | 1.149 |

### cutoff/K24

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'aug': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| aug | 0.1220 ± 0.001 | 0.3934 ± 0.001 | 0.7933 ± 0.001 | 0.9436 ± 0.000 | 1.0127 ± 0.002 | 1.0074 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: aug: mean epochs 96, mean time 2.2 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| aug | 1.008 | 1.004 | 1.004 |

### cutoff/K32

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'aug': 1000}, seeds=2

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| aug | 0.1302 ± 0.010 | 0.3492 ± 0.052 | 0.7320 ± 0.046 | 0.7008 ± 0.158 | 0.9691 ± 0.037 | 1.0323 ± 0.022 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: aug: mean epochs 100, mean time 2.3 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| aug | 0.988 | 0.941 | 1.012 |

## Experiment: lcurve

### lcurve/N0500

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 500, 'aug': 500}, seeds=1

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1407 ± 0.000 | 1.0014 ± 0.000 | 1.1600 ± 0.000 | 1.1613 ± 0.000 | 1.1097 ± 0.000 | 1.1692 ± 0.000 |
| aug | 0.1530 ± 0.000 | 0.4425 ± 0.000 | 0.8136 ± 0.000 | 0.9791 ± 0.000 | 1.0100 ± 0.000 | 1.0135 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 1.1 min/model; aug: mean epochs 78, mean time 0.8 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.187 | 1.153 | 1.188 |
| aug | 1.008 | 1.005 | 1.010 |

### lcurve/N1000

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 1000, 'aug': 1000}, seeds=1

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1201 ± 0.000 | 1.0603 ± 0.000 | 1.2401 ± 0.000 | 1.2647 ± 0.000 | 1.1441 ± 0.000 | 1.2100 ± 0.000 |
| aug | 0.1210 ± 0.000 | 0.3943 ± 0.000 | 0.7925 ± 0.000 | 0.9438 ± 0.000 | 1.0109 ± 0.000 | 1.0075 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 2.2 min/model; aug: mean epochs 91, mean time 2.1 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.205 | 1.196 | 1.234 |
| aug | 1.009 | 1.003 | 1.005 |

### lcurve/N2000

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 2000, 'aug': 2000}, seeds=1

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.1108 ± 0.000 | 0.9112 ± 0.000 | 1.1269 ± 0.000 | 1.1908 ± 0.000 | 1.1150 ± 0.000 | 1.1744 ± 0.000 |
| aug | 0.0329 ± 0.000 | 0.0575 ± 0.000 | 0.6429 ± 0.000 | 0.3189 ± 0.000 | 1.0219 ± 0.000 | 1.0257 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 4.3 min/model; aug: mean epochs 100, mean time 4.4 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.191 | 1.162 | 1.196 |
| aug | 1.001 | 1.001 | 1.011 |

### lcurve/N4000

n_modes=16, lr=0.001, patience=30, scheduler=plateau, n_train={'low': 4000, 'aug': 4000}, seeds=1

| train set | test_low | test_mid | test_high | test_band_ctrl | test_band_gap | test_band_high |
|---|---|---|---|---|---|---|
| low | 0.0212 ± 0.000 | 0.7582 ± 0.000 | 1.0433 ± 0.000 | 1.1369 ± 0.000 | 1.1004 ± 0.000 | 1.1601 ± 0.000 |
| aug | 0.0188 ± 0.000 | 0.0333 ± 0.000 | 0.6289 ± 0.000 | 0.1513 ± 0.000 | 0.9862 ± 0.000 | 1.0435 ± 0.000 |
| *zero* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *reflect_-u0(1-x)* | 0.1010 | 0.3047 | 0.6531 | 0.6588 | 0.8559 | 0.9938 |
| *oracle_modes<=8* | 0.0224 | 0.6421 | 0.8879 | 1.0000 | 1.0000 | 1.0000 |
| *oracle_modes<=24* | 0.0002 | 0.0151 | 0.6089 | 0.2001 | 0.9619 | 0.9999 |

Training: low: mean epochs 100, mean time 9.2 min/model; aug: mean epochs 100, mean time 9.1 min/model

Error restricted to sine modes 25-48 (relative to the true energy in those modes; 1.0 = predicting nothing there):

| train set | test_high | test_band_gap | test_band_high |
|---|---|---|---|
| low | 1.146 | 1.144 | 1.181 |
| aug | 0.994 | 0.987 | 1.027 |
