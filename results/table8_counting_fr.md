## Fragmentation rate (FR, lower is better) vs. REAL-Colon polyp counting papers

| method                                    | GT prompts   |     FR |   FR std |     FPR | protocol                                  |   FR reduction vs no-ReID |
|:------------------------------------------|:-------------|-------:|---------:|--------:|:------------------------------------------|--------------------------:|
| ours: no re-identification (GT tracklets) | True         | 38.220 |   22.516 |   0.000 | 3 test videos                             |                     1.000 |
| ours: baseline                            | True         | 37.130 |   22.120 |   0.007 | 3 test videos (001-006, 002-003, 003-013) |                     1.029 |
| ours: det_only                            | False        | 38.183 |   22.548 |   0.000 | 3 test videos (001-006, 002-003, 003-013) |                     1.001 |
| ours: det_reprompt                        | False        | 35.857 |   20.902 |   0.014 | 3 test videos (001-006, 002-003, 003-013) |                     1.066 |
| ours: det_reprompt_conf                   | False        | 35.794 |   20.724 |   0.014 | 3 test videos (001-006, 002-003, 003-013) |                     1.068 |
| ours: reprompt                            | True         | 25.026 |   11.426 |   0.007 | 3 test videos (001-006, 002-003, 003-013) |                     1.527 |
| ours: reprompt_samurai                    | True         | 20.918 |    7.917 |   0.007 | 3 test videos (001-006, 002-003, 003-013) |                     1.827 |
| TPC (ISBI 2025) - no re-identification    | True         | 56.330 |  nan     | nan     | 9 test videos                             |                     1.000 |
| TPC (ISBI 2025) - Intrator et al. SFE     | True         | 24.600 |  nan     |   0.128 | 9 test videos                             |                     2.290 |
| TPC (ISBI 2025) - ours (MVE + AP)         | True         |  6.300 |  nan     |   0.043 | 9 test videos                             |                     8.941 |
| TASC (MICCAI 2025) - no clustering        | True         | 20.740 |  nan     |   0.000 | LOOCV, 19 videos                          |                     1.000 |
| TASC (MICCAI 2025) - TPC                  | True         |  5.100 |  nan     |   0.025 | LOOCV, 19 videos                          |                     4.067 |
| TASC (MICCAI 2025) - ours                 | True         |  2.320 |  nan     |   0.022 | LOOCV, 19 videos                          |                     8.940 |

Paper numbers are copied from the papers (GT tracklets as input, different test videos); compare the reduction column rather than raw FR.

## Per video

| cond              | video   |   polyps |     FR |   no-ReID FR |
|:------------------|:--------|---------:|-------:|-------------:|
| baseline          | 001-006 |        7 | 25.000 |       25.714 |
| baseline          | 002-003 |        9 | 18.222 |       19.111 |
| baseline          | 003-013 |        6 | 68.167 |       69.833 |
| det_only          | 001-006 |        7 | 25.714 |       25.714 |
| det_only          | 002-003 |        9 | 19.000 |       19.111 |
| det_only          | 003-013 |        6 | 69.833 |       69.833 |
| det_reprompt      | 001-006 |        7 | 25.571 |       25.714 |
| det_reprompt      | 002-003 |        9 | 17.000 |       19.111 |
| det_reprompt      | 003-013 |        6 | 65.000 |       69.833 |
| det_reprompt_conf | 001-006 |        7 | 25.714 |       25.714 |
| det_reprompt_conf | 002-003 |        9 | 17.000 |       19.111 |
| det_reprompt_conf | 003-013 |        6 | 64.667 |       69.833 |
| reprompt          | 001-006 |        7 | 21.857 |       25.714 |
| reprompt          | 002-003 |        9 | 12.889 |       19.111 |
| reprompt          | 003-013 |        6 | 40.333 |       69.833 |
| reprompt_samurai  | 001-006 |        7 | 21.143 |       25.714 |
| reprompt_samurai  | 002-003 |        9 | 11.111 |       19.111 |
| reprompt_samurai  | 003-013 |        6 | 30.500 |       69.833 |
