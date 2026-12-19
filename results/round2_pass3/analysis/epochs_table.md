| Model                        | Task          | AUROC, 1 epoch   | AUROC, 3 epochs   | Loss with random wrong source, 1 epoch   | Loss with random wrong source, 3 epochs   |
|:-----------------------------|:--------------|:-----------------|:------------------|:-----------------------------------------|:------------------------------------------|
| Small, response-only         | QA            | 0.991 ± 0.000    | 0.990 ± 0.000     | -                                        | -                                         |
| Small, response-only         | Dialogue      | 0.891 ± 0.003    | 0.920 ± 0.003     | -                                        | -                                         |
| Small, response-only         | Summarization | 0.980 ± 0.002    | 0.987 ± 0.001     | -                                        | -                                         |
| Small, full                  | QA            | 0.992 ± 0.003    | 0.996 ± 0.002     | 0.005 ± 0.003                            | 0.009 ± 0.001                             |
| Small, full                  | Dialogue      | 0.891 ± 0.021    | 0.940 ± 0.006     | 0.014 ± 0.008                            | 0.031 ± 0.009                             |
| Small, full                  | Summarization | 0.933 ± 0.011    | 0.980 ± 0.001     | 0.021 ± 0.018                            | 0.017 ± 0.006                             |
| Small, +aug (random+similar) | QA            | 0.995 ± 0.001    | 0.996 ± 0.002     | 0.554 ± 0.064                            | 0.725 ± 0.020                             |
| Small, +aug (random+similar) | Dialogue      | 0.800 ± 0.034    | 0.885 ± 0.018     | 0.017 ± 0.004                            | 0.080 ± 0.006                             |
| Small, +aug (random+similar) | Summarization | 0.924 ± 0.008    | 0.964 ± 0.012     | 0.330 ± 0.042                            | 0.422 ± 0.048                             |
| Small, PoE                   | QA            | 0.990 ± 0.001    | 0.999 ± 0.001     | 0.005 ± 0.003                            | 0.012 ± 0.002                             |
| Small, PoE                   | Dialogue      | 0.848 ± 0.013    | 0.936 ± 0.004     | 0.013 ± 0.016                            | 0.042 ± 0.003                             |
| Small, PoE                   | Summarization | 0.906 ± 0.029    | 0.975 ± 0.008     | 0.023 ± 0.008                            | 0.027 ± 0.015                             |
| Small, RCT                   | QA            | -                | 0.996 ± 0.001     | -                                        | 0.718 ± 0.060                             |
| Small, RCT                   | Dialogue      | -                | 0.768 ± 0.029     | -                                        | 0.135 ± 0.014                             |
| Small, RCT                   | Summarization | -                | 0.953 ± 0.011     | -                                        | 0.639 ± 0.059                             |
| NLI-init, full               | QA            | 0.997 ± 0.000    | 0.998 ± 0.001     | 0.015 ± 0.001                            | 0.018 ± 0.001                             |
| NLI-init, full               | Dialogue      | 0.925 ± 0.002    | 0.942 ± 0.001     | 0.065 ± 0.006                            | 0.060 ± 0.007                             |
| NLI-init, full               | Summarization | 0.922 ± 0.003    | 0.977 ± 0.002     | 0.127 ± 0.037                            | 0.047 ± 0.009                             |