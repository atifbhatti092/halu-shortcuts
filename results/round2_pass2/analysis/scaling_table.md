| Condition             | Task          |   Training share | AUROC         | AUROC loss, random wrong source   |
|:----------------------|:--------------|-----------------:|:--------------|:----------------------------------|
| response-only         | QA            |            0.125 | 0.967 ± 0.009 | -                                 |
| response-only         | QA            |            0.25  | 0.987 ± 0.002 | -                                 |
| response-only         | QA            |            0.5   | 0.989 ± 0.002 | -                                 |
| response-only         | QA            |            1     | 0.991 ± 0.000 | -                                 |
| response-only         | Dialogue      |            0.125 | 0.777 ± 0.005 | -                                 |
| response-only         | Dialogue      |            0.25  | 0.820 ± 0.013 | -                                 |
| response-only         | Dialogue      |            0.5   | 0.859 ± 0.012 | -                                 |
| response-only         | Dialogue      |            1     | 0.894 ± 0.005 | -                                 |
| response-only         | Summarization |            0.125 | 0.805 ± 0.018 | -                                 |
| response-only         | Summarization |            0.25  | 0.859 ± 0.032 | -                                 |
| response-only         | Summarization |            0.5   | 0.958 ± 0.012 | -                                 |
| response-only         | Summarization |            1     | 0.981 ± 0.002 | -                                 |
| full                  | QA            |            0.125 | 0.758 ± 0.051 | -0.035 ± 0.016                    |
| full                  | QA            |            0.25  | 0.971 ± 0.026 | -0.001 ± 0.002                    |
| full                  | QA            |            0.5   | 0.986 ± 0.000 | -0.001 ± 0.001                    |
| full                  | QA            |            1     | 0.992 ± 0.002 | 0.006 ± 0.002                     |
| full                  | Dialogue      |            0.125 | 0.718 ± 0.024 | 0.013 ± 0.010                     |
| full                  | Dialogue      |            0.25  | 0.743 ± 0.058 | 0.001 ± 0.013                     |
| full                  | Dialogue      |            0.5   | 0.839 ± 0.003 | 0.008 ± 0.004                     |
| full                  | Dialogue      |            1     | 0.891 ± 0.015 | 0.015 ± 0.006                     |
| full                  | Summarization |            0.125 | 0.660 ± 0.057 | 0.004 ± 0.029                     |
| full                  | Summarization |            0.25  | 0.675 ± 0.026 | 0.017 ± 0.026                     |
| full                  | Summarization |            0.5   | 0.771 ± 0.062 | -0.004 ± 0.015                    |
| full                  | Summarization |            1     | 0.937 ± 0.010 | 0.019 ± 0.013                     |
| +aug (random+similar) | QA            |            0.125 | 0.538 ± 0.034 | 0.271 ± 0.026                     |
| +aug (random+similar) | QA            |            0.25  | 0.874 ± 0.051 | 0.528 ± 0.031                     |
| +aug (random+similar) | QA            |            0.5   | 0.992 ± 0.004 | 0.594 ± 0.253                     |
| +aug (random+similar) | QA            |            1     | 0.994 ± 0.001 | 0.526 ± 0.066                     |
| +aug (random+similar) | Dialogue      |            0.125 | 0.580 ± 0.067 | -0.065 ± 0.006                    |
| +aug (random+similar) | Dialogue      |            0.25  | 0.683 ± 0.043 | -0.063 ± 0.037                    |
| +aug (random+similar) | Dialogue      |            0.5   | 0.760 ± 0.005 | 0.015 ± 0.018                     |
| +aug (random+similar) | Dialogue      |            1     | 0.800 ± 0.024 | 0.018 ± 0.004                     |
| +aug (random+similar) | Summarization |            0.125 | 0.537 ± 0.028 | 0.010 ± 0.047                     |
| +aug (random+similar) | Summarization |            0.25  | 0.571 ± 0.024 | 0.071 ± 0.039                     |
| +aug (random+similar) | Summarization |            0.5   | 0.798 ± 0.014 | 0.265 ± 0.015                     |
| +aug (random+similar) | Summarization |            1     | 0.916 ± 0.015 | 0.310 ± 0.046                     |