| Model                           | Task          |   Runs |   AUROC | Loss with random wrong source   |
|:--------------------------------|:--------------|-------:|--------:|:--------------------------------|
| DeBERTa-v3-large, response-only | QA            |      1 |   0.991 | -                               |
| DeBERTa-v3-large, response-only | Dialogue      |      1 |   0.928 | -                               |
| DeBERTa-v3-large, response-only | Summarization |      1 |   0.989 | -                               |
| DeBERTa-v3-large, full          | QA            |      1 |   0.998 | 0.008                           |
| DeBERTa-v3-large, full          | Dialogue      |      1 |   0.96  | 0.053                           |
| DeBERTa-v3-large, full          | Summarization |      1 |   0.993 | 0.044                           |