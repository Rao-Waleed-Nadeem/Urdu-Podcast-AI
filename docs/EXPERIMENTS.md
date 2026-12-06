# Plan (half page)
Hypothesis: training on Qwen labels with forward loss correction, using a noise-transition matrix estimated
from human labels of the training episodes, gives higher macro-F1 on held-out human labels than training on
raw Qwen labels.
Advanced component: learning from noisy labels.
Baselines: majority class, logistic regression. Ablations: class weights off; CLS instead of mean pooling;
original instead of corrected transcript.
Protocol: split by episode (leave-one-episode-out when there are 8 or fewer), 3 seeds, macro-F1 and UAR on
out-of-fold predictions; best model chosen by validation score.

# Assumptions to state in the report
- 12-to-7 mapping: excited, hopeful -> happy; sympathetic -> sad; contempt -> disgust; sarcastic -> anger.
- Qwen "happiness"/"sadness" are renamed happy/sad.
- The PDF mentions 12 and 13 genres but lists 14 names; the classes used are those present in the data.
- Macro-F1 and UAR average over the classes present in the true labels.

# Limitations that apply to a small dataset (check against your tables)
- Qwen is almost all neutral (271: 183 of 183; 269 file: 96 of 100), so the noise matrix carries little
  information and the correction may not help. That is a valid negative result.
- With few episodes, a genre that appears in only one episode cannot be predicted when it is held out.
- Confidence intervals need 2+ episodes per genre. The episode-level permutation test needs several per genre
  (with 2 vs 2 the p value cannot go below about 0.33). Rows marked EXPLORATORY are not genre claims.
- Logistic regression is deterministic, so its std over seeds is 0.

# Viva: be able to explain
mean vs CLS pooling; why split by episode; macro-F1 vs UAR vs accuracy; Cohen's kappa; class weights;
forward correction p(qwen) = p(true) x T; why T is estimated on training episodes only; permutation test.
