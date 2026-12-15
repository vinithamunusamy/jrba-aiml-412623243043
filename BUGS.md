
# Bug Fix Summary

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels | Capital letters and extra spaces cause KeyError | Direct dictionary lookup without normalization | Used strip() and lower() before lookup | Pytest with "Yes", " no ", and "YES" |
| 2 | split_and_scale | Data leakage occurs during scaling | Scaler was fitted on the complete dataset before splitting | Split data first and fit scaler only on training data | Compared scaler mean with training data mean |
| 3 | apply_threshold | Probability equal to threshold is classified as 0 | Used > instead of >= | Changed comparison to >= | Tested probability 0.5 |
| 4 | confusion_counts | False positives and false negatives are swapped | Incorrect conditions for FP and FN | Corrected actual and predicted label conditions | Tested with different FP and FN counts |
| 5 | precision_recall | Division by zero error occurs | No check for zero denominators | Added conditional checks returning 0.0 | Tested when all labels are 0 |
| 6 | f1 | Incorrect F1 score is calculated | Used arithmetic mean instead of harmonic mean | Implemented harmonic mean formula | Tested precision 0.8 and recall 0.4 |
