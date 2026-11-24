# Speaker notes (~8 min; ~60 words per slide)

## 1. Controlled Generative Augmentation for Long-Tailed Multi-Label Chest X-ray Classification

Can diffusion-generated chest X-rays help a classifier on the rarest findings, once we compare against a fair imbalance baseline? That is the whole talk in one question.

## 2. The problem: a long tail of findings

In our training split hernia has 120 positive images and infiltration 11,084. A weighted loss helps the optimizer, but the model still sees the same few hernia images. We focus on the four rarest findings.

## 3. Research question

Three things matter here. The comparison is against weighted BCE, not plain BCE. The test set is the official list, never touched. And every claim carries a bootstrap interval, so we only say 'better' when the interval excludes zero.

## 4. Related work and positioning

Prior augmentation work often compares to plain BCE. We keep the weighted loss inside our method, so any gain must come from the images. RoentGen version 2 needs MIMIC credentialing, so we adapt Stable Diffusion 1.5 with LoRA.

## 5. Pipeline

Every generative component sees training data only. The filter threshold is chosen so that 85 percent of real validation positives would pass, then near-duplicates are removed.

## 6. No leakage by construction

Image-level splits leak the same patient into validation. We group by patient everywhere and assert zero overlap.

## 7. Results on the official test list

Read the tail-4 column with its interval. Run 4 − run 3, tail-4 PR-AUC: -0.000 [-0.017, +0.020] → not significant (CI includes 0)

## 8. Tail findings: AP and sensitivity at 95% specificity

Per-finding AP with bootstrap intervals on the left; sensitivity at a 95 percent specificity threshold fixed on validation on the right.

## 9. Synthetic images and filtering

Left real, right synthetic. With equal seeds the generator made almost the same image for different findings, so the BiomedCLIP filter is what enforces class content.

## 10. Limitations

These limit how far the conclusion generalizes.

## 11. Conclusion

Answer: in our setting, filtered synthetic images do not improve tail detection beyond a weighted loss. The generator reproduces NIH style but not the findings, and the filter catches that. A radiograph-pretrained generator and finding-level checks are the changes most likely to alter this.
