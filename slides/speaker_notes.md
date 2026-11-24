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

Left to right: we split by patient, then fine-tune Stable Diffusion 1.5 with a LoRA on training images only. Prompts copy the full label set of real training images, so co-occurrences stay realistic. We generate about five thousand images, score each with BiomedCLIP, keep those above a threshold set so 85 percent of real validation positives would pass, remove near-duplicates, and train DenseNet-121 on real plus synthetic.

## 6. No leakage by construction

Many patients have ten or more scans. If we split by image, the same person's anatomy ends up in train and validation, and thresholds tuned on validation look better than they are. So we group by patient everywhere, assert zero overlap, and never touch the official test list. Everything generative and every normalization statistic comes from the training split; validation only picks thresholds and stops training.

## 7. Results on the official test list

Read the tail-4 column. Augmentation alone moves tail-4 PR-AUC from 0.096 to 0.175; weighting adds a little more, to 0.196. Adding the filtered synthetic images gives 0.195. The paired difference to run 3 is -0.000 with an interval from -0.017 to +0.020, which includes zero, so there is no significant difference for this seed. The next slide shows why one seed is not enough.

## 8. One seed is not enough

The bootstrap only resamples test patients. Retraining the same baseline with other seeds moved tail-4 PR-AUC about as much as the effect we were looking for. Seed one alone would have shown a significant gain; averaged over four seeds, the interval for the synthetic effect includes zero. That is the result we report.

## 9. Ablations: amount of synthetic data and generator

Two ablations, each with four seeds. First, the amount: a quarter, half or all of the filtered pool. None of them differs reliably from the baseline, and more synthetic data does not help more, not even for hernia, where the full pool is 3.1 times its real count. Second, the generator. Without the LoRA, Stable Diffusion draws anatomy illustrations, on the right, yet 3,291 of them pass the BiomedCLIP filter, against 916 LoRA images. So the filter does not reject images that are not radiographs. Training on the same number of base images gives no reliable difference from the LoRA images, which says the classifier gains little from either kind.

## 10. Synthetic images and filtering

Left, real training images; right, synthetic ones. The synthetic images look like clean NIH PA films, but they are more uniform than real ones, and with equal seeds the generator made nearly the same image for different findings. The filter confirms it: synthetic scores sit far below real positives, and no Edema image passed. The generator learned the style, not the findings.

## 11. Limitations

Four limits. Labels were mined from report text and are noisy. A synthetic image's label is just its prompt; nobody checked it. Runs 3, 4, 4b and the two ablations have four training seeds; runs 1, 2, 5 and 6 have one. And we used a general-domain generator; a model pretrained on radiographs and reports could behave differently, so our null result is about this generator, not about synthesis in general.

## 12. Conclusion

Answer: in our setting, filtered synthetic images do not improve tail detection beyond a weighted loss. The generator reproduces NIH style but not the findings, and a zero-shot filter cannot even tell a radiograph from an illustration. A radiograph-pretrained generator and finding-level checks are the changes most likely to alter this.
