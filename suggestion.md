# MediaTrace Option C: Prompt Review

This is a strong prompt, better than most research-project prompts. It has a clear objective, a clean ablation design, explicit anti-fabrication rules, hardware constraints, and phase gating. The issues below are mostly gaps that would cause problems during execution.

## What works well

- The 7-experiment ablation structure answers "does each branch help?" directly.
- Rules like "don't silently remove a branch," "don't claim FFT uniquely identifies AI images," and "no fabricated results" are the right guardrails.
- Phased delivery with "don't start training until the environment and data are verified" prevents premature work.
- The explainability caveats (attention is not causation) show good scientific care.

## Biggest issues (fix these first)

1. **The first task assumes capabilities the assistant may not have.** "Inspect my development environment" only works if the assistant has shell access (e.g., Claude Code). In a plain chat it can't see your machine. State which setup you're using, or say "give me scripts to run and I'll paste the output back."
2. **Option B is referenced but never defined.** The prompt says to use the same data and splits "planned for Option B," but the assistant has no idea what that is. Define it, or put the shared dataset and split spec in a common config both options use.
3. **Dataset shortcut bias is not addressed.** You cover corruption, duplicates, and leakage, but not the most common forensic pitfall: real and fake images often differ in format, resolution, JPEG quality, or metadata (known for GenImage, and CIFAKE's images are tiny and upscaled). A model can reach 99% by learning those shortcuts. Add a dataset audit step covering file format, size, compression, and EXIF per class, and say what to do if it finds a skew.
4. **Resizing to 224×224 conflicts with the frequency branch.** Resampling destroys or alters the spectral artifacts you want to study. Decide explicitly whether FFT is computed on native-resolution crops or on the resized image, and document it. Also specify grayscale vs. per-channel, windowing, and whether to add radially averaged power spectrum features.
5. **FFT caching conflicts with the robustness and augmentation goals.** Cached spectra of clean images won't reflect JPEG, noise, or crop perturbations. Say that caching applies only to un-augmented data, or that FFT is computed after augmentation.
6. **Batch size 2–4 and BatchNorm.** ResNet50's BatchNorm is unreliable at those sizes, and gradient accumulation doesn't fix BN statistics. Specify freezing BN layers (eval mode) or using alternatives.
7. **The fusion training protocol is underspecified.** Is fusion trained end-to-end, or with frozen branches and only the head trained? A staged protocol is suggested: train each branch, freeze them, train the fusion head, then optionally unfreeze the last layers. Without this, the pairwise results aren't comparable.

## Experimental-design gaps

- **No simple late-fusion baseline.** Add logit averaging of independently trained branches. Without it you can't tell whether feature-level fusion beats plain ensembling.
- **Seeds and statistics.** "Random seeds where practical" is too weak. Specify 3 seeds with mean ± std, or bootstrap confidence intervals. Differences of 0.5% between experiments are meaningless otherwise.
- **Calibration.** You say confidence isn't a probability, but you don't ask for ECE or reliability diagrams. Add them.
- **Threshold policy.** Choose the threshold on validation only, then keep it fixed for robustness and unseen-generator tests. Report per-generator results, not just aggregates.
- **Robustness parameters are vague.** "Mild noise" is undefined. Specify levels (e.g., JPEG quality 90/70/50, resize scales, Gaussian σ, crop fractions) and whether training used those augmentations.
- **Unseen generator.** CIFAKE has a single generator, so it can't support this test. Say that GenImage (e.g., train on one generator, test on the others) is the primary dataset. Also add a disk and subset budget, since GenImage is very large for a 16GB-RAM Windows machine, and note its license terms.

## Missing project infrastructure

- Experiment tracking (TensorBoard, W&B, or MLflow) and config management (YAML/Hydra)
- Library and version pins (e.g., timm for `vit_tiny_patch16_224`, a specific torch+CUDA wheel)
- Windows specifics: DataLoader worker behavior, and whether WSL2 is acceptable
- Acceptance criteria per phase ("Phase 2 is done when…")
- A mapping of phases to your six-month timeline
- Basic tests for the preprocessing and splitting code
- API security for uploads (file type, size limits)
- A "when results look too good (>99%), assume leakage and investigate" rule

## Smaller notes

- **The persona line** ("Act as a senior AI/ML engineer…") adds little. Concrete behavioral instructions do more, e.g., "state assumptions, mark untested code as untested, ask before downloading large data."
- **Wording:** "multimodal-feature" is confusing even with your clarification. "Multi-branch feature fusion" is cleaner.
- **Structure:** `configs/` appears twice in the folder layout. Hardware constraints are also repeated across sections.
- **Length:** This works better as a persistent project-context document (rules, architecture, constraints) plus short per-phase task prompts, rather than one 3,000-word message.
- **Gating:** Add "stop after each phase and wait for my approval," so the assistant doesn't drift into later phases.
- **Explainability:** Clarify whether you explain each standalone branch or the branches inside the fused model. Consider adding a simple faithfulness check (deletion/insertion tests) so the visualizations aren't purely decorative.
- **Scope:** A React frontend plus FastAPI plus a PDF report is substantial. Mark it explicitly as lower priority than the experiments, since the research results are what make this a strong final-year project.

## Suggested revision to the "First task"

> Generate a Windows-compatible script (or run it, if you have shell access) that reports Python/PyTorch/CUDA versions, GPU name and VRAM, free disk space, and a test forward and backward pass of ResNet50, ViT-Tiny, and a small CNN at batch size 4 with FP16, logging peak VRAM. Then create the project structure. Stop and report results before touching datasets.

## Overall

The prompt is about 80% of the way there. Fixing items 3–7 would improve the scientific validity of your results the most.
