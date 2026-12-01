# Booking 3 summary: phase 2 (17 November to 1 December 2026)

The third booking ran phase 2 of `docs/plan-next-booking.md`, rescoped by phase 1 (`docs/phase1-summary.md`) into
the questions of `docs/plan-booking-3.md`. It used two Nectar A100 vGPU instances. Every decision rule was
registered in `PLAN.md` before its runs; post hoc analyses are labelled as such. Unless stated otherwise:
- scores are macro-F1 on the v2c validation snips (29,011);
- intervals are two-level bootstraps (seeds, then snips);
- the sealed test snips (98,049) and held-out-project snips (72,169) were scored once, after the final models
  were fixed.

## Released

Two classifiers for the 96 Tasmanian classes:
- **Hugging Face:** `bwbrook/tasmania-mewc-eva02-b` and `bwbrook/tasmania-mewc-hgnetv2-b4`, CC BY-NC 4.0, with
  model cards, ONNX files and an AddaxAI-ready `inference.py` (`release/`).
- **AddaxAI:** Peter van Lunteren ships them from version 7.23.0 as TAS-BB-v2-large and TAS-BB-v2-small.
  The 2024 Keras model is now "Tasmania v1".

| | EVA-02-B (large) | HGNetV2-B4 (small) |
|---|---|---|
| Sealed test, corrected labels (original) | 0.9725 (0.9686) | 0.9676 (0.9637) |
| Camera-trap snips only | 0.945 | 0.928 |
| 25 low-count classes | 0.936 | 0.928 |
| Held-out projects (accuracy) | 0.779 (0.975) | 0.743 (0.967) |
| RTX 2080, ONNX fp16, batch 32 | 87 images/s | 868 images/s |
| 8 CPU cores | 2.2 images/s | 55 images/s |

- **Both models:** refits on train plus validation with the final epoch kept.
- **EVA-02-B:** trained at medium length (1,600 snips per class per epoch, 4 + 16 epochs).
- **HGNetV2-B4:** trained at production length (4,000 per class, 10 + 30), distilled from EVA-02-B.
- **Packaging checks:**
  - fp16 on the 2080 matched fp32 on every one of 2,000 top-1 predictions.
  - `inference.py` reproduces the training code's predictions in an environment like AddaxAI's.
  - Both public repositories were checked by fresh download.

## Results by question

**Q1. Synthetic snips do not help the real low-count classes.**
- **Setup:** the 25 in-model classes with 65 to 680 training snips. Each got its own LoRA adapter and 1,600
  look-alike translations.
  - S20 makes 20% of each class's draws synthetic. Over 8 paired production seeds it scores 0.9233 against
    0.9261 for real snips only: **−0.0028 [−0.0114, +0.0069]**.
  - S20f keeps only the translations the production classifier accepts as the class. It scores +0.0003
    [−0.0076, +0.0107] against real only, and +0.0031 [−0.0043, +0.0113] against S20.
  - No class was harmed in either arm.
- **Post hoc:** the per-class change falls with the baseline's confidence on the class (Spearman −0.51), and is
  unrelated to the identity pass rate (0.06). Synthetic snips helped the hardest classes and cost the easiest.
- **Barry's blind review** of 100 snips:
  - 31 of 50 translations read as the intended class, against 46 of 50 real snips.
  - He called 24 of 50 translations synthetic, and 12 of 50 real snips.
  - The worst cases matched the classifier's identity check: eastern rosella translations read as crimson
    rosella, goat as cattle, and brown hare as rabbit.

**Q4. A synthetic snip is worth about a twelfth of a real one.**
- **Setup:** pseudo-rare classes, production, 6 seeds. Focus macro-F1 with real snips only rises 0.784, 0.883,
  0.927, 0.974 at 50, 100, 200 and all snips.
- **Result:** S20 (50 real plus 200 translations, 0.825) equals 67 real snips (bootstrap 60 to 75). The 200
  translations are worth about 17 real snips.
- **Reading with Q1:**
  - With 50 real snips, a few dozen real-snip equivalents matter: +0.041 at production in phase 1.
  - With 65 to 680 real snips and a baseline of 0.926, they are lost in seed noise.
  - Synthetic snips by this recipe help only very rare classes.

**Q2. The shortlist holds at medium scale, and model size buys nothing.**
- **Accurate track,** four seeds each:
  - DINOv3-L 0.9726, EVA-02-B 0.9725, EVA-02-L 0.9725, ConvNeXt V2-L 0.9715.
  - All tie. Against EVA-02-B every interval contains zero.
  - The 300 M-parameter models gain nothing over EVA-02-B (86 M), which is 2 to 3 times faster on the 2080.
- **Deployable track:** EfficientNetV2-S 0.9646, FastViT-SA24 0.9644 and HGNetV2-B4 0.9626 tie. HGNetV2-B4 is
  cheapest on 8 CPU cores.
- **Release choice:** EVA-02-B and HGNetV2-B4 stand by the registered tie rule.

**Q3. EVA-02-B does best at medium length.**
- Validation by schedule: screen 0.9669, medium 0.9728 (3 seeds), 2,400 per class 0.9719 (2 seeds),
  production 0.9689 (1 seed).
- Longer schedules score lower, consistent with phase 1's finding that EVA-02-B overtrains at production length.
  The production figure rests on one seed.

**Q5. The test agrees with validation.**
- EVA-02-B's train-only seeds score 0.9723 ± 0.0023 on test, against 0.9728 on validation, despite repeated
  model choice on validation.
- **Label review:** scoring against the uncorrected labels lowers every model by 0.004. Both versions are
  reported.
- **Held-out projects** are the real gap:
  - For the final models, accuracy holds at 0.96 to 0.98, but macro-F1 falls to 0.72 to 0.78, and to 0.50 to
    0.61 on the low-count classes.
  - Many classes are thin there: 24 of the 62 present have fewer than 10 snips.

**Q6. Distillation from EVA-02-B improves the small model.**
- **Setup:** HGNetV2-B4 at production, trained on half focal loss and half cross-entropy against EVA-02-B's
  class probabilities.
- **Validation:** +0.0029 [+0.0001, +0.0055] over 4 paired seeds, the registered test.
- **Test:** 0.9654 ± 0.0022 over 6 distilled seeds, against 0.9605 ± 0.0022 over 8 undistilled ones (+0.005).

**Q7. A stronger teacher adds nothing.**
- **Teacher:** an ensemble of 8 models (the four tied accurate architectures, two seeds each) scores 0.979 on
  validation, against about 0.9725 for any one model.
- **HGNetV2-B4 student:** the ensemble teacher scores −0.0005 [−0.0031, +0.0020] against the EVA-02-B
  teacher, over 6 paired seeds.
- **EVA-02-B student:** ensemble distillation scores +0.0017 [−0.0005, +0.0041] over 4 seeds, not shown.
  - A post hoc extension to 8 seeds gives +0.0016 [+0.0001, +0.0033].
  - It does not appear on test: 0.9712 against 0.9723.
  - At most a small validation effect.

## Lessons

- **Scale changes answers.** Choices made at 5% of production compute did not transfer (phase 1). Here the
  synthetic gain also vanished when real snips rose from 50 to a few hundred. Test recipes at the scale they
  will be used.
- **Seed noise in large models is wide:** up to 0.009 between seeds of one configuration. Two seeds cannot rank
  models 0.001 apart, and four barely can.
- **Operations:**
  - The GPUs idled three times, for 14 to 29 hours, because a queue ran out before the next check-in. The fix
    is to queue decision-free follow-on work, or conditional refits, to run past the next check-in.
  - Large files moved between instances through `wsl` with checksums.

## Open

1. **External test:** recent, independently labelled snips. It was the planned release gate, and it is the only
   fair comparison with TAS-BB-v1, which trained on every library snip. It needs snips from Barry.
2. **Label checks:**
   - superb lyrebird training snips that may be skinks (Barry's review);
   - near-duplicate black rat snips;
   - possible Victorian pipits.
3. **Generalisation to new projects:** the gap from 0.97 to 0.75 on held-out projects matters more for users
   than any recipe change tested here.
4. **Write-ups:**
   - synthetic minority data (phase 1 and Q1, Q4);
   - accuracy against cost in MEWC (Q2, Q3, Q6, Q7, release).
