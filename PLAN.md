# Test plan: synthetic snips for low-count MEWC classes

Written 20 October 2026, before any generation or classifier result. Changes
after this date are recorded in the change log at the end with reasons. This
plan is the reference for what counts as success.

## Question

Can synthetic camera-trap snips from a diffusion model, first adapted to the
Tasmanian MEWC domain, improve classification of low-count classes compared
with the current practice of oversampling the few real images? A secondary
question, deferred, is whether the same approach makes it feasible to add new
classes that have only tens of real images.

Success means better classifier performance on **held-out real snips**.
Image realism, FID or visual appeal are diagnostics only.

## The pipeline synthetic snips must match

Established by reading `mewc-snip` (v1.0.4 to current), MegaDetector's
`visualization_utils` and `mewc-train` 2.0.9 / `mewc-flow` 2.0.4:

1. A real snip is the exact MegaDetector box crop, with no expansion. It is
   squared to 600 x 600 with PIL Lanczos (aspect ratio not preserved) and saved
   by PIL with default JPEG settings (quality 75, 4:2:0). Most boxes are
   smaller than 600 px, so most snips are upsampled.
2. `mewc-train` decodes each JPEG and resizes it to the model size (384 for
   ViT) with `tf.image.resize`: bilinear, no antialiasing.
3. Each epoch samples exactly `CLASS_SAMPLES` images per class, with
   replacement for small classes, re-drawn per epoch. Training uses categorical
   focal loss and RandAugment with rising magnitude.

Synthetic snips are generated at 512 x 512, Lanczos-resized to 600 x 600 and
saved with PIL defaults into the class folders, so steps 2 and 3 apply to real
and synthetic snips identically.

## Data and splits

- Input: labelled 600 px snips, one folder per class, 96 classes, counts from
  about 50 to about 200,000. No camera, site or date metadata survives.
- Near-duplicates (burst frames of one event) are grouped by DINOv2
  embedding similarity plus perceptual hash. Every group goes wholly to one
  split. This stands in for site grouping and is a known, recorded
  limitation: snips from one site on different days can still straddle
  splits.
- Fixed, seeded splits per class: test, validation (separate from test), and
  train. File lists and SHA-256 hashes are committed; images are not.
- **Pseudo-rare benchmark:** about three abundant classes with different body
  plans (for example a macropod, a bird and a small mammal; chosen after the
  data audit) are cut to n = 50 and n = 20 training images. Their thousands of
  remaining held-out real snips give statistical power that true tail classes
  cannot. For these classes, neither the generator nor the classifier backbone
  may see any image beyond the cut set.
- **True tail classes:** every class with fewer than a threshold of real
  images (set after the audit, roughly under 500) uses its own grouped test
  split.

## Generator

- Base model: SDXL 1.0 base (`stabilityai/stable-diffusion-xl-base-1.0`,
  OpenRAIL++), 512 x 512 training and generation.
- Stage A, domain adaptation: one LoRA (rank 64 to 128) trained on a
  class-balanced sample of training snips across all 96 classes. Each class is
  capped (for example 1,000 to 2,000 snips) and small classes contribute all
  their training snips. Captions: `camera trap snip of a {common name}
  ({binomial}), {daylight colour | infrared night}`, with day and night set by
  a chroma test.
- Stage B, used only where Stage A is inadequate for a class: a per-class LoRA
  on top of Stage A for the rarest and new classes. Alternatively, translate
  real snips of an abundant look-alike class into the target class (Diff-Mix
  style).
- Forgetting check: generate from held-out prompts (species the domain stage
  never saw) with and without the domain LoRA and compare anatomy plausibility
  by blind review.

## Filters applied before any synthetic snip is used

1. Memorisation: reject snips whose nearest training image (DINOv2 cosine) is
   above a threshold calibrated on real near-duplicate pairs.
2. Identity: reject snips whose embedding is closer to another class's
   centroid than to the target class (BioCLIP 2 or DINOv2 features).
3. Human audit: Barry blind-labels a random sample of real and synthetic snips
   for (a) real or synthetic and (b) species. This gives an error rate per
   class.
4. Shortcut probe: a small classifier trained to separate real from synthetic
   snips on high-pass-filtered images only, after the identical
   600 px / JPEG / 384 px path. Accuracy well above chance means a processing
   fingerprint, to be fixed before any classifier comparison.

## Classifier comparisons

- Recipe: `mewc-train` 2.0.9 unchanged except paths, sample counts and epochs.
  Separate validation and test folders.
- Screening model: ViT-B/16 at 384 (`VTB`) from ImageNet weights, with a
  reduced `CLASS_SAMPLES` and epoch count, run identically for every option
  with three seeds. Confirmation: production-like `VTL` for the best option
  against baseline.
- Options, each filling the same per-class sample slots:
  - **A0** real only (current practice: oversampling plus RandAugment).
  - **A1** real plus copy-paste snips (segmented real animals on background
    crops), as the non-generative competitor.
  - **A2** real plus synthetic, at synthetic shares of 50% and 80% of the
    slots.
- Primary metric: per-class F1 on held-out real test snips for pseudo-rare
  and tail classes, with recall and precision reported separately. Secondary:
  confusion with look-alike classes, macro-F1 over all classes, and accuracy
  on the abundant classes (no-harm check).
- Uncertainty: bootstrap 95% intervals over test snips, plus seed variation.
- Decision rule: synthetic snips help if, for the pseudo-rare classes, A2
  beats A0 on F1 with the 95% interval of the difference excluding zero, and
  no abundant class loses more than 1 percentage point of F1. A2 must also be
  at least as good as A1 to justify generation over copy-paste.

## Governance

- Synthetic snips are always marked: a `synth_` filename prefix, a PNG/JPEG
  comment, and a manifest row recording generator version, LoRA hash, seed,
  prompt and filter results. They never enter species records, sighting
  databases or public datasets unmarked.
- Snips, generated images and model weights stay out of Git. Rare-species
  data carries location sensitivity even without metadata.
- Every result records the AI systems involved and their roles.

## Change log

- 2026-10-20: initial plan.
- 2026-10-21, before any data were processed. These are the data facts and
  the resulting decisions.
  - **Source:** `deep-server:/data/data_600px.zip`, 196 GB stored (no
    compression), 4,069,864 JPEGs, in folders
    `data_600px/<tier>/<common_name>/`. The tiers are `base` (22 classes,
    3.16 M), `sufficient` (61, 894 k), `need_more` (23, 11.5 k), `too_few`
    (14, 988) and `not_in_model` (53 tiny classes, 663; excluded).
    `species_list.txt` in the zip gives code, binomial and common name for
    all 120 used classes.
  - **The Tasmanian 96-class model** (`class_list_96sp.yaml`) is 22 `base`,
    49 `sufficient`, 22 `need_more` and 3 `too_few` classes (chestnut teal,
    brown goshawk, European goldfinch). Three name aliases apply: `bait` =
    `camera_bait`, `flame_scarlet_robin` = `flame_robin`, `maned_goose` =
    `maned_duck`. The 12 other `sufficient` classes and `bush_rat` are
    Gippsland (Victorian) species from Barry's separate model. The 11 other
    `too_few` classes are candidate new classes.
  - **Working set:** every snip for classes up to 30,000, and a seeded
    random 30,000 above that (seed 20261021), about 1.07 M snips. Class
    identity is the folder name.
  - **Scope:** Stage A trains on the train split of all 120 classes,
    Victorian included, because it is a generator and more camera-trap
    variety helps. Classifier comparisons use only the 96 Tasmanian model
    classes. "Low-count" targets are the in-model `need_more` and in-model
    `too_few` classes (94 to 1,016 snips).
  - **Captions** carry binomials: `camera trap snip of a {common}
    ({binomial}), {daylight colour | infrared night}`.
  - **Proposed pseudo-rare classes** (Barry to confirm), chosen as abundant
    in-model classes with a close look-alike, so identity errors in synthetic
    snips will show:
    - spotted-tailed quoll (24 k; look-alike eastern quoll)
    - forester kangaroo (131 k; look-alikes Bennett's wallaby, pademelon)
    - black currawong (43 k; look-alikes forest raven, grey currawong)
    - black rat (22 k; look-alikes swamp rat, house mouse, long-tailed
      mouse)

    Each is cut to n = 50 and n = 20 training snips by whole groups. Their
    test sets may be enlarged beyond the 2,000 cap for power.
  - **Barry's difficulty notes (2026-10-21, chat, paraphrased).** Spotted-tailed
    and eastern quolls are easy to tell apart. Forester kangaroo is easy
    except for partial views (foot, tail, close fur). Black and grey
    currawongs are easy if the beak or rump shows, otherwise nearly
    impossible. Black rat versus house mouse is very hard because snips lack
    scale, especially in IR. Swamp rat and long-tailed mouse are relatively
    easy. The four pseudo-rare classes are therefore kept as a **difficulty
    gradient**:
    - quoll: easy, a ceiling and no-harm control;
    - kangaroo: easy except partial views;
    - black currawong: partial-view-limited, where generation should help
      most;
    - black rat: scale-limited, a negative control where generation cannot
      add the missing cue.

    Results are interpreted per class.
  - `maned_duck` (Australian wood duck, *Chenonetta jubata*) is one species
    under several names. `flame_robin` is the merged flame and scarlet robin
    class (females are very hard to separate), so its caption is overridden
    in `configs/caption_overrides.csv`.
  - **Later candidate (Barry's suggestion):** splitting flame and scarlet
    robins with synthetic support. This needs an expert-labelled seed set and
    test set for each species, including females.
- 2026-10-22, before the classifier screen. Synthetic snips for the pseudo-rare
  classes come from look-alike translation (SDXL img2img at strength 0.65 from
  real camera-trap snips of the look-alike, with a per-class Stage B adapter),
  because generation from noise gave too little diversity. A reference arm
  **R** (pseudo-rare classes at full real data) was added to measure the
  headroom. Seeds: 3 for A0 and the synthetic arm, 2 for R.
- 2026-10-22, after round 1 results (`logs/2026-10-22-screen-r1.md`).
  - **Naming.** The round 1 synthetic arm was run under the name `A1`; it is
    this plan's **A2 at the 80% share** and is reported as **S80**. The 50%
    share is **S50** (real snips linked four times so that real and synthetic
    each fill half the draws, with the same 200 synthetic snips). The plan's
    A1 (copy-paste) keeps its name and has not been run.
  - **Deviation.** Quality check 4 (shortcut probe) ran after the comparison,
    not before. It found a VAE fingerprint (AUC 0.69 for a VAE round trip of
    real snips, 0.50 for resizing and JPEG alone); later synthetic sets are
    probed before any classifier run.
  - **No-harm rule, amended after seeing results.** As written, the rule
    flagged 11 of 92 non-focus classes for R, which cannot harm them, so it
    measures seed noise. Proposed replacement: a non-focus class is harmed if
    its F1 difference has a two-level (test snips and seeds) 95% interval
    entirely below -0.01, and the arm fails if more classes are harmed than
    under R. This change is post hoc and is reported as such.
- 2026-10-22, before any result for it: **bird arm (B)**, registered here.
  - Question: do camera-trap-style synthetic snips raise camera-trap
    performance for photo-dominated birds, on top of full real data?
  - Targets: the in-model classes with at least 80% eBird/iNaturalist
    training snips and camera-trap recall below 0.9 under R: Pacific black
    duck, flame robin, yellow-throated, strong-billed and crescent
    honeyeaters, pink robin, wedge-tailed eagle, grey shrike-thrush, maned
    duck (63 to 1,059 camera-trap train snips each).
  - A pilot restyling eBird photos as camera-trap snips kept identity but not
    the camera-trap viewpoint or setting, so it is not used. Synthetic snips
    are instead translations of each target's own camera-trap train snips
    (source = target, SDXL img2img with the Stage A domain adapter
    `a_v2/r64_s10k/step_010000`, strength 0.55, guidance 3.5, 30 steps,
    infrared captions from source chroma), 400 per target, sources drawn
    with replacement.
  - Arms, all on R's composition (every class at its real data, cap
    4,000): **R** (seeds 1 to 3); **B-syn**, R plus the 400 translations per
    target (seeds 1 to 3); **B-rep**, R plus 400 extra links cycling through
    the same real camera-trap train snips (seeds 1 to 3), the non-generative
    competitor using identical real information.
  - Primary metric: macro-F1 over the nine targets on camera-trap test snips
    (about 450), with two-level bootstrap intervals; per-class F1 and recall
    reported. B-syn helps if it beats both R and B-rep with intervals
    excluding zero; no-harm by the amended rule above. The shortcut probe
    (within mode) runs on the translations before the classifier runs.
- 2026-10-22, before its results: **S20** added to complete the share axis
  (same 200 translated snips per pseudo-rare class, real snips linked 16
  times, so 20% of draws are synthetic; seeds 1 to 3), queued behind the bird
  arm. Judged by the same rule as S80 and S50.
- 2026-10-23, after round 2 (`logs/2026-10-23-screen-r2.md`), before any of
  these results:
  - **Confirmation of S20**: seeds 4 and 5 for A0 and S20. S20 is confirmed
    if, over seeds 1 to 5, its focus macro-F1 gain over A0 keeps a two-level
    interval excluding zero with no class harmed under the amended rule.
  - **S10**: the same synthetic set at a 10% share (real snips linked 36
    times), seeds 1 to 3, to locate the optimum share.
  - **Production-model check** (this plan's "Confirmation: production-like
    VTL for the best option against baseline"): VTL A0 against VTL S20,
    seeds 1 and 2, same recipe as the screen. Read as confirming if the
    focus macro-F1 difference has the same sign as under VTB.
  - The bird arm (B-syn) failed its rule and is not pursued further in this
    lease.
- 2026-10-23, before any of these results, queued behind the confirmation
  runs:
  - **Second synthetic set (S20b)**: a fresh translation draw (seed 52, new
    look-alike sources sampled from the same pool, same adapters, strength
    0.65), 200 per pseudo-rare class at the 20% share, seeds 1 to 3. Tests
    whether the S20 gain depends on one particular batch of synthetic snips.
  - **Seeds 6 and 7** for A0 and S20 (VTB), so the confirmation rests on
    seven seeds per arm.
- 2026-10-24, after round 3 (seven VTB seeds, S10, S20b and two VTL seeds),
  before these results: the two-seed VTL check gave +0.004 [-0.036, +0.045]
  in focus macro-F1, which meets the registered "same sign" reading only
  nominally, with VTL's seed-to-seed spread larger than the effect. The VTL
  check is extended to **eight seeds per arm** (A0 and S20, seeds 3 to 8).
  S20's gain is taken to transfer to the production model if, over the eight
  seeds, the focus macro-F1 difference has a two-level interval excluding
  zero with no class harmed under the amended rule; otherwise the conclusion
  is that the VTB gain does not transfer to VTL at this sample size.
- 2026-10-26, **phase 1 of `docs/plan-next-booking.md`**, registered before any of its runs
  (booking 29 October to 8 November, two A100s).
  - **Data**: split v2 (`logs/2026-10-26-split-v2.md`). Every phase 1 run trains on the v2 pool and
    is scored on the full v2 validation set (29,018 snips); test and held-out-project snips are not
    scored until phase 2.
  - **Parity gate (day 1)**: ViT-B (`vit_base_patch16_384.augreg_in21k_ft_in1k`, 9 blocks) and
    ConvNeXt-B (`convnext_base.fb_in22k_ft_in1k` at 384 px, 2 blocks), the same checkpoints kimm
    converted, trained by `mewc-torch` (fp32, batch 16) and by `zaandahl/mewc-train:2.0.10`, screen
    scale (400 per class, 3 frozen and 12 progressive epochs), seeds 1 and 2. `mewc-torch` passes if,
    for each backbone, its seed-mean validation macro-F1 is no more than 0.005 below mewc-train's. If
    it fails, phase 1 continues on mewc-train and the modern families are probed on frozen features only.
  - **Speed levers (day 1 to 2)**, on ViT-B and ConvNeXt-B in `mewc-torch`, two seeds: bf16 against
    fp32, and batch 64 (learning rate ×2) against 16. A lever is adopted if seed-mean validation
    macro-F1 is no more than 0.003 lower and throughput rises.
  - **Shortlist rule (stage 2)**: accurate model = highest validation macro-F1 at any cost; deployable
    model = highest validation macro-F1 above 15 images/s on 8 CPU cores in `onnxruntime` (revised if
    Barry names target hardware before stage 2 ends); ties within the two-level interval go to the
    cheaper model.
  - **Synthetic re-test (stages 2 to 4)**: endpoints and minimum detectable effects are registered here
    once the v2 baseline's seed variance is measured, before any synthetic arm runs.
- 2026-10-29, day 1 of phase 1, registered before any race or label-check result:
  - **Architecture race (stage 2)**: the 30 candidates in `ops/2026-10-29/race.csv` (anchors ViT-L,
    ViT-B, ViT-S, ConvNeXt-B, ConvNeXt-S and EfficientNetV2-S; ConvNeXt V2, DINOv3 ViT and ConvNeXt,
    DINOv2, EVA-02, SigLIP 2, CAFormer, TinyViT, MobileNetV4, EfficientViT, FastViT, HGNetV2), one seed,
    screen scale, in `mewc-torch` with whichever speed levers pass. Size: 384 px (392 for patch-14
    models); EVA-02-S, FastViT and HGNetV2 at their native 336, 256 and 288. Unfreezing: plain ViTs
    their top 9 blocks, hierarchical models their top 2 stages. The ViT-B and ConvNeXt-B entries reuse
    their parity runs. A candidate that fails the CPU preflight (build, ONNX export within 1e-3 of
    PyTorch) is dropped before any GPU time.
  - **Families advancing to the mini-search**: the four families with the best validation macro-F1 of
    any member (anchors count with their family), plus the best family with a member above the
    deployable threshold if none of the four has one. CPU throughput for the threshold is measured on
    deep (Xeon E5-2683 v4, 8 threads, `onnxruntime` 1.31, batch 8), which runs at about 0.7 times the
    pilot's CPU, so the threshold is conservative there.
  - **Label check**: the ensemble is every `mewc-torch` parity run (ViT-B and ConvNeXt-B, three arms,
    two seeds); a snip is flagged when the ensemble's mean top probability is at least 0.9 for a class
    other than its label. Barry adjudicates the flags in descending probability; corrected labels apply
    to validation and test before any phase 1 result is reported, and validation metrics are recomputed
    from saved probabilities. Test probabilities from the label check are used for nothing else.
- 2026-10-31, after the race (`logs/2026-10-30-day2.md`), before any mini-search result:
  - **Recipe**: a linear warmup over the first 300 steps of each fresh optimiser joins the recipe. Without it,
    unfreezing collapsed MobileNetV4 and EfficientViT and damaged DINOv3 ConvNeXt-T and SigLIP 2-B. Warmup
    reruns gained +0.002 on ConvNeXt-T (no shock) and +0.006 on ViT-B, which closed the batch-64 deficit,
    so batch 64 with warmup stands. Results are on the corrected labels (v2c).
  - **Families advancing** (best member, v2c macro-F1): DINOv3 ViT (ViT-L 0.9687), EVA-02 (B 0.9674),
    ConvNeXt V2 (L 0.9662), ViT (L 0.9661) and, as a deviation, MetaFormer (CAFormer-S36 0.9657). It is
    0.0004 behind fourth place, inside the 0.001–0.003 seed spread, and five times faster on CPU than ViT-L,
    so the tie goes to the cheaper family as the shortlist rule does for models. ConvNeXt V2-N (16.5 img/s)
    covers the deployable track.
  - **Mini-search** (`ops/2026-10-31/mini_trials.csv`): two members per family (DINOv3 L and B, EVA-02 B
    and L, ConvNeXt V2 L and N, ViT L and B, CAFormer S36 and B36), each with five variants at screen
    scale, seed 1, warmup 300:
    - base (learning rate 2e-4, race unfreezing);
    - learning rate 1e-4;
    - learning rate 4e-4;
    - more unfrozen (plain ViTs 12 or 16 blocks, hierarchical 3 stages);
    - fewer unfrozen (5 blocks or 1 stage).
    Large members and the more-unfrozen variants use gradient checkpointing, which leaves the computation
    unchanged. Each member's best variant goes forward; the accurate and deployable shortlists follow the
    stage 2 rule.
- 2026-11-01, before any of its runs: **phase 1 synthetic re-test** (`ops/2026-11-01`), on gpu-5 after its
  mini-search.
  - **Data:** split v2 with all label corrections (val, test, and the training pool's 283 changes, applied
    on gpu-5 just before the first run). The four pseudo-rare classes (spotted-tailed quoll, forester kangaroo,
    black currawong, black rat) are cut to their 50-snip subsets (Stage A run `a_sv2`); every other class keeps
    its full pool.
  - **Synthetic set:** `translate_v2`, 200 look-alike translations per class with the S20 recipe on the v2
    adapters (logged on 31 October). Barry's blind audit and the production model agree that the quoll
    translations mostly keep the eastern quoll's look.
  - **Arms**, ViT-B, screen scale, the mewc-torch recipe (bf16, batch 64, warmup 300):
    - **A0:** the 50 real snips per class.
    - **S20:** the 50 real snips listed 16 times plus the 200 translations, so 20% of draws are synthetic.
    - **S20f:** S20 with the synthetic rows cycling through only the translations the production VTL
      assigns to the target class (PLAN filter 2). Share and real exposure match S20; 73, 116, 142 and 164
      pass for quoll, rat, currawong and kangaroo.
    - **R:** full real data, seeds 1 and 2 only, as the headroom reference.
    A0, S20 and S20f run seeds 1 to 8, paired by seed.
  - **Primary endpoint:** macro-F1 over the four classes on the v2c validation snips (500 per class), as the
    difference S20 − A0 and S20f − A0 with two-level bootstrap intervals (snips within seeds, then seeds).
    An arm helps if its interval excludes zero and no non-focus class is harmed under the amended rule
    (2026-10-22). S20f against S20 is secondary: it tests whether the identity filter adds anything.
  - **Validation is also the selection set:** the best epoch is picked on 100 validation snips per class, a
    small optimism common to all arms. Test snips (2,000 per class) stay sealed for phase 2.
  - **Deviation:** the minimum detectable effect was to be registered from a measured v2 baseline seed
    variance. That measurement does not exist yet, so the achieved interval widths will be reported instead.
- 2026-11-02, after the mini-search and the re-test, before any shortlist-seed result:
  - **Seeded shortlist round** (`ops/2026-11-02`), inserted before recipe tuning. Seed-to-seed SD of
    overall macro-F1 is 0.0053 (eight A0 seeds of the re-test, ViT-B). That is larger than the gaps among
    the seven best mini-search members (0.9675 to 0.9704), so one seed cannot apply the tie rule.
    - **Accurate track:** two further seeds (2 and 3) for DINOv3-L (lr 1e-4), ConvNeXt V2-L (base),
      EVA-02-L (16 blocks), CAFormer-S36 (lr 1e-4), EVA-02-B (lr 1e-4), ViT-L (16 blocks) and CAFormer-B36
      (3 stages).
    - **Deployable track** (at least 15 images/s on deep): ConvNeXt V2-N, EfficientNetV2-S, FastViT-SA24,
      MobileNetV4 hybrid-large and conv-large, and HGNetV2-B4, at lr 1e-4 with warmup (the best variant on
      average in the mini-search), seeds 1 to 3.
    - **Training pool:** the corrected pool on both instances. The accurate track's seed 1 trained on the
      uncorrected pool, 283 of 1.01M rows different.
    - **Rule:** the accurate model is the highest three-seed mean; any model within the two-level 95%
      interval of the leader that is cheaper on CPU wins the tie. The deployable model follows the same rule
      among the deployable models.
  - **Re-test outcome:** registered rule met (`ops/2026-11-01/retest_eval.json`), no class harmed.
    - S20 − A0 = +0.028 [+0.003, +0.055].
    - S20f − A0 = +0.030 [+0.006, +0.058].
    - Focus macro-F1: A0 0.837, S20 0.864, S20f 0.867, R 0.957.
    - The identity filter moves the gain from the quoll (+0.011 to +0.004) to the currawong (+0.064 to
      +0.084), with no net difference.
- 2026-11-02, decision 1 (deployment hardware), after two seed-2 shortlist results (DINOv3-L 0.9704,
  ConvNeXt V2-L 0.9703) and before any cost comparison:
  - **Barry (chat, 2 November):** "8-core CPU + RTX 2080", and "You can experiment with alien for a setup
    that matches that exactly". The A100 stays as the reference.
  - **Reference machine:** alien (i7-9700K, 8 cores; RTX 2080, 8 GB), `ops/2026-11-02/hw_bench.py`:
    `onnxruntime` on 8 CPU threads at batch 8, and CUDA fp32 and fp16 at batch 8 and 32.
  - **Rule revision:** the deployable threshold is 15 images/s on alien's 8 cores, replacing deep. The
    accurate-track tie goes to the model that is cheaper on the RTX 2080; the deployable-track tie to the
    one cheaper on the CPU. Accuracy endpoints are unchanged.
  - **Outcome on alien** (`ops/2026-11-02/hw_alien.jsonl`, random weights, images/s):

    | Model | CPU, 8 threads | 2080 fp32, b32 | 2080 fp16, b32 |
    |---|---:|---:|---:|
    | HGNetV2-B4 | 54.6 | 497 | 868 |
    | FastViT-SA24 (fused) | 45.9 | 450 | 780 |
    | MobileNetV4 conv-large | 27.3 | 250 | 450 |
    | MobileNetV4 hybrid-large | 25.1 | 243 | 437 |
    | EfficientNetV2-S | 17.9 | 213 | 348 |
    | ConvNeXt V2-N | 11.4 | 155 | 258 |
    | CAFormer-S36 | 4.4 | 69 | 154 |
    | EVA-02-B | 2.2 | 35 | 87 |
    | CAFormer-B36 | 1.8 | 33 | 85 |
    | ConvNeXt V2-L | 1.5 | 24 | 49 |
    | ViT-L | 1.1 | 18 | 53 |
    | DINOv3-L | 1.0 | 17 | 47 |
    | EVA-02-L | 0.6 | 11 | 29 |

    - alien's CPU runs these models at 0.5 to 1.1 times deep's speed (ConvNeXt V2-N 0.69, EfficientNetV2-S 0.79).
      ConvNeXt V2-N falls below 15 images/s and leaves the deployable track; its three shortlist seeds are
      withdrawn before they start. Five deployable models remain.
    - Every accurate-track model runs on the 2080. fp16 weights give 2 to 3 times fp32 throughput; fp16
      becomes the GPU deployment precision only if its validation predictions match fp32 on the chosen
      models. The accurate-track tie uses fp16 at batch 32 on that condition, and fp32 otherwise. The two
      rankings differ only in the order of ViT-L, ConvNeXt V2-L and DINOv3-L.
    - Fusing FastViT's reparameterisable branches (timm `reparameterize_model`) raises its CPU throughput
      from 32.4 to 45.9 and its 2080 throughput by 28%, with outputs unchanged (6.5e-9). `export.py` now
      fuses before export.
  - **Seed 4 for the accurate track**, appended to the queue tails on 2 November so neither GPU sits idle
    overnight (gpu-5: ConvNeXt V2-L, CAFormer-S36, CAFormer-B36, DINOv3-L; ngx-gpu: ViT-L, EVA-02-B,
    EVA-02-L). The registered three-seed rule decides; four-seed means and intervals are reported beside
    it and replace it only if every accurate model has its fourth seed by then.
- 2026-11-03, shortlist outcome (`ops/2026-11-03/shortlist_eval.json`; two-level intervals of the
  difference from each track's leader, seeds resampled within model and snips jointly):
  - **Accurate track.** Every model has its fourth seed, so the four-seed analysis decides, as registered.
    - DINOv3-L leads at 0.9699.
    - EVA-02-L (−0.0011), ConvNeXt V2-L (−0.0020) and EVA-02-B (−0.0028, interval [−0.0066, +0.0007]) tie with it.
    - ViT-L, CAFormer-S36 and CAFormer-B36 fall below it.
    - The tie goes to the cheapest on the RTX 2080: **EVA-02-B**, at 86.5 images/s fp16 (34.8 fp32), against
      47.2 for DINOv3-L. fp32 and fp16 give the same order.
    - Under the three-seed rule, CAFormer-S36 would also have tied and won on cost. Its fourth seed (0.9603)
      took it out.
  - **Deployable track.** EfficientNetV2-S leads at 0.9462.
    - FastViT-SA24 (−0.0019), HGNetV2-B4 (−0.0029) and MobileNetV4 hybrid-large (−0.0033) tie with it.
    - MobileNetV4 conv-large falls below it.
    - The tie goes to the fastest on alien's 8 cores: **HGNetV2-B4**, at 54.6 images/s against 17.9.
  - Seed 1 of the accurate track trained on the uncorrected pool. Every other run used the corrected pool.
- 2026-11-03, recipe tuning, registered before any trial result (`ops/2026-11-03`):
  - **Models:** EVA-02-B and HGNetV2-B4, at screen scale, fixed compute (400 per class, 3 frozen + 12
    progressive epochs), bf16, batch 64 and warmup 300 throughout.
  - **Stage 1:** 40 scrambled-Sobol trials per model, seed 1, over eight dimensions:
    - lr: log, 2e-5 to 6e-4;
    - weight decay: log, 1e-5 to 0.1;
    - unfrozen depth: EVA-02-B 3 to 12 blocks, HGNetV2-B4 1 to 4 stages;
    - final learning-rate fraction: log, 0.02 to 1;
    - maximum dropout: 0.05 to 0.6;
    - maximum RandAugment magnitude: 0.2 to 1.0;
    - RandAugment ops: 1 to 4;
    - focal gamma: 0 to 3.
    The dropout and augmentation ramps keep MEWC's four-stage linear shape.
  - **Stage 2:** the top 8 trials per model by seed-1 macro-F1 run seeds 2 and 3.
    - The best recipe is the highest three-seed mean. It and the runner-up go to medium-scale confirmation,
      two seeds, with the current recipe as the default anchor.
    - The anchor at screen scale is the shortlist runs on the corrected pool: EVA-02-B seeds 2 to 4 and
      HGNetV2-B4 seeds 1 to 3. Each tuned recipe is reported against it, with a two-level interval.
    - Selecting the best of eight leaves some optimism in its three-seed mean. The medium-scale runs are the
      unbiased check.
  - **fANOVA** (`optuna`'s evaluator on the 40 trials) is diagnostic: it says which dimensions matter, and
    no decision depends on it.
  - **Placement:**
    - ngx-gpu: 25 EVA-02-B trials;
    - ngx-gpu-5: 15 EVA-02-B and 40 HGNetV2-B4 trials, interleaved;
    - about 24 h on each.
    - A probe of full-depth EVA-02-B at batch 64 peaked at 27.3 GiB, so no gradient checkpointing.
- 2026-11-04, recipe tuning stage 1, and a deviation:
  - **Divergence bug:** 10 of the 40 HGNetV2-B4 trials went to NaN in their first unfrozen epoch. All 10 have
    focal gamma below 1 (10 of the 13 such trials); none of the 27 with gamma of 1 or more diverged. The
    focal term (1 − p)^γ has an infinite gradient wherever p rounds to 1 when γ < 1, so this is a numerical
    bug, not a property of the recipe.
  - **Fix:** `train.py` clamps 1 − p at 1e-7, as the Keras focal loss in mewc-train clips its predictions.
    Every earlier run used γ = 2, where the clip changes nothing measurable.
  - **Deviation:** the 10 trials rerun unchanged with the fix, before stage 2 picks HGNetV2-B4's top 8.
    EVA-02-B had no divergences (13 trials with γ < 1), so its stage 1 stands as run.
  - **EVA-02-B stage 1:**
    - top 8 by seed-1 macro-F1: trials 21, 16, 23, 39, 11, 12, 26 and 3 (0.9694 to 0.9672); median 0.9628;
    - the anchor's mean over seeds 2 to 4 is 0.9669;
    - fANOVA: lr 0.43, focal gamma 0.30, final learning-rate fraction 0.12, everything else 0.06 or less;
    - lower lr and a lower final fraction rank better (Spearman −0.5 each).
  - **Stage 2 placement:** EVA-02-B seeds 2 and 3 run on ngx-gpu (11 runs) and gpu-5 (5 runs). gpu-5 first
    finishes the HGNetV2-B4 reruns; then `ops/2026-11-04/stage2_g5.sh` picks HGNetV2-B4's top 8 from the
    complete stage 1 and runs them ahead of its EVA-02-B share.
- 2026-11-05, recipe tuning stage 2 outcome (`ops/2026-11-05/stage2_eval.json`; three-seed means, two-level
  intervals against the default-recipe anchor):
  - **EVA-02-B:** best t21 0.9706, +0.0037 [+0.0007, +0.0068]; runner-up t16 0.9703, +0.0035 [+0.0004,
    +0.0064]. Anchor 0.9669. Only these two exclude zero; t03 and t12 fall to the anchor.
    - t21: lr 1.9e-4, weight decay 3.9e-5, 8 blocks, final fraction 0.085, dropout to 0.35, magnitude to 0.41,
      3 ops, gamma 0.34.
    - t16: lr 7e-5, weight decay 0.020, 10 blocks, final fraction 0.026, dropout to 0.25, magnitude to 0.96,
      2 ops, gamma 0.84.
  - **HGNetV2-B4:** best t23 0.9535, +0.0102 [+0.0058, +0.0146]; runner-up t21 0.9535, +0.0102 [+0.0044,
    +0.0154]. Anchor 0.9433. Four of the eight beat the anchor with intervals clear of zero.
    - t23: lr 1e-4, weight decay 2.5e-4, 4 stages, final fraction 0.057, dropout to 0.15, magnitude to 0.99,
      1 op, gamma 1.27.
    - t21: lr 2.7e-4, weight decay 4e-5, 3 stages, final fraction 0.028, dropout to 0.48, magnitude to 0.38,
      2 ops, gamma 1.52.
  - **HGNetV2-B4 fANOVA** (all 40 trials after the reruns): focal gamma 0.38, lr 0.19, magnitude 0.18, final
    fraction 0.08, everything else 0.08 or less. Deeper unfreezing (Spearman +0.31) and a lower final fraction
    (−0.39) rank better.
  - The common thread is a schedule that decays further than the default (final fraction 0.03 to 0.09
    against 1), plus deeper unfreezing for HGNetV2-B4.
- 2026-11-05, before any of its runs: **medium-scale confirmation** (`ops/2026-11-05`).
  - **Medium scale** is 20% of production compute: mewc-train production is 4,000 per class with 10 frozen
    and 30 progressive epochs; medium is 1,600 per class with 4 frozen and 16 progressive epochs in four
    stages of 4. Everything else is as in each recipe's stage-1 config.
  - **Runs:** per model, the best two stage-2 recipes and the anchor (EVA-02-B lr 1e-4, 9 blocks; HGNetV2-B4
    lr 1e-4, 2 stages), seeds 1 and 2. Seed 1 runs on ngx-gpu and seed 2 on gpu-5, HGNetV2-B4 first.
  - **Rule:** each model's interim recipe is the tuned recipe with the higher two-seed mean macro-F1, if
    that mean is above the anchor's. Otherwise the default recipe stays. The difference from the anchor is
    reported with a two-level interval; with two seeds it is wide, so the rule rests on the mean.
  - **Fidelity:** screen-to-medium agreement on these three recipes per model is reported as a partial
    fidelity check. Three recipes cannot measure rank correlation; they can show a reversal.
- 2026-11-05, before any of its runs: **synthetic gain against training scale** (`ops/2026-11-05/synth_scale_*`),
  chosen by Barry over the real low-count classes for this booking (5 November, button answer "Synthetic test").
  - **Question:** whether the synthetic-snip gain survives larger training runs. From screen to medium each
    synthetic snip is seen four times as often, so the gain could shrink or turn into harm. The review of
    25 October flagged this risk.
  - **Design:** HGNetV2-B4 on the current recipe (lr 1e-4, 2 stages), arms A0 and S20 of the phase 1 re-test
    (the same lists, `v2_runs/arms`, copied to ngx-gpu and checked by checksum), at screen and medium scale,
    seeds 1 to 8 paired within each scale: 32 runs on ngx-gpu, about 23 h. S20f is left out, since it did not
    differ from S20.
  - **Primary endpoint:** focus macro-F1 (the four pseudo-rare classes), S20 − A0 at medium scale, with a
    two-level interval (`synth_scale_eval.py`). The gain holds at medium scale if the interval excludes zero
    and no non-focus class is harmed (same rule as the re-test).
  - **Secondary:** the scale interaction, the medium gain minus the screen gain, with its interval. The
    screen arm also replicates the ViT-B re-test on a second architecture.
- 2026-11-05, **production-scale runs** (`ops/2026-11-05/prod_build.py`): mewc-train production compute
  (4,000 per class, 10 frozen + 30 progressive epochs in stages of 7), one seed each.
  - EVA-02-B and HGNetV2-B4, each on its interim recipe (medium-scale rule above) and on the anchor.
  - The anchors need no decision and run first on gpu-5 after its medium runs. The interim-recipe runs follow
    once the medium-scale results are in: EVA-02-B on ngx-gpu after the synthetic test, HGNetV2-B4 on gpu-5.
  - One seed cannot settle small gaps, but it can show whether a tuned recipe's gain reverses at full scale.
- 2026-11-06, **medium-scale confirmation outcome** (`ops/2026-11-06/medium_eval.json`; two-seed means, two-level
  intervals against the anchor):

  | Model | Recipe | Screen (3 seeds) | Screen vs anchor | Medium (2 seeds) | Medium vs anchor |
  |---|---|---|---|---|---|
  | EVA-02-B | t21 | 0.9706 | +0.0037 | 0.9725 | +0.0003 [−0.0039, +0.0051] |
  | EVA-02-B | t16 | 0.9703 | +0.0034 | 0.9723 | +0.0001 [−0.0040, +0.0034] |
  | EVA-02-B | anchor | 0.9669 | | 0.9722 | |
  | HGNetV2-B4 | t23 | 0.9535 | +0.0102 | 0.9626 | −0.0010 [−0.0081, +0.0054] |
  | HGNetV2-B4 | t21 | 0.9535 | +0.0102 | 0.9608 | −0.0027 [−0.0087, +0.0023] |
  | HGNetV2-B4 | anchor | 0.9433 | | 0.9635 | |

  - **The screen-scale gains did not transfer.** At medium scale the anchor gains +0.005 (EVA-02-B) and +0.020
    (HGNetV2-B4) over its screen score and catches the tuned recipes. The tuned recipes gain only +0.002 and
    +0.008. Tuning at screen scale selected recipes that converge faster on a short budget (all of them
    decay the learning rate further than the anchor), not recipes that end better. The review's fidelity
    risk is realised.
  - **Rule outcome:** EVA-02-B's interim recipe is t21 (its mean is above the anchor's by 0.0003, inside any
    reasonable noise). HGNetV2-B4 keeps the default recipe, so its tuned production run is dropped; the anchor
    production run is that model's interim run.
  - **Consequence for phase 2:** recipe search for these models has to run at medium scale or above, or not
    at all. The default recipes are as good as anything found here.
- 2026-11-06, partial **synthetic scale test** result, before any production-scale synthetic run: at screen scale
  (8 seeds), HGNetV2-B4 S20 − A0 focus macro-F1 = +0.023 [+0.014, +0.033], no non-focus class harmed. That
  replicates the ViT-B re-test (+0.028) on a second architecture. Medium scale has 2 of 8 seed pairs.
- 2026-11-06, before any of its runs: **synthetic scale test extended to production scale**
  (`ops/2026-11-06/synth_prod_build.py`).
  - The gpu time freed by dropping HGNetV2-B4's tuned production run, plus the time left after the registered
    production runs, goes to A0 and S20 at production compute (4,000 per class, 10 + 30 epochs). HGNetV2-B4,
    current recipe, seeds 1 to 6 paired: seeds 1 to 4 on gpu-5 after its anchor production runs, 5 and 6 on
    ngx-gpu after EVA-02-B t21 production. About 5 h per run.
  - **Endpoint:** S20 − A0 focus macro-F1 at production scale, and the production gain minus the screen gain,
    both with two-level intervals (`synth_scale_eval.py`, extended to a third scale). Same no-harm rule.
- 2026-11-07, **synthetic scale test, medium scale complete** (`ops/2026-11-05/synth_scale_eval_medium.json`;
  HGNetV2-B4, current recipe, 8 seed pairs per scale):

  | Scale | Focus A0 | Focus S20 | S20 − A0 | Non-focus harmed |
  |---|---|---|---|---|
  | screen | 0.8405 | 0.8635 | +0.023 [+0.013, +0.033] | none |
  | medium | 0.8139 | 0.8429 | +0.029 [+0.005, +0.054] | none |

  - **Primary endpoint met:** the gain holds at medium scale (interval excludes zero, no class harmed). The
    medium-minus-screen difference is +0.006 [−0.020, +0.032], so there is no sign of the gain shrinking.
  - **Mechanism, by observation:** A0's focus score falls by 0.027 from screen to medium, while overall
    macro-F1 rises. With four times the draws, the 50 real snips per focus class are seen four times as
    often, and those classes overfit; the synthetic snips cushion that. The currawong gains most at both
    scales (+0.043, +0.064).
  - Production scale (6 pairs) is running and finishes about 10:00 UTC on 8 November.
- 2026-11-07, **production-scale anchors** (one seed each, validation macro-F1): EVA-02-B 0.9689 (medium two-seed
  mean 0.9722, screen 0.9669), HGNetV2-B4 0.9670 (medium 0.9635, screen 0.9433). EVA-02-B's production score
  is below both medium seeds (0.9715, 0.9729); one seed cannot separate that from noise, and the t21
  production run (due about 12:00 UTC on 7 November) gives a second EVA-02-B production point.
- 2026-11-08, **EVA-02-B production comparison** (one seed each, validation macro-F1): t21 0.9633, anchor 0.9689,
  so t21 − anchor = −0.0056. Across scales t21's difference from the anchor goes +0.0037 (screen, 3 seeds),
  +0.0003 (medium, 2 seeds), −0.0056 (production, 1 seed). The trend is consistent with screen-scale tuning
  favouring fast convergence at the cost of the end point. The default recipe stays for both models into
  phase 2.
- 2026-11-08, interim note (not an endpoint): production-scale synthetic pairs 1 and 2 on gpu-5 give focus A0
  0.769 and S20 0.806. A0's focus score keeps falling with scale (screen 0.841, medium 0.814), and S20's
  margin is not shrinking. The registered evaluation runs once all six pairs are in.
- 2026-11-08, **synthetic scale test outcome** (`ops/2026-11-05/synth_scale_eval_final.json`; HGNetV2-B4, current
  recipe):

  | Scale | Seed pairs | Focus A0 | Focus S20 | S20 − A0 | Non-focus harmed |
  |---|---|---|---|---|---|
  | screen | 8 | 0.8405 | 0.8635 | +0.023 [+0.014, +0.032] | none |
  | medium | 8 | 0.8139 | 0.8429 | +0.029 [+0.003, +0.055] | none |
  | production | 6 | 0.7837 | 0.8248 | +0.041 [+0.024, +0.056] | none |

  - **Primary endpoint met at medium scale and at production scale.** Production minus screen is +0.018
    [−0.001, +0.034]; medium minus screen +0.006 [−0.022, +0.035].
  - Overall macro-F1 (A0, S20): screen 0.929, 0.932; medium 0.944, 0.946; production 0.942, 0.947. A0's
    overall score falls from medium to production because its focus classes overfit.
  - Phase 1 is closed. The summary and the next booking's list are in `docs/phase1-summary.md`.
- 2026-11-13, before any of its runs: **third booking** (17 November to 1 December; Barry, 13 November: "They're
  all yours to do with as you think best!"). The design and every rule are in `docs/plan-booking-3.md`; this
  entry registers them.
  - **Q1, real low-count classes:** the 25 in-model `need_more` and `too_few` classes. HGNetV2-B4 at
    production, A0 (full real pool) against S20 (per class, real rows repeated round(4 × 1,600 / n_real)
    times plus 1,600 look-alike translations), 8 paired seeds. Generator: Stage B adapters on `a_sv2` (split
    v2), look-alike = the eligible class most confused with the class over 127 saved runs
    (`ops/2026-11-13/rare_profile.csv`). Endpoint: S20 − A0 macro-F1 over the 25 classes on validation,
    two-level interval; S20 helps if the interval excludes zero and no other class is harmed.
  - **Q2, shortlist at medium scale:** the screen-scale tie sets (accurate: DINOv3-L, EVA-02-L, ConvNeXt V2-L,
    EVA-02-B; deployable: EfficientNetV2-S, FastViT-SA24, MobileNetV4-HL, HGNetV2-B4), two seeds at medium
    scale, decided by the shortlist rule (PLAN 2026-11-02) with the 2080 fp16 and 8-core CPU cost keys.
  - **Q3, accurate-model schedule:** EVA-02-B at 2,400 per class (6 + 24) for two seeds and a third medium
    seed; the accurate model trains at the length with the highest mean validation macro-F1.
  - **Q4, worth of a synthetic snip:** pseudo-rare real-only arms with 100 and 200 snips per class (nested on
    the 50), HGNetV2-B4 at production, seeds 1 to 6; descriptive.
  - **Q5, final models:** two train-only seeds per track on the chosen model, schedule and data; test and
    held-out-project test scored once, on corrected and original labels; a refit on train + validation
    (`"select": "last"`) per track as the release candidate; ONNX and fp16 parity on alien.
  - **Q6 (stretch):** distillation of the accurate model into the deployable one.
  - `train.py` now logs validation macro-F1 per epoch on the selection subset and takes `"select": "last"`;
    training is otherwise unchanged (CPU smoke test on 13 November).
- 2026-11-18, before any Q1 S20 result: **secondary arm S20f** for the real low-count classes. A contact sheet of
  six translations per class (17 classes finished) showed that some keep the look-alike's identity: goat
  translations from cattle are still cattle; guinea fowl and owlet-nightjar are mixed; brown goshawk (200
  steps, 68 snips) is murky. S20f is S20 with the synthetic rows cycling through only the translations the
  production VTL assigns to the class (as phase 1's S20f), keeping share and real exposure; a class with no
  passing translation gets none. HGNetV2-B4 production, seeds 1 to 8, appended to gpu-5's queue. S20f − A0 is
  reported with the registered interval and harm rule; S20f − S20 is secondary. The primary endpoint stays
  S20 − A0.
- 2026-11-20, **third booking: Q1, Q3 and the deployable half of Q2.**
  - **Q1, real low-count classes** (`ops/2026-11-13/q1_eval.json`; HGNetV2-B4 production, 8 paired seeds):
    macro-F1 over the 25 classes A0 0.9261, S20 0.9233, S20 − A0 = −0.0028 [−0.0114, +0.0069]; no other class
    harmed. **S20 does not help** by the registered rule. Overall macro-F1 0.9654 against 0.9651.
    - Per class (reported, not tested): −0.031 guinea fowl, −0.031 New Holland honeyeater, −0.023 eastern rosella
      through +0.018 European goldfinch and +0.023 brown goshawk.
    - Post hoc and descriptive: the per-class change is unrelated to the identity-filter pass rate (Spearman
      0.06) and falls with the classifiers' baseline confidence on the class (−0.51): synthetic snips helped the
      classes the models find hardest and cost the easy ones.
    - Read with phase 1: with 50 real snips per class, synthetic snips add +0.023 to +0.041 and the gain grows
      with scale. With 65 to 680 real snips and a production baseline of 0.926, the same recipe adds nothing.
      S20f (identity-filtered) runs later and tests whether filtering changes that.
  - **Q3, accurate-model schedule:** EVA-02-B validation macro-F1 by length: screen 0.9669 (3 seeds), medium
    0.9728 (0.9715, 0.9729, 0.9739), 2,400 per class 0.9719 (0.9717, 0.9721), production 0.9689 (1 seed). By the
    rule, **the accurate model trains at medium length**.
  - **Q2, deployable track at medium scale** (`ops/2026-11-20/q2_eval_deployable.json`): EfficientNetV2-S 0.9644
    leads; FastViT-SA24 (−0.0007 [−0.0046, +0.0031]) and HGNetV2-B4 (−0.0009 [−0.0060, +0.0042]) tie;
    MobileNetV4-HL is out (−0.0058 [−0.0113, −0.0009]). The tie goes to the cheapest on 8 CPU cores:
    **HGNetV2-B4 stays** (54.6 images/s, against 45.9 and 17.9).
  - **Consequences for Q5:** the final models train on the real pool only (no synthetic snips). The deployable
    model's train-only seeds are Q1's eight A0 production runs. Its release candidate, a refit on train plus
    validation at production length (`"select": "last"`, `ops/2026-11-20/rf_hgnetv2_b4_s1.json`), is appended to
    ngx-gpu-4's queue. The accurate model waits for Q2's accurate track (DINOv3-L, ConvNeXt V2-L, EVA-02-L,
    about 24 hours).
- 2026-11-23, **Q2 accurate track at medium scale** (`ops/2026-11-20/q2_eval.json`): ConvNeXt V2-L 0.9733 (0.9709,
  0.9757) leads; EVA-02-L 0.9732 (−0.0001 [−0.0044, +0.0045]), EVA-02-B 0.9722 (−0.0011 [−0.0059, +0.0033]) and
  DINOv3-L 0.9703 (−0.0029 [−0.0091, +0.0040]) all tie. The tie goes to the cheapest on the 2080 in fp16:
  **EVA-02-B stays the accurate model** (86.5 images/s, against 49.4, 47.2 and 29.4). Seed-to-seed spread in
  the large models is up to 0.006, so two seeds cannot separate the four.
- 2026-11-23, before any of its results: **Q5 test scoring and Q6 distillation.**
  - **Final models:** EVA-02-B at medium length and HGNetV2-B4 at production length, real pool only.
    - The refits on train + validation (`rf_eva02_b_s1`, `rf_hgnetv2_b4_s1`, `"select": "last"`) are the release
      candidates. Their registry "validation" scores are meaningless, because validation is in their training
      list (`rf_hgnetv2_b4_s1` 0.9969).
  - **Test scoring, once** (`ops/2026-11-23/test_score.sh`, `test_eval.py`): every train-only seed of the final
    configurations and both refits score the sealed test and held-out-project test snips: HGNetV2-B4 seeds 1
    to 8 and refit, EVA-02-B seeds 1 to 3 and refit, 13 models (`test_runs.txt`).
    - This is more than the two seeds per track registered on 13 November. All available seeds give a better
      estimate, and the list was fixed before any test result.
    - Macro-F1 overall and over the 25 low-count classes, and accuracy, on corrected and original labels.
      Nothing is tuned or chosen afterwards.
  - **Q6, distillation:** teacher targets are the mean class probabilities of the three train-only EVA-02-B
    medium runs on each training snip, scored without augmentation. A student HGNetV2-B4 at production trains
    on (1 − 0.5) × focal loss + 0.5 × cross-entropy against those targets, seeds 1 to 4.
    - Comparison: paired with A0 seeds 1 to 4 (`pd_hgnetv2_b4_anchor`), overall validation macro-F1, two-level
      interval. Distillation helps if the interval excludes zero.
    - Known limits: the targets come from un-augmented views, while the student sees augmented ones; and the
      teacher has seen these snips, so its targets on rare classes are close to one-hot.
- 2026-11-23, **Q4, worth of a synthetic snip** (descriptive; `ops/2026-11-23/q4_realeq.json`; HGNetV2-B4
  production, pseudo-rare focus macro-F1, 6 seeds): real-only 50 snips 0.784, 100 snips 0.883, 200 snips 0.927,
  full pool 0.974; S20 (50 real + 200 translations) 0.825.
  - Read off the real-only curve, S20 equals **67 real snips** (bootstrap 60 to 75). The 200 translations are
    worth about 17 real snips, about one real snip per 12 translations.
  - Doubling the real snips from 50 to 100 gains +0.099, against S20's +0.041.
  - This fits Q1: a recipe that adds the equivalent of a few dozen real snips matters at 50 per class and is
    lost at 65 to 680 with a baseline of 0.926.
- 2026-11-23, before any of its runs: **Q2 extended to four seeds in spare time.** Medium-scale seeds 3 and 4 for
  ConvNeXt V2-L, EVA-02-L and DINOv3-L, seed 4 for EVA-02-B (seed 3 exists), and seeds 3 and 4 for
  EfficientNetV2-S, FastViT-SA24 and HGNetV2-B4, at the end of each queue (`ops/2026-11-23/seeds34_*.queue`).
  The same evaluation at four seeds is reported for the write-up. The release choice stays EVA-02-B and
  HGNetV2-B4, unless a model's four-seed interval against the chosen model lies entirely above zero; that
  model's refit then trains as a second release candidate, if the lease allows.
- 2026-11-24, **Q5 test scoring outcome** (`ops/2026-11-23/test_eval.json`; scored once, nothing tuned after):

  | Model | Test macro-F1, corrected labels | Original labels | Validation macro-F1 | Held-out projects, corrected | Original |
  |---|---|---|---|---|---|
  | EVA-02-B, 3 train-only seeds | 0.9723 ± 0.0023 | 0.9685 | 0.9728 | 0.777 ± 0.016 | 0.798 |
  | EVA-02-B refit (train + val) | 0.9725 | 0.9686 | | 0.779 | 0.805 |
  | HGNetV2-B4, 8 train-only seeds | 0.9605 ± 0.0022 | 0.9567 | 0.9654 | 0.723 ± 0.022 | 0.745 |
  | HGNetV2-B4 refit (train + val) | 0.9664 | 0.9625 | | 0.751 | 0.777 |

  - Accuracy on test: 0.988 (EVA-02-B) and 0.983 (HGNetV2-B4). On held-out projects: 0.971 and 0.960.
  - Macro-F1 over the 25 low-count classes on test: EVA-02-B 0.939, HGNetV2-B4 0.917.
  - **Validation was barely optimistic.** EVA-02-B's test score is within 0.0005 of validation, and
    HGNetV2-B4 is 0.005 lower. Despite repeated model selection on validation, the selection bias is small.
  - **Label-review effect** (the bias flagged on 5 November): scored against the original test labels, every
    model's macro-F1 falls by 0.0038 to 0.0039. Report both.
  - **Held-out projects:** macro-F1 falls to 0.72 to 0.78, while accuracy stays at 0.96 to 0.97. Many classes
    have few snips there: the held-out-project test covers 62 of the 96 classes, 24 of them with fewer than 10
    snips (median 33), so per-class F1 is noisy. The low-count classes drop to 0.50 to 0.61.
    - On these snips the original labels score higher than the corrected ones (+0.02), matching the review's
      finding that the flagged labels there were more often right than the models.
    - Generalising to new projects, not the recipe, is the main gap for deployment.
  - **Refit on train + validation** adds +0.006 test macro-F1 for HGNetV2-B4 and +0.0002 for EVA-02-B.
- 2026-11-24, **fp16 deployment check** (decision 1's condition; `ops/2026-11-24/fp16_parity.py`, run on alien's
  RTX 2080):
  - Both refits exported to ONNX (fused) and matched PyTorch within 1e-6.
  - On 2,000 validation snips, CUDA fp16 agreed with CUDA fp32 on every top-1 prediction for both models; the
    largest probability difference was 0.006 (HGNetV2-B4) and 0.005 (EVA-02-B). CPU fp32 matched CUDA fp32
    within 4e-6.
  - **fp16 is adopted for the 2080**, at the measured 868 (HGNetV2-B4) and 87 (EVA-02-B) images/s at batch 32.
  - The ONNX files sit beside the refits on alien (`~/work/finals/runs`) and are rebuilt by `mewc_torch.export`.
- 2026-11-24, **Q6 distillation outcome** (`ops/2026-11-24/q6_kd.json`; HGNetV2-B4 production, EVA-02-B soft
  targets at weight 0.5, paired with the default-recipe seeds 1 to 4; macro-F1 over all 96 classes on validation,
  two-level bootstrap):
  - Distilled 0.9689 (seeds 0.9681, 0.9696, 0.9668, 0.9711) against 0.9660 (0.9670, 0.9655, 0.9642, 0.9673):
    **+0.0029 [+0.0001, +0.0055]**. The interval excludes zero, narrowly, so by the registered rule
    distillation helps. No class is harmed.
  - The deployable model's final configuration becomes the distilled one.
- 2026-11-24, before its runs: **distilled refit and its test scoring.** These follow from Q5's rules with the
  distilled configuration:
  - The deployable release candidate is `rfkd_hgnetv2_b4_s1`: train + validation, `"select": "last"`, the
    same teacher. Training rows keep their Q6 targets; validation rows take the mean of the three train-only
    EVA-02-B runs' validation probabilities (out of sample; `ops/2026-11-24/kd_refit_prep.py`).
  - The four train-only distilled runs and the refit score the sealed test and held-out-project snips once, on
    both label versions, as the other final models did.
  - It runs on ngx-gpu-4 after the current ConvNeXt V2-L seed, ahead of the remaining four-seed runs
    (`ops/2026-11-24/rfkd.sh`). It is then exported to ONNX, with fp16 parity checked on alien.
  - The non-distilled HGNetV2-B4 refit stays as the fallback if the distilled refit fails a check.
- 2026-11-25, **distilled models on test** (`ops/2026-11-24/test_eval_kd.json`; scored once, nothing tuned after):

  | Model | Test macro-F1, corrected | Original | Held-out projects, corrected | Original |
  |---|---|---|---|---|
  | HGNetV2-B4 distilled, 4 train-only seeds | 0.9668 ± 0.0009 | 0.9629 | 0.730 ± 0.020 | 0.753 |
  | HGNetV2-B4 distilled refit | 0.9676 | 0.9637 | 0.743 | 0.767 |
  | HGNetV2-B4, 8 train-only seeds (for comparison) | 0.9605 ± 0.0022 | 0.9567 | 0.723 ± 0.022 | 0.745 |
  | HGNetV2-B4 refit (for comparison) | 0.9664 | 0.9625 | 0.751 | 0.777 |

  - Distillation's gain on test (+0.006 for the train-only seeds) is larger than on validation (+0.003). On
    held-out projects the two refits are level within seed spread. Accuracy on test: 0.986 for the refit.
  - The distilled refit is the fast release model.
- 2026-11-25, **Q1 secondary arm S20f outcome** (`ops/2026-11-24/q1_S20f.json`, `q1_S20f_vs_S20.json`; 8 paired
  seeds, macro-F1 over the 25 low-count classes on validation):
  - S20f − A0 = +0.0003 [−0.0076, +0.0107]: no help, no class harmed.
  - S20f − S20 = +0.0031 [−0.0043, +0.0113]: filtering the translations by the production VTL's identity
    check does not rescue the synthetic arm.
  - With Q1 (S20 − A0 = −0.0028), synthetic snips by this recipe do not help the real low-count classes. The
    release models train on real snips only.
- 2026-11-25, **release licence** (Barry, 25 November: "CC BY-NC 4.0 yep"): weights CC BY-NC 4.0, as for the
  2024 MEWC Tasmanian model; `inference.py` MIT. The training images include eBird and iNaturalist photographs
  (13% of training snips).
- 2026-11-27, **Q2 at four seeds** (`ops/2026-11-20/q2_eval_4seeds.json`; the registered extension of 2026-11-23):
  - Accurate: DINOv3-L 0.9726, EVA-02-B 0.9725, EVA-02-L 0.9725, ConvNeXt V2-L 0.9715. All tie.
    Against EVA-02-B every interval contains zero (DINOv3-L +0.0001 [−0.0043, +0.0044]).
  - Deployable: EfficientNetV2-S 0.9646, FastViT-SA24 0.9644, HGNetV2-B4 0.9626. All tie, and against
    HGNetV2-B4 every interval contains zero (EfficientNetV2-S +0.0021 [−0.0020, +0.0059]).
  - MobileNetV4-HL, out after two seeds, was not extended.
  - **The release choice stands; no second candidate.** At medium scale, the large models (300 M parameters)
    gain nothing over EVA-02-B (86 M), which is 2 to 3 times faster on the 2080.
- 2026-11-27, before any of its runs: **Q7, does an ensemble teacher improve distillation?** Q6 showed that
  soft targets from EVA-02-B lift HGNetV2-B4, by +0.003 on validation and +0.006 on test. An ensemble of the
  four tied accurate models is a stronger teacher.
  - **Teachers:** the mean class probabilities of 8 train-only medium models, DINOv3-L, ConvNeXt V2-L, EVA-02-L
    and EVA-02-B, each scored without augmentation on the training snips.
    - Teacher A uses seeds 1 and 3, the checkpoints on ngx-gpu-4. Teacher B uses seeds 2 and 4, on ngx-gpu-5;
      EVA-02-B seed 4 is copied there.
    - Each lane's students use its own teacher, so teacher seed variation is part of the comparison.
    - Each teacher's validation macro-F1 (mean of its 8 members' validation probabilities) is reported.
  - **Students** (kd_weight 0.5 throughout):
    - **(a) HGNetV2-B4, production:** `ekd_hgnetv2_b4_s1` to `s6` (s1 to s3 on teacher A, s4 to s6 on B),
      paired with `kd_hgnetv2_b4_s1` to `s6` (EVA-02-B teacher; s5 and s6 are new, on ngx-gpu-5).
    - **(b) EVA-02-B, medium:** `ekd_eva02_b_s1` to `s4` (teacher A), paired with `md_eva02_b_anchor_s1` to
      `s4`. It runs only after (a).
  - **Rule:** as Q6. Overall validation macro-F1 with a two-level bootstrap; the ensemble teacher helps if the
    interval excludes zero on the positive side and no class is harmed.
  - If (a) or (b) helps, that student's refit on train + validation trains next. Validation rows then take
    teacher A's members' validation probabilities. The refit is test-scored once and checked on alien.
  - Replacing a released model is Barry's call, since AddaxAI now distributes the current ones.
  - Addendum, the same day, before any Q7 result: both possible refits are queued at the end of their lanes,
    so the GPUs do not idle while a decision waits:
    - `rfekd_hgnetv2_b4_s1` on lane B, with teacher B's targets for training and validation rows;
    - `rfekd_eva02_b_s1` on lane A, with teacher A's.
    
    A refit counts only if its student passes the rule. Every Q7 student and both refits are then test-scored
    once, and the scores are reported whatever the outcome (`ops/2026-11-27/followon.sh`).
- 2026-11-30, **Q7 outcome** (`ops/2026-11-30/q7a.json`, `q7b.json`; validation macro-F1 over 96 classes, two-level
  bootstrap):
  - **Teachers:** the 8-model ensembles score 0.9789 (A) and 0.9795 (B) on validation; their members score
    0.967 to 0.977.
  - **(a) HGNetV2-B4 student:** ensemble teacher 0.9682 against EVA-02-B teacher 0.9687, 6 paired seeds:
    −0.0005 [−0.0031, +0.0020]. **No help.** A stronger teacher does not lift the small student further.
  - **(b) EVA-02-B student:** ensemble teacher 0.9742 against no distillation 0.9725, 4 paired seeds:
    +0.0017 [−0.0005, +0.0041]. **Not shown by the registered rule.**
  - No class is harmed in either. The two conditional refits do not count. Their test scores are reported
    descriptively, as registered.
- 2026-11-30, after the Q7 result, **post hoc: Q7(b) extended to 8 seeds.** This is optional stopping after a
  near miss and is reported as such: the registered 4-seed decision stands for the release. The extension
  measures the effect size for the write-up.
  - EVA-02-B medium seeds 5 to 8, without distillation and with teacher A, use the last GPU hours before
    parking: seeds 5 and 6 on ngx-gpu-4, seeds 7 and 8 on ngx-gpu-5 (teacher A relayed).
  - The 8-seed interval is reported beside the 4-seed one.
- 2026-11-30, **Q7 test scores** (descriptive, as registered; `ops/2026-11-30/test_eval_q7.json`, corrected labels):

  | Model | Test macro-F1 | Held-out projects |
  |---|---|---|
  | EVA-02-B, no distillation, 3 train-only seeds | 0.9723 ± 0.0023 | 0.777 ± 0.016 |
  | EVA-02-B, ensemble teacher, 4 train-only seeds | 0.9712 ± 0.0021 | 0.777 ± 0.014 |
  | EVA-02-B refit, released | 0.9725 | 0.779 |
  | EVA-02-B refit, ensemble teacher | 0.9734 | 0.785 |
  | HGNetV2-B4, EVA-02-B teacher, 6 train-only seeds | 0.9654 ± 0.0022 | 0.730 ± 0.018 |
  | HGNetV2-B4, ensemble teacher, 6 train-only seeds | 0.9639 ± 0.0023 | 0.748 ± 0.015 |
  | HGNetV2-B4 refit, ensemble teacher | 0.9664 | 0.750 |

  - The validation trend for (b) does not appear on test. The released models stand.
  - With seeds 5 and 6, distillation from EVA-02-B gives 0.9654 ± 0.0022 on test over 6 seeds, against
    0.9605 ± 0.0022 for 8 undistilled seeds: +0.005, revised from +0.006 at four seeds. The fast model's card
    is updated.
- 2026-12-01, **Q7(b) post hoc extension to 8 seeds** (`ops/2026-11-30/q7b_8seeds.json`):
  - EVA-02-B with the ensemble teacher scores 0.9741 against 0.9725 without distillation:
    +0.0016 [+0.0001, +0.0033]. The distilled run is ahead on all 8 seeds.
  - The interval just excludes zero, but the extension was decided after the 4-seed near miss. The effect did
    not appear on test (0.9712 against 0.9723, 4 train-only seeds against 3).
  - Read it as a small validation-set effect at most. The registered 4-seed decision and the released model
    stand.
