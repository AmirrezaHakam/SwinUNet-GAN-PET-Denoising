# Chapter 3 Technical Specification — SwinPix (Swin-UNet + PatchGAN)
<!-- Extracted directly from codebase inspection. All claims cited file:line. -->
<!-- Generated: 2026-08-16 -->

## 0. Project Structure

```
Codes/
├── Phase1_Preprocessing/
│   └── modules/
│       ├── stage06_noise_simulation.py   ← Poisson low-dose simulation
│       └── stage07_data_splitting.py     ← Subject-wise train/val/test split
├── Phase2_DeepLearning/                  ← Generator-only pretraining ("SwinPix Stage 1")
│   ├── config/exp001_baseline_swin_unet.yaml
│   └── src/
│       ├── models/swin_unet.py           ← Swin-UNet generator (canonical copy)
│       ├── training/{train.py, losses.py, charbonnier_loss.py, metrics.py}
│       └── data/dataset.py
├── Phase3_DeepLearning/                  ← GAN refinement ("SwinPix Stage 2")
│   ├── config/config_gan.yaml
│   ├── train_gan.py
│   ├── final_evaluation.py
│   └── src/
│       ├── models/{swin_unet.py (duplicate), discriminator.py, perceptual_loss.py}
│       ├── training/{gan_trainer.py, losses.py, charbonnier_loss.py, metrics.py}
│       └── data/dataset.py (duplicate)
└── thesis_analysis_outputs/              ← post-hoc analysis / this report
```

The project is a **two-stage pipeline**:
- **Stage 1 (Phase 2):** Swin-UNet generator trained alone with a pixel/structure/frequency hybrid loss.
- **Stage 2 (Phase 3):** The Stage-1 checkpoint is loaded as the GAN generator and fine-tuned adversarially against a PatchGAN discriminator, adding perceptual loss.

`Phase3_DeepLearning/src/models/swin_unet.py` is a byte-identical copy of `Phase2_DeepLearning/src/models/swin_unet.py`. All line citations below reference the Phase 2 copy unless the Phase 3-specific usage differs.

---

## 1. Generator Architecture (Swin-UNet)

### 1.1 High-Level Structure

The generator (`class SwinUNet`, `Phase2_DeepLearning/src/models/swin_unet.py:612-794`) is a symmetric U-shaped encoder-decoder built entirely from Swin Transformer blocks (no CNN backbone), following the Swin-UNet design pattern with skip connections.

| Stage | Component | Line(s) |
|---|---|---|
| Patch embedding | `PatchEmbed` | `swin_unet.py:575-604` |
| Encoder (4 stages) | `nn.ModuleList` of `BasicLayer` | `swin_unet.py:669-687` |
| Bottleneck | Deepest encoder stage (stage 4, no downsample) | `swin_unet.py:670-687` (loop, `downsample=None` when `i_layer == num_layers-1`, `swin_unet.py:684`) |
| Decoder (3 stages) | `nn.ModuleList` of `[PatchExpanding, Linear, BasicLayer]` | `swin_unet.py:690-728` |
| Skip connections | `torch.cat` + `nn.Linear` reduction | `swin_unet.py:773-776` |
| Final reconstruction | `FinalPatchExpanding` + `Conv2d` head | `swin_unet.py:732-740`, forward at `782-792` |

### 1.2 Swin Transformer Configuration

Defined in `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml:34-46` and consumed by `SwinUNet.__init__` (`swin_unet.py:623-641`):

```yaml
img_size: 256
patch_size: 4
in_channels: 1
num_classes: 1
embed_dim: 96
depths: [2, 2, 6, 2]          # encoder blocks per stage
decoder_depths: [2, 2, 2]     # decoder blocks per stage
num_heads: [3, 6, 12, 24]
window_size: 8
mlp_ratio: 4.0
dropout: 0.0
attn_dropout: 0.0
```
Source: `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml:34-46`

- **Number of stages:** 4 encoder stages, 3 decoder stages (`len(depths) = 4`, `swin_unet.py:645`; decoder loop `range(self.num_layers - 1)` = 3, `swin_unet.py:693`).
- **Blocks per stage:** `[2, 2, 6, 2]` for encoder (`swin_unet.py:630` default, overridden by config), `[2, 2, 2]` for decoder (`swin_unet.py:631`).
- **Feature map dimensions per stage** (derived from `embed_dim=96`, `patch_size=4`, `img_size=256`):

| Stage | Resolution (tokens) | Channel dim (C) | Formula source |
|---|---|---|---|
| Patch embed output | 64×64 (H/4, W/4) | 96 | `swin_unet.py:587` (`img_size // patch_size`) |
| Encoder stage 1 | 64×64 | 96 | `dim = embed_dim * 2^0`, `swin_unet.py:672` |
| Encoder stage 2 | 32×32 | 192 | `dim = embed_dim * 2^1` |
| Encoder stage 3 | 16×16 | 384 | `dim = embed_dim * 2^2` |
| Encoder stage 4 (bottleneck) | 8×8 | 768 | `dim = embed_dim * 2^3`, `num_features`, `swin_unet.py:648` |
| Decoder stage 1 | 16×16 | 384 | `swin_unet.py:696-710` |
| Decoder stage 2 | 32×32 | 192 | |
| Decoder stage 3 | 64×64 | 96 | |
| Final output | 256×256 | 1 | 4× `FinalPatchExpanding` + `Conv2d(96→1)` |

### 1.3 Attention Details

Implemented in `class WindowAttention` (`swin_unet.py:147-228`) and `class SwinTransformerBlock` (`swin_unet.py:231-304`).

- **Number of heads per stage:** `[3, 6, 12, 24]` (`exp001_baseline_swin_unet.yaml:42`), consumed per-stage at `swin_unet.py:678` (encoder) and `swin_unet.py:716` (decoder, mirrored index).
- **Window size:** `8` (config, `exp001_baseline_swin_unet.yaml:43`); the `SwinUNet.__init__` default is `7` (`swin_unet.py:633`) — **the trained model overrides this default to 8 via YAML.**
- **Shift size (shifted-window attention):** Computed automatically in `BasicLayer.__init__` — even-indexed blocks use `shift_size=0` (regular W-MSA), odd-indexed blocks use `shift_size = window_size // 2 = 4` (SW-MSA): `swin_unet.py:533`.
- **Attention mask for SW-MSA:** Generated once per `BasicLayer` via `create_attention_mask()` (`swin_unet.py:55-89`) and applied only to odd (shifted) blocks: `swin_unet.py:544-549, 561-566`.
- **Relative position bias:** Learnable table of shape `(2·window_size−1)², num_heads)` with a precomputed relative position index buffer (`swin_unet.py:164-180`), added to attention logits before softmax (`swin_unet.py:211-212`).
- **QKV projection:** Single fused `nn.Linear(dim, dim*3, bias=qkv_bias)` (`swin_unet.py:182`), `qkv_bias=True` by default (`swin_unet.py:635`).
- **Scale factor:** `head_dim ** -0.5` (`swin_unet.py:162`).

### 1.4 Patch Embedding

`class PatchEmbed`, `swin_unet.py:575-604`.

- **Patch size:** `4×4` (config `patch_size: 4`).
- **Stride:** equal to patch size (non-overlapping patches) — implemented as a single strided convolution: `nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)`, `swin_unet.py:590-592`.
- **Embedding dimension:** `96` (`embed_dim`).
- **Post-embedding normalization:** Optional `norm_layer(embed_dim)` (LayerNorm), enabled via `patch_norm=True`, `swin_unet.py:647, 656`.

### 1.5 Skip Connections

- Each encoder `BasicLayer` returns both the downsampled tensor and the pre-downsample tensor `x_skip` (`swin_unet.py:558-572`, return statement `572`).
- All 4 skip tensors are collected in `x_downsample` during the forward encoder pass (`swin_unet.py:759-762`).
- In the decoder, skip tensors are concatenated with the upsampled tensor along the channel dimension (`torch.cat([x, skip], dim=-1)`, `swin_unet.py:775`), then projected back to the target dimension via a `nn.Linear(current_dim, current_dim // 2)` ("concat_linear", `swin_unet.py:706, 776`).
- Indexing uses `x_downsample[-(i+2)]` to skip the bottleneck's own skip and align decoder stage `i` with the mirrored encoder stage (`swin_unet.py:774`).

### 1.6 Patch Merging / Patch Expanding (Custom Modification)

**Patch Merging (downsampling), `class PatchMerging`, `swin_unet.py:312-336`:**
- Standard Swin Transformer merging: gathers 2×2 neighboring patches, concatenates along channel dim (4C), applies LayerNorm, then a `Linear(4C → 2C)` reduction (`swin_unet.py:319-335`). This is the unmodified, original Swin-Transformer merging operation.

**Patch Expanding (upsampling), `class PatchExpanding`, `swin_unet.py:339-428` — CUSTOM MODIFICATION:**
This is **explicitly documented as a refactor of the standard Swin-UNet decoder** to eliminate checkerboard artifacts (`swin_unet.py:340-349`):
> "REFACTORED: Artifact-Free Patch Expansion using Pixel Shuffle + Convolution... This eliminates checkerboard artifacts caused by naive Linear + Rearrange."

Pipeline (`swin_unet.py:352-428`):
1. `Conv2d(dim → dim/2 × 4, kernel_size=1)` — dimension pre-expansion for pixel shuffle (`swin_unet.py:361`)
2. `nn.PixelShuffle(upscale_factor=2)` — sub-pixel convolution upsampling (`swin_unet.py:364`)
3. Depthwise separable convolution refinement: `Conv2d(groups=output_dim, k=3)` + pointwise `Conv2d(k=1)` (`swin_unet.py:367-377`)
4. GELU activation + LayerNorm (`swin_unet.py:380-381`)
5. **ICNR weight initialization** (`icnr_init()`, `swin_unet.py:92-114`) applied to the pre-expansion conv to further suppress checkerboard artifacts (`swin_unet.py:386-396`), following Aitken et al., "Checkerboard artifact free sub-pixel convolution" (arXiv:1707.02937), cited at `swin_unet.py:97-98`.

**Final Expanding, `class FinalPatchExpanding`, `swin_unet.py:431-500`:**
- Same pixel-shuffle + depthwise-conv strategy, cascaded twice for a total 4× upsampling back to full resolution (`swin_unet.py:445-461`, forward `489-491`).

This is a clear deviation from the original Swin-UNet paper (Cao et al. 2021), which uses `Linear` + `einops.rearrange` for patch expanding — a known source of checkerboard artifacts in transformer decoders.

### 1.7 Normalization and Activation Functions

| Location | Norm | Activation |
|---|---|---|
| Transformer blocks (`SwinTransformerBlock`) | `nn.LayerNorm` (pre-norm, ×2 per block) | `nn.GELU` (inside `Mlp`) |
| `Mlp` block (`swin_unet.py:122-144`) | — | `nn.GELU` (`swin_unet.py:134`) |
| `PatchMerging` | `nn.LayerNorm(4·dim)` (`swin_unet.py:320`) | — |
| `PatchExpanding` / `FinalPatchExpanding` | `nn.LayerNorm(output_dim)` (`swin_unet.py:381, 463`) | `nn.GELU` (`swin_unet.py:380, 449, 458`) |
| `PatchEmbed` | Optional `nn.LayerNorm(embed_dim)` (`swin_unet.py:593-596`) | — |
| Final output head | — (raw `Conv2d` output) | none (linear output; suitable for normalized [0,1] regression target) |

Weight initialization highlights:
- Final `Conv2d` head initialized with small Xavier-uniform gain (`gain=0.01`) for training stability (`swin_unet.py:738-740`).
- `WindowAttention.relative_position_bias_table` initialized with truncated normal, `std=0.02` (`swin_unet.py:187`).
- Depthwise/pointwise convs in decoder use Kaiming-normal init (`swin_unet.py:391-396`).

### 1.8 Total Parameter Count

Empirically measured by instantiating `SwinUNet(**MODEL_CFG)` with the exact training configuration (`embed_dim=96, depths=[2,2,6,2], decoder_depths=[2,2,2], num_heads=[3,6,12,24], window_size=8, img_size=256`):

```
Total parameters: 34,425,589  (~34.4 M, ~131.3 MB at fp32)
```
Confirmed via `sum(p.numel() for p in model.parameters())`, the exact call used at `Phase2_DeepLearning/src/training/train.py:198` and `Phase3_DeepLearning/final_evaluation.py:206`.

---

## 2. Discriminator Architecture (PatchGAN)

`class PatchGANDiscriminator`, `Phase3_DeepLearning/src/models/discriminator.py:11-96`.

### 2.1 Layer Structure

Config: `in_channels=2, base_channels=64, num_layers=3, use_spectral_norm=True` (from `Phase3_DeepLearning/config/config_gan.yaml:50-54`, consumed in `Phase3_DeepLearning/src/training/gan_trainer.py:225-230`).

| Layer | Op | In→Out ch | Kernel | Stride | Norm | Activation | Line |
|---|---|---|---|---|---|---|---|
| 1 | `Conv2d` | 2 → 64 | 4×4 | 2 | none | LeakyReLU(0.2) | `discriminator.py:49-52` |
| 2 | `Conv2d` (spectral norm) | 64 → 128 | 4×4 | 2 | Spectral Norm | LeakyReLU(0.2) | `discriminator.py:56-74` (`i=0`) |
| 3 | `Conv2d` (spectral norm) | 128 → 256 | 4×4 | 2 | Spectral Norm | LeakyReLU(0.2) | `i=1` |
| 4 | `Conv2d` (spectral norm) | 256 → 512 | 4×4 | 1 (last loop iter) | Spectral Norm | LeakyReLU(0.2) | `i=2`, stride override at `discriminator.py:63` |
| 5 (output) | `Conv2d` (spectral norm) | 512 → 1 | 4×4 | 1 | Spectral Norm | none (raw logits) | `discriminator.py:77-82` |

- **Conditional input:** The discriminator receives the **channel-wise concatenation** of the low-dose input and the (real or generated) full-dose image: `torch.cat([inputs, targets], dim=1)` giving `in_channels=2` (`Phase3_DeepLearning/src/training/gan_trainer.py:342-344, 359-360`). This makes it a **conditional PatchGAN** (pix2pix-style), not an unconditional discriminator — the docstring at `discriminator.py:16` ("Input: (B, 1, 256, 256)") is stale/inconsistent with the actual `in_channels=2` conditional usage; the effective input is `(B, 2, 256, 256)`.
- **No batch normalization** is used anywhere in the discriminator, by design, since spectral normalization already constrains the Lipschitz constant (`discriminator.py:19-22`, comment).

### 2.2 Receptive Field and Output Map

- Verified empirically: input `(B, 2, 256, 256)` → output `(B, 1, 30, 30)`.
- **Effective receptive field: 70×70 pixels**, matching the classical "70×70 PatchGAN" design referenced directly in the config comment: `n_layers: 3  # Standard for 70x70 PatchGAN` (`Phase3_DeepLearning/config/config_gan.yaml:53`).
- **Total discriminator parameters:** 2,763,713 (~2.76 M), computed via `sum(p.numel() for p in discriminator.parameters())`.

### 2.3 Normalization and Activation

| Component | Type |
|---|---|
| Weight normalization | Spectral Normalization (`torch.nn.utils.spectral_norm`) on all conv layers except the first (`discriminator.py:8, 69, 80`) |
| Activation | `nn.LeakyReLU(0.2, inplace=True)` after every conv except the final output layer (`discriminator.py:52, 72`) |
| Output activation | None — raw logits, consistent with LSGAN (MSE-based adversarial loss, see §3) |

### 2.4 Additional Discriminator Variant (Defined but Unused)

`class MultiScaleDiscriminator`, `discriminator.py:99-147` — a multi-scale ensemble of `PatchGANDiscriminator` instances with `AvgPool2d` downsampling between scales. **This class is defined in the codebase but is never instantiated or used by `gan_trainer.py`** — only the single-scale `PatchGANDiscriminator` is used in training (`gan_trainer.py:225-230`).

---

## 3. Loss Function

### 3.1 Stage 1 (Phase 2) — Generator-only Hybrid Loss

`class HybridLoss`, `Phase2_DeepLearning/src/training/losses.py:11-138`. Instantiated in `Phase2_DeepLearning/src/training/train.py:249-254`.

**Formula:**
```
L_stage1 = λ_base · L_Charbonnier + λ_ssim · L_SSIM + λ_freq · L_freq
```

| Term | Formula | Implementation |
|---|---|---|
| `L_Charbonnier` | `mean( sqrt((pred−target)² + ε²) )`, ε=1e-3 | `Phase2_DeepLearning/src/training/charbonnier_loss.py:29-48`; instantiated with `epsilon=1e-3` at `train.py:246-247` |
| `L_SSIM` | `1 − SSIM(pred, target)` using an 11×11 average-pooling window approximation (not Gaussian) | `losses.py:40-87` |
| `L_freq` | `L1( |FFT2(pred)|, |FFT2(target)| )` — magnitude spectrum L1 distance | `losses.py:89-108` |

**Weights** (from `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml:64-67`):
```yaml
loss:
  l1_weight: 1.0     # λ_base (applied to Charbonnier, despite the "l1" name)
  ssim_weight: 1.0   # λ_ssim
  freq_weight: 0.1   # λ_freq
```
Weighted sum computed at `losses.py:129-131`.

> Note: the config key is named `l1_weight`, but the actual base loss passed in is `CharbonnierLoss`, not plain L1 (`train.py:246-250`). This naming is a minor inconsistency in the codebase — worth flagging in the thesis methodology section for clarity.

### 3.2 Stage 2 (Phase 3) — GAN Generator and Discriminator Losses

Implemented in `train_epoch()`, `Phase3_DeepLearning/src/training/gan_trainer.py:306-414`.

**Generator loss:**
```
L_G = λ_adv · L_adv(D(x, G(x)), 1) + λ_pixel · L1(G(x), y) + λ_perceptual · L_VGG(G(x), y)
```
| Term | Formula | Line |
|---|---|---|
| `L_adv` | MSE between discriminator score on fake pair and a real-label tensor of ones (LSGAN formulation) | `gan_trainer.py:273 (nn.MSELoss)`, applied at `377-378` |
| `L1 pixel` | `mean(|G(x) − y|)` (plain L1, not Charbonnier, at this stage) | `gan_trainer.py:380` |
| `L_VGG` (perceptual) | Mean L1 distance between VGG19 features at layers `relu3_3, relu4_3, relu5_3` (averaged over 3 layers) | `Phase3_DeepLearning/src/models/perceptual_loss.py:148-184`; layers set at `gan_trainer.py:270` |

**Weights** (`Phase3_DeepLearning/config/config_gan.yaml:75-78`):
```yaml
loss_weights:
  pixel_weight: 10.0       # λ_pixel
  perceptual_weight: 1.0   # λ_perceptual
  adv_weight: 0.1          # λ_adv
```
Weighted sum computed at `gan_trainer.py:383-387`. Generator gradients are clipped to `max_norm=1.0` before the optimizer step (`gan_trainer.py:390`).

**Discriminator loss (separate, standard LSGAN):**
```
L_D = 0.5 · [ L_adv(D(x,y), 1) + L_adv(D(x, G(x).detach()), 0) ]
```
- `loss_real = adversarial_loss(pred_real, real_labels)` (`gan_trainer.py:365`)
- `loss_fake = adversarial_loss(pred_fake, fake_labels)` (`gan_trainer.py:366`)
- `loss_D = (loss_real + loss_fake) * 0.5` (`gan_trainer.py:368`)
- Real/fake label tensors match the discriminator's actual spatial output shape (`B, 1, 30, 30`), determined dynamically via a dummy forward pass rather than hardcoded (`gan_trainer.py:342-352`).
- The generator is **frozen** (`torch.no_grad()`) while producing fake images for the discriminator update (`gan_trainer.py:356-357`), and the fake tensor is `.detach()`-ed before being fed to D (`gan_trainer.py:360`) — standard non-saturating GAN training order (D step, then G step, per iteration).

### 3.3 Perceptual Loss Details

`class VGGPerceptualLoss`, `Phase3_DeepLearning/src/models/perceptual_loss.py:12-184`.
- Backbone: `torchvision.models.vgg19(weights="IMAGENET1K_V1").features`, frozen (`.eval()`, `requires_grad=False`) (`perceptual_loss.py:48-52`).
- Feature layers used: `relu3_3` (idx 15), `relu4_3` (idx 24), `relu5_3` (idx 33) (`perceptual_loss.py:38-40, 62-64, 68-72`).
- Grayscale-to-RGB adaptation: single-channel PET slices are channel-replicated ×3 (`x.repeat(1,3,1,1)`, `perceptual_loss.py:120`) then normalized with ImageNet mean/std (`perceptual_loss.py:86-91, 107`).
- Loss = mean of per-layer L1 feature distances, averaged across the 3 layers (`perceptual_loss.py:170-182`).

---

## 4. Training Protocol

### 4.1 Stage 1 (Phase 2) — Generator Pretraining

| Hyperparameter | Value | Source |
|---|---|---|
| Optimizer | `AdamW` | `train.py:217-222` |
| Learning rate | `1e-4` | `exp001_baseline_swin_unet.yaml:55` |
| Weight decay | `0.01` | `exp001_baseline_swin_unet.yaml:56` |
| Betas | `(0.9, 0.999)` | `exp001_baseline_swin_unet.yaml:57` |
| Scheduler | `CosineAnnealingWarmRestarts` | `train.py:224-229` |
| Scheduler `T_0` | `10` | `exp001_baseline_swin_unet.yaml:60` |
| Scheduler `T_mult` | `2` | `exp001_baseline_swin_unet.yaml:61` |
| Scheduler `eta_min` | `1e-6` | `exp001_baseline_swin_unet.yaml:62` |
| Batch size | `24` | `exp001_baseline_swin_unet.yaml:21` |
| Epochs (max) | `100` | `exp001_baseline_swin_unet.yaml:52` |
| Gradient clipping | `clip_grad_norm_(max_norm=1.0)` | `train.py:365` |
| Random seed | `42` | `exp001_baseline_swin_unet.yaml:7` |
| Best-epoch selection | Lowest `val_loss` (not PSNR) | `train.py:534-536` |
| Convergence / early stopping | **Not found in codebase** — training always runs the full configured `epochs`, no patience-based early stopping | — |
| Mixed precision (AMP) | **Not found in codebase** — no `torch.cuda.amp`, `autocast`, or `GradScaler` usage anywhere in `Phase2_DeepLearning` or `Phase3_DeepLearning` | — |
| Hardware configuration | Only `torch.cuda.is_available()` device selection logged (`train.py:79-89`); no explicit GPU model/count is hardcoded or logged beyond `torch.cuda.get_device_name()` printout | `train.py:81` |
| Checkpointing | Saves `latest.pth` every epoch + `best.pth` when `val_loss` improves | `train.py:448-473` |

Actual best checkpoint achieved: **epoch 72/100** (from training log, `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/logs/training_log.csv`).

### 4.2 Stage 2 (Phase 3) — GAN Fine-tuning

| Hyperparameter | Value | Source |
|---|---|---|
| Generator optimizer | `Adam` | `gan_trainer.py:248-252` |
| Generator LR | `2e-5` | `config_gan.yaml:64` |
| Generator betas | `(0.5, 0.999)` | `config_gan.yaml:65` |
| Generator weight decay | `1e-4` (config value; **not actually passed to `Adam`** — see note below) | `config_gan.yaml:66` |
| Discriminator optimizer | `Adam` | `gan_trainer.py:254-258` |
| Discriminator LR | `2e-5` | `config_gan.yaml:70` |
| Discriminator betas | `(0.5, 0.999)` | `config_gan.yaml:71` |
| Scheduler | **Not found in codebase** — fixed learning rates throughout GAN fine-tuning, no scheduler instantiated in `gan_trainer.py` | — |
| Batch size | `12` | `config_gan.yaml:25` |
| Epochs (max) | `50` | `config_gan.yaml:60` |
| Gradient clipping (G only) | `clip_grad_norm_(max_norm=1.0)` | `gan_trainer.py:390` |
| Initialization | Generator initialized from the Stage-1 checkpoint (`best.pth`), loaded with `strict=True` fallback to `strict=False` | `gan_trainer.py:181-205` |
| Best-epoch selection | Highest `val_psnr` | `gan_trainer.py:551-553` |
| Convergence / early stopping | **Not found in codebase** | — |
| Mixed precision (AMP) | **Not found in codebase** | — |

> **Note on optimizer weight decay:** `config_gan.yaml:66,72` define `weight_decay: 0.0001` for both G and D optimizers, but `_setup_optimizers()` (`gan_trainer.py:248-258`) does not read or pass this key to `torch.optim.Adam(...)`, meaning it is **silently ignored** — the actual weight decay applied is `Adam`'s default of `0`. This is a discrepancy between the intended configuration and the executed training.

Actual best checkpoint achieved: **epoch 15/50** (from `Phase3_DeepLearning/experiments/exp002_gan_refinement/logs/gan_training_log.csv`).

---

## 5. Data Preprocessing

### 5.1 Input/Output Data Handling — 2D Slice Extraction from 3D Volumes

`class PETDataset`, `Phase2_DeepLearning/src/data/dataset.py:16-291` (byte-identical copy in Phase 3).

- Source format: NIfTI (`.nii`/`.nii.gz`) 3D volumes, loaded with `nibabel` (`dataset.py:8, 126`).
- **Center-slice extraction:** for a 3D volume, only the middle axial slice is used (`center_slice = data.shape[2] // 2`), i.e., the model trains on **2D slices, not 3D volumes** (`dataset.py:115-141`).
- Slices are resized to `256×256` via bilinear interpolation with antialiasing (`dataset.py:180-204`, `TF.resize(..., interpolation=BILINEAR, antialias=True)`).

### 5.2 Normalization

- Default method: `"minmax"` with **percentile clipping** at `(1.0, 99.0)` percentiles before rescaling to `[0, 1]` (`dataset.py:143-164`, defaults set at instantiation calls e.g. `train.py:139-140`, `gan_trainer.py:127-128`).
- Alternative `"zscore"` method also implemented (mean/std normalize, clip to `[-3,3]`, rescale to `[0,1]`) but **not used** in any active config — both trainers hardcode `normalize_method="minmax"` (`dataset.py:166-178`; usage sites confirm `minmax` only).

### 5.3 Augmentation Pipeline (Training Split Only)

`dataset.py:206-248`, gated by `mode == "train"` (`dataset.py:58-60`).

| Step | Detail | Line |
|---|---|---|
| Horizontal flip | `TF.hflip`, probability = `flip_prob` (config `random_flip`) | `dataset.py:220-223` |
| Vertical flip | `TF.vflip`, **independently** rolled at the same `flip_prob` (i.e., both flips can apply to the same sample) | `dataset.py:225-228` |
| Rotation | 50% fixed chance to rotate (hardcoded, not config-driven) by a continuous random angle sampled uniformly in `[−max_rotation, +max_rotation]` | `dataset.py:230-247` |

Config values used in the actual training run (`exp001_baseline_swin_unet.yaml:26-29`):
```yaml
augmentation:
  enabled: true
  random_flip: 0.5
  random_rotation: 90       # ± 90° continuous range
```
Both input and target are transformed identically (same random flip/rotation applied to both) to preserve pixel correspondence (`dataset.py:206-248`).

### 5.4 Low-Dose / Low-Count Data Generation

`class Stage06_NoiseSimulation`, `Phase1_Preprocessing/modules/stage06_noise_simulation.py:42-448`.

**Method: Poisson noise simulation** (not subsampling or Gaussian noise), modeling PET's physical photon-counting statistics:

```
1. C          = I_clean × SCALE_FACTOR                (scale to "photon counts", SCALE_FACTOR=1000.0)
2. C_low_dose = C / DRF                                (simulate reduced photon count)
3. C_noisy    ~ Poisson(C_low_dose)                    (quantum noise sampling, per-voxel)
4. I_noisy    = (C_noisy × DRF) / SCALE_FACTOR          (rescale back to [0,1], then clipped)
```
Implementation: `stage06_noise_simulation.py:121-172` (`add_poisson_noise`).

- **Dose Reduction Factors (DRF) simulated:** `[2, 10, 20]` corresponding to 50%, 10%, and 5% of full dose (`stage06_noise_simulation.py:63, 100`).
- **DRF used for the actual SwinPix training/test data:** `DRF=20` (5% remaining dose — the most extreme/challenging setting), confirmed by the dataset CSV paths (`.../stage06_simulated_noise/DRF20/...`) referenced in `stage07_data_splitting.py:43`.
- Poisson sampling applied only to non-zero (brain) voxels via a mask (`stage06_noise_simulation.py:155-161`).
- Reproducibility: fixed `random_seed=42` (`stage06_noise_simulation.py:64, 84`).

### 5.5 Train/Val/Test Split

`class Stage07_DataSplitting`, `Phase1_Preprocessing/modules/stage07_data_splitting.py:34-80`.

- **Subject-wise splitting** (not slice-wise) using `sklearn.model_selection.GroupShuffleSplit` to prevent data leakage — all scans belonging to one subject stay in the same split (`stage07_data_splitting.py:22, 36`).
- Split ratios: **80% train / 10% val / 10% test** (`stage07_data_splitting.py:44-46`).
- Random seed: `42` (`stage07_data_splitting.py:47`).
- Resulting test set: 19 unique subjects, 126 slices (verified from `test_split.csv`).

---

## 6. Evaluation Metrics

### 6.1 Metrics Used

| Metric | Definition | Library / Implementation | Location |
|---|---|---|---|
| PSNR | Peak Signal-to-Noise Ratio, `data_range=1.0` | `skimage.metrics.peak_signal_noise_ratio` | `Phase3_DeepLearning/final_evaluation.py:19, 253`; `Phase2_DeepLearning/src/training/metrics.py:7, 41` |
| SSIM | Structural Similarity Index, `data_range=1.0` | `skimage.metrics.structural_similarity` | `final_evaluation.py:18, 256`; `metrics.py:7, 79` |
| RMSE | `sqrt(mean((pred-target)²))` | Manual NumPy | `final_evaluation.py:259` |
| MAE | `mean(|pred-target|)` | Manual NumPy | `final_evaluation.py:262` |

A **second, faster PSNR/SSIM implementation** (custom, non-skimage, used only for cheap per-batch validation during training, not final reported test metrics) exists in both trainers:
- `PETTrainer.calculate_psnr` / `calculate_ssim`, `Phase2_DeepLearning/src/training/train.py:263-320`
- `GANTrainer.calculate_psnr` / `calculate_ssim`, `Phase3_DeepLearning/src/training/gan_trainer.py:280-304`

These use a simplified **global-statistics SSIM** (single mean/variance over the whole image, not the standard windowed/Gaussian SSIM) — this is a **coarser approximation**, appropriate only for fast epoch-level monitoring, not final reported metrics (`gan_trainer.py:289-301`). The final, thesis-reported metrics use the standard windowed `skimage` SSIM (`final_evaluation.py`).

### 6.2 Data Range Convention

All final metrics are computed with `data_range=1.0`, consistent with the `[0,1]` min-max normalization applied during preprocessing (`final_evaluation.py:249-256`).

---

## 7. Custom Modifications Summary (vs. Standard Swin-UNet / PatchGAN)

| # | Modification | Rationale (from code comments) | Citation |
|---|---|---|---|
| 1 | Patch Expanding replaced with PixelShuffle + depthwise-separable conv + ICNR init (instead of standard `Linear` + `rearrange`) | Eliminates checkerboard artifacts | `swin_unet.py:339-428, 92-114` |
| 2 | Final 4× upsampling cascaded as two 2× PixelShuffle stages | Same artifact-free rationale | `swin_unet.py:431-500` |
| 3 | Conditional PatchGAN (concatenated low-dose + target/prediction, 2-channel input) instead of unconditional single-image discriminator | Pix2pix-style conditioning for paired image-to-image translation | `gan_trainer.py:342-360`, `config_gan.yaml:51` |
| 4 | Spectral normalization on discriminator instead of batch/instance norm | Lipschitz constraint / GAN training stability | `discriminator.py:19-22, 68-80` |
| 5 | LSGAN (MSE) adversarial loss instead of vanilla BCE GAN loss | Not explicitly justified in comments, but implemented via `nn.MSELoss` | `gan_trainer.py:273` |
| 6 | Three-term hybrid loss (Charbonnier + SSIM + frequency/FFT) for Stage-1 pretraining, rather than plain L1/L2 | Captures pixel, structural, and spectral fidelity jointly | `losses.py:11-138` |
| 7 | Two-stage curriculum: generator pretraining (Stage 1) then adversarial fine-tuning initialized from Stage-1 weights (Stage 2) | Stabilizes GAN training by starting from a strong pixel-accurate generator | `gan_trainer.py:160-217` |
| 8 | `MultiScaleDiscriminator` class implemented but unused in actual training | Present as an extension point, not activated | `discriminator.py:99-147` |

### 7.1 Discrepancies Found (flagged for thesis accuracy / methods-section caveats)

| # | Discrepancy | Detail |
|---|---|---|
| 1 | `window_size` mismatch between training and one evaluation script | Training config uses `window_size=8` (`exp001_baseline_swin_unet.yaml:43`, `config_gan.yaml:43`); `Phase3_DeepLearning/final_evaluation.py:192` hardcodes `window_size=7`. Since `window_size` changes the shape of `relative_position_bias_table`, this would cause a shape mismatch if that script's `SmartCheckpointLoader` did not fall back to non-strict loading (`final_evaluation.py:121-142`). Confirm which evaluation script/output was actually used for final reported numbers. |
| 2 | GAN optimizer `weight_decay` configured but not applied | `config_gan.yaml:66,72` specify `weight_decay: 0.0001` for both G and D, but `gan_trainer.py:248-258` never reads this key — actual weight decay used is `Adam`'s default (`0`). |
| 3 | Loss config key naming | `l1_weight` in `exp001_baseline_swin_unet.yaml:65` actually scales a `CharbonnierLoss`, not a plain L1 loss (`train.py:246-254`). |
| 4 | Stage-1 vs Stage-2 pixel loss term differs | Stage 1 uses Charbonnier (`train.py:247`); Stage 2 uses plain `torch.mean(torch.abs(...))` L1 (`gan_trainer.py:380`) — not the same reconstruction loss formula across stages. |

---

## 8. Summary Table — All Key Hyperparameters and Structural Settings

| Category | Parameter | Value | Source |
|---|---|---|---|
| **Generator** | Architecture | Swin-UNet (encoder-decoder, transformer-only) | `swin_unet.py:612-794` |
| | Image size | 256 × 256 | `exp001_baseline_swin_unet.yaml:35` |
| | Patch size / stride | 4 / 4 | `swin_unet.py:590-592` |
| | Input / output channels | 1 / 1 (grayscale PET) | `exp001_baseline_swin_unet.yaml:37-38` |
| | Embedding dim | 96 | `exp001_baseline_swin_unet.yaml:39` |
| | Encoder depths | [2, 2, 6, 2] | `exp001_baseline_swin_unet.yaml:40` |
| | Decoder depths | [2, 2, 2] | `exp001_baseline_swin_unet.yaml:41` |
| | Attention heads per stage | [3, 6, 12, 24] | `exp001_baseline_swin_unet.yaml:42` |
| | Window size | 8 | `exp001_baseline_swin_unet.yaml:43` |
| | Shift size | window_size // 2 = 4 (odd blocks only) | `swin_unet.py:533` |
| | MLP ratio | 4.0 | `exp001_baseline_swin_unet.yaml:44` |
| | Dropout / Attn dropout | 0.0 / 0.0 | `exp001_baseline_swin_unet.yaml:45-46` |
| | Total parameters | 34,425,589 (~34.4M) | measured |
| **Discriminator** | Architecture | PatchGAN, conditional (2-ch input) | `discriminator.py:11-96` |
| | Base channels | 64 | `config_gan.yaml:52` |
| | Num downsampling layers | 3 | `config_gan.yaml:53` |
| | Normalization | Spectral norm | `config_gan.yaml:54` |
| | Receptive field | 70×70 | derived |
| | Output map | (B, 1, 30, 30) | measured |
| | Total parameters | 2,763,713 (~2.76M) | measured |
| **Loss (Stage 1)** | Charbonnier weight (λ_base) | 1.0 | `exp001_baseline_swin_unet.yaml:65` |
| | SSIM weight (λ_ssim) | 1.0 | `exp001_baseline_swin_unet.yaml:66` |
| | Frequency weight (λ_freq) | 0.1 | `exp001_baseline_swin_unet.yaml:67` |
| | Charbonnier epsilon | 1e-3 | `train.py:246` |
| **Loss (Stage 2)** | Pixel (L1) weight (λ_pixel) | 10.0 | `config_gan.yaml:76` |
| | Perceptual (VGG) weight | 1.0 | `config_gan.yaml:77` |
| | Adversarial weight (λ_adv) | 0.1 | `config_gan.yaml:78` |
| | Perceptual VGG layers | relu3_3, relu4_3, relu5_3 | `gan_trainer.py:270` |
| | Adversarial loss type | LSGAN (MSE) | `gan_trainer.py:273` |
| **Training (Stage 1)** | Optimizer | AdamW | `train.py:217` |
| | LR / weight decay | 1e-4 / 0.01 | `exp001_baseline_swin_unet.yaml:55-56` |
| | Betas | (0.9, 0.999) | `exp001_baseline_swin_unet.yaml:57` |
| | Scheduler | CosineAnnealingWarmRestarts (T_0=10, T_mult=2, eta_min=1e-6) | `exp001_baseline_swin_unet.yaml:59-62` |
| | Batch size / Epochs | 24 / 100 (best @ epoch 72) | `exp001_baseline_swin_unet.yaml:21,52` |
| | Grad clipping | max_norm = 1.0 | `train.py:365` |
| **Training (Stage 2)** | Optimizer (G, D) | Adam / Adam | `gan_trainer.py:248-258` |
| | LR (G, D) | 2e-5 / 2e-5 | `config_gan.yaml:64,70` |
| | Betas (G, D) | (0.5, 0.999) / (0.5, 0.999) | `config_gan.yaml:65,71` |
| | Scheduler | None (fixed LR) | not found |
| | Batch size / Epochs | 12 / 50 (best @ epoch 15) | `config_gan.yaml:25,60` |
| | Grad clipping (G) | max_norm = 1.0 | `gan_trainer.py:390` |
| **Data** | Slice extraction | Center axial slice from 3D NIfTI | `dataset.py:115-141` |
| | Resize | 256×256, bilinear + antialias | `dataset.py:180-204` |
| | Normalization | Min-max, 1st–99th percentile clip → [0,1] | `dataset.py:143-164` |
| | Augmentation | H-flip & V-flip (p=0.5 each), rotation ±90° (50% chance) | `dataset.py:206-248` |
| | Noise model | Poisson, DRF=20 (5% dose), scale_factor=1000 | `stage06_noise_simulation.py:62-172` |
| | Split | Subject-wise GroupShuffleSplit, 80/10/10, seed=42 | `stage07_data_splitting.py:34-80` |
| **Evaluation** | Metrics | PSNR, SSIM (skimage, data_range=1.0), RMSE, MAE (NumPy) | `final_evaluation.py:18-19, 249-269` |
| | Library | scikit-image `metrics` module | `final_evaluation.py:18-19` |

---

*This report was generated by direct static analysis of the source code and YAML configuration files in this repository. No values were estimated or assumed without a corresponding code citation; items not found are explicitly marked "Not found in codebase."*
