# NeoForge compatibility update (v25.3.0-neoforge.3)

Based on the tested v0.12 preview; no changes to Forge core.

- Reuse supported text conditioning with bounded CPU cache and optional prompt prewarm; bypass unsupported configurations and active LoRA/reference states as appropriate.
- Scope temporary reference state and restore it after each inner pass.
- Allow independent checkpoint, VAE and text encoder selection through Forge's native loader; restore the main model selection, including its loaded state. Read the actual target model's Shift before sampling.
- Search checkpoints by relative folder path without discarding the current selection.
- Optional **Color matching (mask boundary)** locally adjusts colors before blending; disabled by default. Different model families may need lower denoise to reduce visible transitions.
- Remap subsequent full-image masks to the current canvas when the preceding pass changes its dimensions. Preserve the user's resolution, mask blur, denoise and crop setting.
- Keep useful wall-clock timings, with detailed diagnostic logging off by default. Enable **Detailed diagnostic logging** in Settings > ADetailer if troubleshooting. The new setting intentionally does not inherit the previous preview's verbose setting.

## Verification

109 CPU regression tests passed in the preparation environment. User GPU tests on Forge Neo 2.34 / RTX 4070 confirmed successful two-face passes in txt2img and img2img with Inpaint only masked disabled, and separate-model inpainting with color matching. The final logging-only changes were CPU-tested, not independently tested on GPU. Cross-architecture color matching is approximate, not a guarantee of invisible transitions.

Known interaction: an external extension that automatically saves per-model parameters (Forge Model Save Preset) may treat temporary checkpoint changes as normal model switches. Disable its automatic saving when testing separate checkpoints; this release does not change that extension.
