# BACAG Interactive Prototype — Product Specification

## Product goal

Build a usable advertisement-creation workspace demonstrating the complete BACAG research task: multi-reference brand conditioning, exact product preservation, semantic layout control, exact-copy composition, validation, and reproducible export. This is not a static gallery or a demo with hard-coded sample results.

## Main screens

### 1. Campaign workspace
- Create/open campaign; set campaign name, target audience, objective, output format, aspect ratio, and language.
- Save all fields to an editable project manifest.
- Show dataset/model version and generation provenance in research mode.

### 2. Brand kit
- Upload/select 1, 3, or 5 brand references.
- Display thumbnails, source IDs, verified brand ID, product IDs, and duplicate warnings.
- Enforce distinct products for brand-style support; the separate product asset is not counted as a brand shot.
- Mark unverified brand identity or rights clearly.

### 3. Product and logo assets
- Upload exact product image; optionally provide a transparent cutout or create a reviewed segmentation.
- Show crop preview and checksum.
- Upload optional approved logo file and preserve exact asset bytes.
- Never infer an official logo from a brand name or generate a trademark-like substitute.

### 4. Creative brief and copy
- Separate fields for scene/background prompt, headline, body, price, CTA, tone, audience, and required claims.
- Exact copy fields remain immutable generation inputs until the user edits them.
- Show text length and line-fit warnings before generation.
- Store prompt provenance; do not derive evaluation prompts from held-out target images.

### 5. Layout editor
- Canvas with editable product, logo, headline, body, price, CTA, and background regions.
- Drag/resize, align, layer order, safe margins, minimum font size, and overlap warnings.
- Show planner confidence separately from user overrides.
- Record both raw predicted layout and edited layout.

### 6. Generation studio
- Generate multiple background variants using reproducible seeds.
- Show brand references, product asset, layout map, sampler, model revision, steps, guidance, resolution, and compute.
- Provide regenerate-background and preserve-product actions separately.
- Keep exact typography/logo compositing as a separate deterministic stage.

### 7. Validation and comparison
- Exact-copy check: character-by-character comparison against supplied strings.
- Logo/product asset integrity check.
- Clipping, safe-margin, contrast, overlap, and region occupancy checks.
- Product retrieval and brand-reference similarity shown as diagnostic proxies, never proof.
- Side-by-side baseline/full BACAG variants with identical inputs.
- Mark every metric as measured, heuristic, or unavailable.

### 8. Export and provenance
- Export PNG/PDF; save editable JSON project.
- Include model/checkpoint, code commit, seed, reference IDs/hashes, prompt, copy, layout, and export checksum.
- Keep version history and user approval state.
- Do not claim legal, trademark, or advertising-policy compliance.

## Prototype acceptance criteria

1. A user can complete a campaign from assets and brief to exported creative without editing source code.
2. Brand references and product identity are separate UI channels.
3. The user can inspect and edit semantic layout before rendering.
4. Exact copy survives generation unchanged in the deterministic compositor path.
5. The validator catches clipping, overflow, and region overlap on a test suite.
6. Every generation is reproducible from the saved project manifest and seed within documented hardware tolerances.
7. Baseline and full-system comparisons use identical query inputs and settings.
8. Missing/unverified assets are clearly marked; no fabricated metric or result is shown.

## Suggested implementation sequence

- Backend: Python API for project manifests, data validation, planner inference, background renderer, compositor, and evaluation.
- Frontend: browser-based campaign wizard, canvas layout editor, generation gallery, comparison panel, and export.
- Storage: local/object-store project assets with checksum manifests; never commit raw third-party images.
- Research mode: expose raw predictions, model revisions, metric definitions, and run IDs.
- Demo mode: use only licensed/owned sample assets and label illustrative outputs as demo outputs until confirmatory evaluation exists.

## Runnable engineering slice

The repository now includes a deterministic, command-line campaign composition workflow:
- `configs/example_campaign.json` is the editable campaign manifest.
- `scripts/run_compositor.py` loads local assets, applies the normalized layout, places the supplied product/logo assets, renders exact supplied copy, and writes a PNG plus a JSON provenance/validation report.
- `--strict` fails the command when layout, missing-region, or text-overflow warnings remain.
- `scripts/evaluate_creatives.py` converts frozen OCR and brand/product retrieval outputs into a long-form, per-query metric table that can be passed to the paired statistical comparison script.

This is a working deterministic composition and evaluation slice, not yet the full browser-based campaign editor or the diffusion-conditioned renderer. Those remain explicit integration milestones; no model-generation performance is implied by the CLI passing tests.


## Local browser implementation

A runnable local studio is available through `python -m bacag.local_app --root . --host 127.0.0.1 --port 8765`. It accepts relative paths to local background/product/logo/font assets, editable JSON layout regions and copy fields, returns a browser preview, and saves a composition report with validation warnings and SHA-256 provenance. It rejects asset paths outside the configured root. The studio is deliberately loopback-only by default.

Implemented now: local browser composition UI, deterministic asset/text composition, path sandboxing, safe-margin/overlap/text-fit checks, report hashes, and CLI evaluation of OCR/retrieval outputs.

Still required for the complete product: upload/asset-library management, interactive drag/resize canvas, campaign persistence/versioning, background diffusion inference, learned brand/product encoders, trained layout-planner inference integration, cutout creation/harmonization, PDF export, authentication/multi-user storage, and end-to-end GPU-backed generation tests.
