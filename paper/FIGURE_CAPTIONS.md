# BACAG Paper Figures — Captions and Placement

These captions correspond to editable Mermaid sources in the repository. Render the Mermaid files to vector PDF/SVG for submission only after the figure blocks have been reconciled with the final executable implementation. Use solid borders for verified implemented blocks and dashed borders or an explicit legend for proposed/unimplemented blocks.

## Figure 1. End-to-end BACAG architecture

**Source:** figures/bacag_architecture.mmd

**Caption:** Overview of BACAG's disentangled conditioning and compositional generation pipeline. A set of product-disjoint brand references is encoded into a permutation-invariant brand representation, while the exact query product, approved logo, structured copy, and scene brief remain separate inputs. A semantic planner predicts region geometry and relationships. Its spatial controls guide background generation, after which the supplied product/logo assets and exact text are composed deterministically. A constraint validator checks copy integrity, overlap, clipping, and asset provenance before export. The diagram describes the target method; blocks not implemented in the evaluated system must be visually marked as proposed.

**Placement:** End of the Method Overview subsection, before detailed module descriptions.

## Figure 2. Dataset construction and leakage-safe evaluation

**Source:** figures/bacag_data_and_evaluation.mmd

**Caption:** Evidence-first dataset and evaluation protocol. Source rights, provenance, checksums, brand/product identities, and semantic annotations are reviewed before the dataset version and split hashes are frozen. Target partitions have isolated support pools, preventing validation/test references from entering training. Baselines and BACAG are evaluated on identical held-out queries, followed by cluster-aware uncertainty estimation and artifact archiving.

**Placement:** Dataset and Experimental Protocol section.

## Figure 3. Interactive prototype workflow

**Source:** figures/bacag_prototype_flow.mmd

**Caption:** User workflow of the proposed BACAG creative workspace, from campaign setup and reference/asset selection through structured copy, semantic layout editing, controlled background generation, deterministic composition, validation, and provenance-preserving export.

**Placement:** System/Prototype subsection or supplementary material.

## Recommended visual conventions

- Use the same semantic class names and colors across all figures: product, logo, headline, body copy, price, CTA, background.
- Distinguish data assets, learned modules, deterministic operations, and evaluation-only components.
- Add a small legend identifying current implementation, proposed extension, and evaluation-only diagnostic.
- Do not show numerical performance, benchmark winners, or accuracy badges in methodology diagrams.
- Keep the main architecture readable at single-column width; use the dataset/evaluation and prototype diagrams as full-width figures or supplementary figures if necessary.

## Figure release checklist

- [ ] Render from the committed Mermaid source; archive renderer/version.
- [ ] Check labels at final PDF print size.
- [ ] Verify every arrow corresponds to a real data dependency.
- [ ] Verify training and inference pathways are distinguished.
- [ ] Mark target-only supervision and oracle conditions.
- [ ] Mark every not-yet-implemented block as proposed.
- [ ] Ensure no figure implies measured results that are not in the evidence ledger.
