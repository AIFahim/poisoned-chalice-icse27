# Solution paper - draft 4 (2026-11-28)

Second-stage submission version. Due December 3, 2026 (AoE) via the HotCRP form
(https://icse2027-competitions.hotcrp.com/).

- `main.tex` + `fig_pipeline.tex` + `refs.bib`: build with `tectonic main.tex` -> `main.pdf` (4 pages, all fonts embedded).
- Organiser format: `\documentclass[10pt,conference]{IEEEtran}` (no compsoc/compsocconf), 24pt title / 10pt text
  (class defaults), <= 4 pages INCLUDING references, not blind.

## Changes vs draft 3 (`../paper/`)
- Section layout follows `.orca/drops/main.pdf`: Introduction -> Background and Related Work (task & metric,
  likelihood attacks, supervised attacks) -> Approach -> Evolution of the Solution (Table I) -> Results ->
  Discussion (lessons; rule compliance) -> Threats to Validity (internal, construct, external) -> Conclusion,
  Data availability.
- 2026-11-28 (later): Team/Communication section removed at the team's request; dedicated Threats to Validity
  section added (shortcut analysis moved there from Results).
- 2026-11-28 (later): Fig. 1 moved to page 2 (defined before the Introduction so the full-width float lands at
  the top of page 2); "Approach" renamed "Methodology"; AI disclosure removed; dates column removed from Table I.
- New Table I (phase-by-phase evolution, inflated scores marked) and a "What did not work" paragraph, as the call asks
  for "the evolution of the solution towards the final version".
- The large design-choice table of draft 3 is folded into prose to make room; every number is unchanged and comes
  from `../experiments.md` / `final_notebook_alt_docs/SCORES.md`.
- Content describes what `final_package/` actually runs (target LoRA rank 128, 512 tokens, half depth, 3 epochs,
  restart guard; 5 shipped reference judges; per-language rank average). The drop PDF's pipeline (256 tokens,
  CodeLlama-34B loss difference, three adapter runs + SERSEM-style probe) does NOT match the package and was not used.
- Added references: Shokri (MIA), StarCoder2, Code Llama, Qwen2.5-Coder, DeepSeek-Coder, competition page.
- Whitespace-normalisation claim of draft 3 removed: on raw scores it was slightly better (0.622 vs 0.615), so it is
  within seed noise, not a loss.

## Still needed from the team (red TODO marks)
1. Affiliations (UCD / Lero guessed for the first author - confirm), Samia's affiliation and email.
2. (Team section removed by request. Note the organisers' call asks papers to include team composition,
   communication and responsibilities.)
3. Data availability URL (only once the package can be made public; competition still running).
5. If Stage-2 results arrive before camera-ready, add them to Results.
