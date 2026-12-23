# Radiance Omni Bundled Offline Knowledge Base — Provenance & License Manifest

> **OMNI-ONLY — DO NOT UPSTREAM** (`Omni-Only: true (do not upstream)`)

This manifest documents the license hygiene audit and SPDX provenance of the
offline `<kb>` knowledge base and `.skillpack` bundle shipped in
`data/coproc_kb/omni_kb_bundle.tar.gz` and installed automatically to
`${CMAKE_INSTALL_DATADIR}/radiance/{coproc_kb,skillpacks}`.

## Bundle Summary

- **Archive:** `data/coproc_kb/omni_kb_bundle.tar.gz` (10.50 MiB compressed; 52.15 MiB uncompressed)
- **Archive SHA-256:** `70fef91da456eae5576eb8230a8ce29bedf7d7a3b7d44cb0db40d430330c8b65`
- **Knowledge Base Document Packs:** **85** JSONL packs (`en/`: 83, `de/`: 1, `es/`: 1) totaling **38,406 documents**
- **Cross-Pack & Intra-Pack Link Overlays:** **60** `.links.jsonl` files totaling **84,814 deduplicated typed edges** (`85,006` raw overlay lines across `en/crosspack.links.jsonl`, `en/global_crosspack_v2.links.jsonl`, `es/crosspack.links.jsonl`, `crosslang.links.jsonl`, and 56 per-pack link overlays)
- **Portable Skillpacks:** **87** `.skillpack` directories (`manifest.json`, `primer.md`, `examples/`, `symbols.sig`, plus per-pack `NOTICE` files for primary-source packs)

## License Hygiene Audit Result

All 85 document packs (38,406 documents) and 87 skillpack directories were audited
programmatically prior to bundling:

- **GPL / AGPL / GFDL:** **0 packs, 0 records.**
- **Linux `man-pages`:** **0 packs, 0 records.** (System/syscall interface entries in `en/p4a_git_linux_bpy_facts_primary.jsonl` are strictly facts-only interface tables — syscall numbers, `errno` constants, struct/enum names — with zero copied GPL prose.)
- **CC-BY-NC / CC-BY-ND (NonCommercial / NoDerivatives):** **0 packs, 0 records.**
- **Dual-licensed upstream docs elected under permissive terms:**
  - `en/p3b_embedded_robotics_rt_primary.jsonl`: KiCad documentation is dual-licensed `(GPL-3.0-or-later OR CC-BY-3.0)` and is distributed strictly under **`CC-BY-3.0`**.
  - `en/openstax_*.jsonl`, `es/openstax_es.jsonl`, `en/p3a_openstax_science_expansion.jsonl`, `en/p5b_openstax_astronomy_earth_eng_primary.jsonl`: extracted exclusively from pinned pre-relicense irrevocable **`CC-BY-4.0`** OpenStax commits.
- **Weak-copyleft API metadata (explicitly disclosed; NOT GPL):**
  - `en/p0_python_backend_api.jsonl` contains 144 Python API reference records from `psycopg@3.3.10` (**`LGPL-3.0`**) and 83 records from `hypothesis@6.177.1` (**`MPL-2.0`**). Both are weak-copyleft licenses compatible with aggregation alongside Apache-2.0 software; their source package version and SPDX identifier are preserved on every record.
- **Share-alike reference packs (`CC-BY-SA-4.0` / `CC-BY-SA-2.5`):**
  - Packs citing Wikipedia, OWASP, `cp-algorithms`, Blender Manual (`CC-BY-SA-4.0`), or MDN (`CC-BY-SA-2.5`) preserve pack-level attribution in their corresponding `skillpacks/<pack>/NOTICE` files. Radiance Omni's Apache-2.0 code license applies strictly to engine/tool source code, never to third-party data files.

## Complete Per-Pack Inventory (85 KB Packs, 38,406 Documents)

| # | Pack Path | Docs | Raw Size | SPDX Licenses / Provenance |
|---:|---|---:|---:|---|
| 1 | `de/core_de.jsonl` | 12 | 3.8 KiB | Apache-2.0 (Radiance Omni curated reference) |
| 2 | `en/culinary.jsonl` | 56 | 57.3 KiB | Apache-2.0 (Radiance Omni curated reference; USDA/FDA public domain facts) |
| 3 | `en/dev_stack_reference.jsonl` | 18 | 14.3 KiB | Apache-2.0 (Radiance Omni curated reference) |
| 4 | `en/h1_history_chronology_calendars_archives.jsonl` | 236 | 368.0 KiB | BSD-2-Clause, CC-BY-4.0, CC-BY-SA-4.0, CC0-1.0, Public Domain |
| 5 | `en/h2_history_ancient_medieval_eurasia_africa.jsonl` | 238 | 417.9 KiB | CC-BY-SA-4.0 |
| 6 | `en/h3_history_modern_americas_pacific.jsonl` | 220 | 399.0 KiB | CC-BY-SA-4.0, Public Domain |
| 7 | `en/h4_history_thematic_war_law_econ_science_culture.jsonl` | 224 | 397.9 KiB | CC-BY-SA-4.0 |
| 8 | `en/history_world.jsonl` | 46 | 16.2 KiB | CC0-1.0, CC-BY-SA-4.0 (Wikidata / Wikipedia primary facts) |
| 9 | `en/music_theory.jsonl` | 72 | 65.7 KiB | Apache-2.0 (Radiance Omni curated music theory facts) |
| 10 | `en/node_core_api.jsonl` | 151 | 64.5 KiB | MIT (Node.js API docs) |
| 11 | `en/openstax_humanities.jsonl` | 2,184 | 1662.0 KiB | CC-BY-4.0 (OpenStax pinned pre-relicense commits) |
| 12 | `en/openstax_stem.jsonl` | 3,620 | 2594.8 KiB | CC-BY-4.0 (OpenStax pinned pre-relicense commits) |
| 13 | `en/p0_databases_orms_api.jsonl` | 19 | 19.3 KiB | Apache-2.0 (Radiance Omni curated API reference) |
| 14 | `en/p0_devops_protocols_sec.jsonl` | 11 | 12.1 KiB | Apache-2.0 (Radiance Omni curated reference) |
| 15 | `en/p0_migrations_and_errors.jsonl` | 16 | 13.7 KiB | Apache-2.0 (Radiance Omni curated reference) |
| 16 | `en/p0_python_backend_api.jsonl` | 2,583 | 1930.8 KiB | Apache-2.0, BSD-3-Clause, LGPL-3.0, MIT, MPL-2.0, PSF-2.0 |
| 17 | `en/p0_ts_web_dts_api.jsonl` | 1,791 | 1095.8 KiB | Apache-2.0, MIT |
| 18 | `en/p0_webref_platform_api.jsonl` | 514 | 312.2 KiB | MIT, W3C |
| 19 | `en/p0a_formats_rfcs_primary.jsonl` | 760 | 1345.9 KiB | Apache-2.0, BSD-3-Clause, CC-BY-3.0, IETF, MIT, W3C |
| 20 | `en/p0b_databases_primary.jsonl` | 305 | 564.4 KiB | Apache-2.0, BSD-3-Clause, MIT, Public Domain |
| 21 | `en/p0b_security_owasp_primary.jsonl` | 315 | 673.7 KiB | CC-BY-SA-4.0, Public Domain |
| 22 | `en/p0c_devops_k8s_iac_primary.jsonl` | 321 | 558.2 KiB | Apache-2.0, BSD-3-Clause, CC-BY-4.0, MPL-2.0 |
| 23 | `en/p0c_testing_debugging_perf_primary.jsonl` | 252 | 427.8 KiB | Apache-2.0, MIT, MPL-2.0 |
| 24 | `en/p0d_cli_pkg_shell_regex_primary.jsonl` | 323 | 569.5 KiB | Apache-2.0, BSD-3-Clause, CC-BY-3.0, ISC, MIT |
| 25 | `en/p0d_cloud_aws_gcp_saas_primary.jsonl` | 410 | 617.8 KiB | Apache-2.0, CC-BY-4.0, MIT |
| 26 | `en/p1_compiler_runtime_errors.jsonl` | 10 | 11.4 KiB | Apache-2.0 |
| 27 | `en/p1_gpu_ai_security_api.jsonl` | 6 | 9.0 KiB | Apache-2.0 |
| 28 | `en/p1_mobile_crossplatform_api.jsonl` | 6 | 8.9 KiB | Apache-2.0 |
| 29 | `en/p1_systems_enterprise_api.jsonl` | 44 | 61.6 KiB | Apache-2.0, BSD-3-Clause |
| 30 | `en/p1a_algorithms_cs_primary.jsonl` | 270 | 482.7 KiB | CC-BY-SA-4.0, CC0-1.0 |
| 31 | `en/p1a_languages_stdlibs_primary.jsonl` | 307 | 533.0 KiB | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, MIT |
| 32 | `en/p1b_networking_proxies_primary.jsonl` | 375 | 613.5 KiB | Apache-2.0, IETF, MIT |
| 33 | `en/p1b_os_arch_concurrency_primary.jsonl` | 352 | 660.6 KiB | BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, MIT |
| 34 | `en/p1c_distributed_formal_cs_primary.jsonl` | 284 | 555.2 KiB | Apache-2.0, CC-BY-4.0, EPL-2.0, MIT |
| 35 | `en/p1c_web_a11y_css_ui_primary.jsonl` | 301 | 553.2 KiB | CC-BY-4.0, CC-BY-SA-2.5, W3C |
| 36 | `en/p2_desktop_os_cloud_cs_api.jsonl` | 10 | 14.9 KiB | Apache-2.0 |
| 37 | `en/p2a_ai_ml_llm_primary.jsonl` | 391 | 674.0 KiB | Apache-2.0, BSD-3-Clause, MIT |
| 38 | `en/p2a_data_engineering_primary.jsonl` | 310 | 522.0 KiB | Apache-2.0, MIT |
| 39 | `en/p2b_gpu_kernels_primary.jsonl` | 341 | 527.1 KiB | BSD-3-Clause, CC-BY-4.0, MIT, W3C |
| 40 | `en/p2b_social_comms_apis_primary.jsonl` | 299 | 457.6 KiB | Apache-2.0, CC-BY-4.0, CC-BY-SA-4.0, MIT, W3C |
| 41 | `en/p2c_gamedev_3d_cad_primary.jsonl` | 397 | 616.3 KiB | Apache-2.0, CC-BY-4.0, CC-BY-SA-4.0, MIT, TOST-1.0, Zlib |
| 42 | `en/p2c_info_coding_quantum_primary.jsonl` | 273 | 430.0 KiB | Apache-2.0, IETF, Public Domain |
| 43 | `en/p3_gamedev_embedded_secondary_api.jsonl` | 5 | 7.4 KiB | Apache-2.0 |
| 44 | `en/p3a_bio_geo_standards_primary.jsonl` | 343 | 601.3 KiB | Apache-2.0, BSD-3-Clause, CC-BY-3.0, CC-BY-SA-4.0, CC0-1.0, MIT, Public Domain |
| 45 | `en/p3a_openstax_science_expansion.jsonl` | 390 | 801.5 KiB | CC-BY-4.0 |
| 46 | `en/p3b_business_finance_legal_primary.jsonl` | 329 | 494.8 KiB | Apache-2.0, BSD-3-Clause, CC-BY-3.0, CC0-1.0, MIT, Public Domain |
| 47 | `en/p3b_embedded_robotics_rt_primary.jsonl` | 325 | 491.2 KiB | Apache-2.0, CC-BY-3.0, CC-BY-4.0, MIT |
| 48 | `en/p4a_git_linux_bpy_facts_primary.jsonl` | 297 | 453.0 KiB | MIT |
| 49 | `en/p4a_hobbies_crafts_history_primary.jsonl` | 309 | 549.0 KiB | CC-BY-SA-4.0 |
| 50 | `en/p5a_compilers_wasm_llvm_primary.jsonl` | 303 | 451.9 KiB | Apache-2.0, MIT |
| 51 | `en/p5a_languages_jvm_swift_kotlin_shell_primary.jsonl` | 255 | 430.2 KiB | Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT |
| 52 | `en/p5a_mobile_desktop_ui_primary.jsonl` | 256 | 366.5 KiB | Apache-2.0, BSD-3-Clause, MIT |
| 53 | `en/p5a_units_codes_standards_ref.jsonl` | 209 | 369.0 KiB | BSD, BSD-3-Clause, IETF, Unicode-3.0 |
| 54 | `en/p5b_audio_video_dsp_primary.jsonl` | 283 | 469.5 KiB | CC-BY-SA-4.0, IETF |
| 55 | `en/p5b_openstax_astronomy_earth_eng_primary.jsonl` | 316 | 542.1 KiB | CC-BY-4.0, CC-BY-SA-4.0, Public Domain |
| 56 | `en/p5b_unity_unreal_gamedev_facts_primary.jsonl` | 277 | 379.6 KiB | Apache-2.0, CC-BY-SA-4.0, MIT |
| 57 | `en/p6a_databases_cloud_ci_extra_primary.jsonl` | 240 | 413.8 KiB | Apache-2.0, BSD-2-Clause, MIT |
| 58 | `en/p6a_web_backend_frameworks_primary.jsonl` | 225 | 387.3 KiB | Apache-2.0, CC-BY-4.0, MIT |
| 59 | `en/p6b_accounting_banking_markets_primary.jsonl` | 205 | 305.9 KiB | CC-BY-SA-4.0, Public Domain |
| 60 | `en/p6b_chemistry_pharma_clinical_primary.jsonl` | 205 | 311.7 KiB | CC-BY-SA-4.0, Public Domain |
| 61 | `en/p7a_automotive_aerospace_safety_primary.jsonl` | 221 | 323.1 KiB | Apache-2.0, CC-BY-SA-4.0 |
| 62 | `en/p7a_telecom_energy_construction_primary.jsonl` | 223 | 362.1 KiB | CC-BY-SA-4.0, IETF |
| 63 | `en/p7b_gov_law_blockchain_education_primary.jsonl` | 233 | 420.4 KiB | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, CC-BY-SA-3.0, CC-BY-SA-4.0, CC0-1.0, MIT, Public Domain |
| 64 | `en/p7b_supplychain_erp_commerce_primary.jsonl` | 241 | 330.2 KiB | Apache-2.0, CC-BY-SA-4.0 |
| 65 | `en/python_ecosystem_api.jsonl` | 4,829 | 2922.8 KiB | BSD-3-Clause, MIT, Apache-2.0, PSF-2.0 (NumPy/SciPy/Pandas/scikit-learn/Matplotlib/Flask/BS4/Pillow/OpenCV/etc.) |
| 66 | `en/python_stdlib.jsonl` | 1,446 | 480.8 KiB | PSF-2.0 (CPython Standard Library) |
| 67 | `en/s1a_physics_advanced_condensed_nuclear_plasma.jsonl` | 256 | 399.3 KiB | CC-BY-SA-4.0 |
| 68 | `en/s1a_science_constants_tables_metrology.jsonl` | 284 | 441.4 KiB | CC-BY-SA-4.0, Public Domain |
| 69 | `en/s1b_biochemistry_molecular_cell_genetics.jsonl` | 215 | 360.7 KiB | CC-BY-SA-4.0, Public Domain |
| 70 | `en/s1b_immunology_virology_neuroscience_structural.jsonl` | 220 | 355.5 KiB | CC-BY-SA-4.0, CC0-1.0, Public Domain |
| 71 | `en/s2a_chemistry_inorganic_analytical_cheme.jsonl` | 207 | 301.3 KiB | CC-BY-SA-4.0 |
| 72 | `en/s2a_materials_science_nano_characterization.jsonl` | 208 | 315.8 KiB | CC-BY-SA-4.0 |
| 73 | `en/s2b_epidemiology_biostats_publichealth_forensics.jsonl` | 202 | 335.8 KiB | CC-BY-SA-4.0, Public Domain |
| 74 | `en/s2b_medicine_pathology_pharmacology_imaging.jsonl` | 203 | 331.8 KiB | CC-BY-SA-4.0, MIT, Public Domain |
| 75 | `en/s3a_earth_geology_climate_astro_deep.jsonl` | 214 | 333.4 KiB | CC-BY-SA-4.0 |
| 76 | `en/s3a_math_grad_circuits_control_civil.jsonl` | 212 | 338.6 KiB | CC-BY-SA-4.0 |
| 77 | `en/s3b_cognitive_linguistics_social_methods.jsonl` | 203 | 360.0 KiB | Apache-2.0, CC-BY-SA-4.0 |
| 78 | `en/s3b_ecology_evolution_botany_zoology_agfood.jsonl` | 213 | 358.3 KiB | CC-BY-SA-4.0, Public Domain |
| 79 | `en/science_math.jsonl` | 165 | 43.4 KiB | Public Domain (NIST CODATA / IUPAC / mathematical constants) |
| 80 | `en/tier1_frameworks_web_api.jsonl` | 28 | 27.3 KiB | Apache-2.0 (Radiance Omni curated reference) |
| 81 | `en/tier1_mobile_desktop_dev_api.jsonl` | 7 | 7.3 KiB | Apache-2.0 (Radiance Omni curated reference) |
| 82 | `en/tier1_systems_gpu_os_api.jsonl` | 115 | 111.2 KiB | Apache-2.0 (Radiance Omni curated reference) |
| 83 | `en/unicode_tz.jsonl` | 452 | 127.0 KiB | Unicode-3.0, Public Domain (IANA tzdb) |
| 84 | `en/web_compat_bcd.jsonl` | 3,133 | 1365.5 KiB | CC0-1.0 (MDN browser-compat-data) |
| 85 | `es/openstax_es.jsonl` | 1,231 | 893.6 KiB | CC-BY-4.0 (OpenStax Español pinned pre-relicense commits) |

## Link Overlays Summary

- `en/crosspack.links.jsonl`: 38,103 edges
- `en/global_crosspack_v2.links.jsonl`: 3,028 edges
- `es/crosspack.links.jsonl`: 521 edges
- `crosslang.links.jsonl`: 24 edges
- 56 per-pack intra-pack `.links.jsonl` overlays: 43,330 edges

## Attribution & Reproducibility

Per-pack primary-source attribution notices are unpacked automatically into
`${CMAKE_INSTALL_DATADIR}/radiance/skillpacks/*/NOTICE` during `cmake --install`.
