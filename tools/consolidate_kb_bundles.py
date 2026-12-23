#!/usr/bin/env python3
"""Build-time 5-bundle KB post-processor for Radiance Omni v3.0.0.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))

Compiles the 85 modular authoring source packs in `coproc_kb/{en,de,es}/*.jsonl`
and 60 link overlays into 5 cohesive domain bundles inside `coproc_kb/en/`
(plus `global_crosspack.links.jsonl` — 11 clean bundle files total) while
preserving every document's original `id`, `pack`, `domain`, `title`, `body`,
`aliases`, `links`, and `lang`, and adding lightweight `"bundle"`, `"lang"`,
and `"region"` (`"US"`, `"EU"`, or `"global"`) metadata tags.

Also writes `skillpacks/bundle_manifest.json` and stamps `"bundle"` into
compiled copies of `skillpacks/*/manifest.json` (never modifying authoring
source directories) so `omni_kb_list_packs` lists both bundles and individual
subjects and `--enable-packs` / `--disable-packs` work cleanly at bundle,
subject-pack, custom-pack, and `region:<CODE>` granularity.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

BUNDLE_ORDER: Tuple[str, ...] = (
    "code",
    "cloud_infra",
    "db_security",
    "science_med",
    "world_ref",
)

BUNDLE_META: Dict[str, Dict[str, str]] = {
    "code": {
        "title": "Code, Languages, Frameworks & Dev Tools",
        "description": (
            "Programming languages, stdlibs, web/mobile/desktop frameworks, compilers, "
            "algorithms, AI/ML/GPU kernels, gamedev, embedded, shell, git, testing, and Unicode/TZ."
        ),
    },
    "cloud_infra": {
        "title": "Cloud, Containers, DevOps & Networking",
        "description": (
            "Cloud providers (AWS/GCP), Kubernetes, Docker/OCI, IaC, DevOps, networking/proxies, "
            "OS/concurrency, distributed systems, data engineering, telecom, and comms APIs."
        ),
    },
    "db_security": {
        "title": "Databases, Protocols, RFCs & Security",
        "description": (
            "PostgreSQL, SQLite, DuckDB, Valkey, OpenSearch, ORMs, file formats, core RFCs, "
            "OWASP, NIST 800-63, CWE, and application/auth security."
        ),
    },
    "science_med": {
        "title": "Science, Mathematics, Medicine & Engineering",
        "description": (
            "Physics, chemistry, biology, biochemistry, immunology, medicine/pharmacology, "
            "epidemiology, math, astronomy, earth/climate, materials, ecology, and aerospace/safety engineering."
        ),
    },
    "world_ref": {
        "title": "History, Finance, Law, Humanities & World Reference",
        "description": (
            "World history, humanities, economics, accounting/GAAP, banking, business/public law, "
            "supply chain, ISO country/currency/language codes, music theory, culinary, and crafts."
        ),
    },
}

# Exhaustive 1-to-1 deterministic mapping of all 85 authoring source JSONL packs.
# Any unmapped source pack fails loudly.
SOURCE_FILE_TO_BUNDLE: Dict[str, str] = {
    # 1. code (35 packs)
    "en/dev_stack_reference.jsonl": "code",
    "en/node_core_api.jsonl": "code",
    "en/p0_migrations_and_errors.jsonl": "code",
    "en/p0_python_backend_api.jsonl": "code",
    "en/p0_ts_web_dts_api.jsonl": "code",
    "en/p0_webref_platform_api.jsonl": "code",
    "en/p0c_testing_debugging_perf_primary.jsonl": "code",
    "en/p0d_cli_pkg_shell_regex_primary.jsonl": "code",
    "en/p1_compiler_runtime_errors.jsonl": "code",
    "en/p1_gpu_ai_security_api.jsonl": "code",
    "en/p1_mobile_crossplatform_api.jsonl": "code",
    "en/p1_systems_enterprise_api.jsonl": "code",
    "en/p1a_algorithms_cs_primary.jsonl": "code",
    "en/p1a_languages_stdlibs_primary.jsonl": "code",
    "en/p1c_web_a11y_css_ui_primary.jsonl": "code",
    "en/p2a_ai_ml_llm_primary.jsonl": "code",
    "en/p2b_gpu_kernels_primary.jsonl": "code",
    "en/p2c_gamedev_3d_cad_primary.jsonl": "code",
    "en/p2c_info_coding_quantum_primary.jsonl": "code",
    "en/p3_gamedev_embedded_secondary_api.jsonl": "code",
    "en/p3b_embedded_robotics_rt_primary.jsonl": "code",
    "en/p4a_git_linux_bpy_facts_primary.jsonl": "code",
    "en/p5a_compilers_wasm_llvm_primary.jsonl": "code",
    "en/p5a_languages_jvm_swift_kotlin_shell_primary.jsonl": "code",
    "en/p5a_mobile_desktop_ui_primary.jsonl": "code",
    "en/p5b_audio_video_dsp_primary.jsonl": "code",
    "en/p5b_unity_unreal_gamedev_facts_primary.jsonl": "code",
    "en/p6a_web_backend_frameworks_primary.jsonl": "code",
    "en/python_ecosystem_api.jsonl": "code",
    "en/python_stdlib.jsonl": "code",
    "en/tier1_frameworks_web_api.jsonl": "code",
    "en/tier1_mobile_desktop_dev_api.jsonl": "code",
    "en/tier1_systems_gpu_os_api.jsonl": "code",
    "en/unicode_tz.jsonl": "code",
    "en/web_compat_bcd.jsonl": "code",
    # 2. cloud_infra (10 packs)
    "en/p0_devops_protocols_sec.jsonl": "cloud_infra",
    "en/p0c_devops_k8s_iac_primary.jsonl": "cloud_infra",
    "en/p0d_cloud_aws_gcp_saas_primary.jsonl": "cloud_infra",
    "en/p1b_networking_proxies_primary.jsonl": "cloud_infra",
    "en/p1b_os_arch_concurrency_primary.jsonl": "cloud_infra",
    "en/p1c_distributed_formal_cs_primary.jsonl": "cloud_infra",
    "en/p2_desktop_os_cloud_cs_api.jsonl": "cloud_infra",
    "en/p2a_data_engineering_primary.jsonl": "cloud_infra",
    "en/p2b_social_comms_apis_primary.jsonl": "cloud_infra",
    "en/p7a_telecom_energy_construction_primary.jsonl": "cloud_infra",
    # 3. db_security (5 packs)
    "en/p0_databases_orms_api.jsonl": "db_security",
    "en/p0a_formats_rfcs_primary.jsonl": "db_security",
    "en/p0b_databases_primary.jsonl": "db_security",
    "en/p0b_security_owasp_primary.jsonl": "db_security",
    "en/p6a_databases_cloud_ci_extra_primary.jsonl": "db_security",
    # 4. science_med (20 packs)
    "en/openstax_stem.jsonl": "science_med",
    "es/openstax_es.jsonl": "science_med",
    "en/p3a_bio_geo_standards_primary.jsonl": "science_med",
    "en/p3a_openstax_science_expansion.jsonl": "science_med",
    "en/p5b_openstax_astronomy_earth_eng_primary.jsonl": "science_med",
    "en/p6b_chemistry_pharma_clinical_primary.jsonl": "science_med",
    "en/p7a_automotive_aerospace_safety_primary.jsonl": "science_med",
    "en/s1a_physics_advanced_condensed_nuclear_plasma.jsonl": "science_med",
    "en/s1a_science_constants_tables_metrology.jsonl": "science_med",
    "en/s1b_biochemistry_molecular_cell_genetics.jsonl": "science_med",
    "en/s1b_immunology_virology_neuroscience_structural.jsonl": "science_med",
    "en/s2a_chemistry_inorganic_analytical_cheme.jsonl": "science_med",
    "en/s2a_materials_science_nano_characterization.jsonl": "science_med",
    "en/s2b_epidemiology_biostats_publichealth_forensics.jsonl": "science_med",
    "en/s2b_medicine_pathology_pharmacology_imaging.jsonl": "science_med",
    "en/s3a_earth_geology_climate_astro_deep.jsonl": "science_med",
    "en/s3a_math_grad_circuits_control_civil.jsonl": "science_med",
    "en/s3b_cognitive_linguistics_social_methods.jsonl": "science_med",
    "en/s3b_ecology_evolution_botany_zoology_agfood.jsonl": "science_med",
    "en/science_math.jsonl": "science_med",
    # 5. world_ref (15 packs)
    "de/core_de.jsonl": "world_ref",
    "en/culinary.jsonl": "world_ref",
    "en/h1_history_chronology_calendars_archives.jsonl": "world_ref",
    "en/h2_history_ancient_medieval_eurasia_africa.jsonl": "world_ref",
    "en/h3_history_modern_americas_pacific.jsonl": "world_ref",
    "en/h4_history_thematic_war_law_econ_science_culture.jsonl": "world_ref",
    "en/history_world.jsonl": "world_ref",
    "en/music_theory.jsonl": "world_ref",
    "en/openstax_humanities.jsonl": "world_ref",
    "en/p3b_business_finance_legal_primary.jsonl": "world_ref",
    "en/p4a_hobbies_crafts_history_primary.jsonl": "world_ref",
    "en/p5a_units_codes_standards_ref.jsonl": "world_ref",
    "en/p6b_accounting_banking_markets_primary.jsonl": "world_ref",
    "en/p7b_gov_law_blockchain_education_primary.jsonl": "world_ref",
    "en/p7b_supplychain_erp_commerce_primary.jsonl": "world_ref",
}

# Exhaustive 1-to-1 deterministic mapping of all 87 skillpack directories.
# Any unmapped skillpack fails loudly.
SKILLPACK_TO_BUNDLE: Dict[str, str] = {
    # 1. code (40 skillpacks)
    "ai-ml-llm-primary": "code",
    "algorithms-cs-primary": "code",
    "audio-video-dsp-primary": "code",
    "cli-pkg-shell-regex-primary": "code",
    "code-review": "code",
    "compiler-errors": "code",
    "compilers-wasm-llvm-primary": "code",
    "cpp23": "code",
    "dev-stack": "code",
    "embedded-robotics-rt-primary": "code",
    "gamedev-3d-blender-cad-primary": "code",
    "gamedev-embedded": "code",
    "git-linux-bpy-facts-primary": "code",
    "go-systems": "code",
    "gpu-kernels-primary": "code",
    "gpu-rocm-cuda": "code",
    "info-coding-quantum-cs-primary": "code",
    "java-dotnet": "code",
    "languages-jvm-swift-kotlin-shell-primary": "code",
    "languages-systems-stdlibs-primary": "code",
    "lua": "code",
    "migrations-errors": "code",
    "mobile-desktop-ui-primary": "code",
    "mobile-ios-android": "code",
    "node-core": "code",
    "python-backend": "code",
    "python-data": "code",
    "python-stdlib": "code",
    "rust": "code",
    "testing-debugging-perf-primary": "code",
    "ts-react": "code",
    "unicode-tz": "code",
    "unity-unreal-gamedev-facts-primary": "code",
    "web-a11y-css-ui-primary": "code",
    "web-backend-frameworks-primary": "code",
    "web-frameworks": "code",
    "web-platform": "code",
    # 2. cloud_infra (10 skillpacks)
    "cloud-aws-gcp-saas-apis-primary": "cloud_infra",
    "data-engineering-primary": "cloud_infra",
    "desktop-os-cloud": "cloud_infra",
    "devops-containers-k8s-iac-primary": "cloud_infra",
    "devops-infra": "cloud_infra",
    "distributed-formal-cs-primary": "cloud_infra",
    "networking-proxies-primary": "cloud_infra",
    "os-arch-concurrency-primary": "cloud_infra",
    "social-comms-apis-primary": "cloud_infra",
    "telecom-energy-construction-primary": "cloud_infra",
    # 3. db_security (7 skillpacks)
    "databases-cloud-ci-extra-primary": "db_security",
    "databases-primary": "db_security",
    "file-formats-rfcs-primary": "db_security",
    "security-auth": "db_security",
    "security-owasp-nist-primary": "db_security",
    "sql": "db_security",
    "sqlite": "db_security",
    # 4. science_med (20 skillpacks)
    "automotive-aerospace-safety-primary": "science_med",
    "biochemistry-molecular-cell-genetics-primary": "science_med",
    "bioinformatics-geospatial-standards": "science_med",
    "chemistry-inorganic-analytical-cheme-primary": "science_med",
    "chemistry-pharma-clinical-primary": "science_med",
    "cognitive-linguistics-social-methods-primary": "science_med",
    "earth-geology-climate-astro-deep-primary": "science_med",
    "ecology-evolution-botany-zoology-agfood-primary": "science_med",
    "epidemiology-biostats-publichealth-forensics-primary": "science_med",
    "es-openstax": "science_med",
    "immunology-virology-neuroscience-structural-primary": "science_med",
    "materials-science-nano-characterization-primary": "science_med",
    "math-grad-circuits-control-civil-primary": "science_med",
    "medicine-pathology-pharmacology-imaging-primary": "science_med",
    "openstax-astronomy-earth-eng-primary": "science_med",
    "openstax-science-expansion": "science_med",
    "physics-advanced-condensed-nuclear-plasma-primary": "science_med",
    "science-constants-tables-metrology-primary": "science_med",
    "science-math": "science_med",
    # 5. world_ref (14 skillpacks)
    "accounting-banking-markets-primary": "world_ref",
    "business-finance-legal-standards": "world_ref",
    "culinary": "world_ref",
    "de-core": "world_ref",
    "gov-law-blockchain-education-primary": "world_ref",
    "history-ancient-medieval-eurasia-africa-primary": "world_ref",
    "history-chronology-calendars-archives-primary": "world_ref",
    "history-modern-americas-pacific-primary": "world_ref",
    "history-thematic-war-law-econ-science-culture-primary": "world_ref",
    "history-world": "world_ref",
    "hobbies-crafts-history-primary": "world_ref",
    "musicxml": "world_ref",
    "supplychain-erp-commerce-primary": "world_ref",
    "units-codes-standards-ref": "world_ref",
}

_US_DOC_PREFIXES: Tuple[str, ...] = (
    "usgaap:irsp946:",
    "usgaap:xbrl:",
    "usgaap:secdei:",
    "usgaap:generally_accepted_account",
    "usgaap:modified_accelerated_cost",
    "payrail:automated_clearing_house",
    "publaw:hipaa:",
    "publaw:ferpa:",
    "publaw:ada:",
    "publaw:copyright_law_of_the_unite",
    "publaw:fair_use",
    "publaw:digital_millennium_copyrig",
    "publaw:ccpa:",
    "publaw:sox:",
    "publaw:fcra:",
    "publaw:glba:",
    "publaw:coppa:",
    "publaw:foia:",
    "finstd:nist_priv:",
    "openstax:en:civics:",
    "openstax:en:law:",
    "h3namer:nara:",
    "culinary:safety:usda_temps",
)

_EU_DOC_PREFIXES: Tuple[str, ...] = (
    "publaw:eu_ai_act:",
    "publaw:eu_dsa:",
    "finstd:gdpr:",
    "payrail:single_euro_payments_area",
)


def classify_doc_region(doc: Dict[str, Any]) -> str:
    """Return explicit doc region ('US', 'EU', or 'global') deterministically."""
    existing = str(doc.get("region") or "").strip()
    if existing:
        return existing
    doc_id = str(doc.get("id") or "").lower()
    for pfx in _US_DOC_PREFIXES:
        if doc_id.startswith(pfx):
            return "US"
    for pfx in _EU_DOC_PREFIXES:
        if doc_id.startswith(pfx):
            return "EU"
    return "global"


def infer_doc_lang(doc: Dict[str, Any], rel_path: str) -> str:
    """Preserve explicit doc lang or infer from source subdirectory ('en'/'de'/'es')."""
    existing = str(doc.get("lang") or "").strip().lower()
    if existing:
        return existing
    first_dir = rel_path.split("/", 1)[0].lower() if "/" in rel_path else ""
    if first_dir in ("en", "de", "fr", "es", "pt", "it", "nl"):
        return first_dir
    return "en"


def consolidate_kb(
    kb_src_dir: Path,
    skillpacks_src_dir: Path,
    out_dir: Path,
    *,
    output_tar: Optional[Path] = None,
    provenance_md: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile authoring KB packs + skillpacks into the 5-bundle layout."""
    kb_src_dir = Path(kb_src_dir).resolve()
    skillpacks_src_dir = Path(skillpacks_src_dir).resolve()
    out_dir = Path(out_dir).resolve()

    if not kb_src_dir.is_dir():
        raise FileNotFoundError(f"KB source dir not found: {kb_src_dir}")
    if not skillpacks_src_dir.is_dir():
        raise FileNotFoundError(f"Skillpacks source dir not found: {skillpacks_src_dir}")

    # 1. Discover and strictly validate all source doc JSONL files.
    discovered_doc_files = sorted(
        p.relative_to(kb_src_dir).as_posix()
        for p in kb_src_dir.rglob("*.jsonl")
        if not p.name.endswith(".links.jsonl")
    )
    discovered_link_files = sorted(
        p.relative_to(kb_src_dir).as_posix()
        for p in kb_src_dir.rglob("*.links.jsonl")
    )

    unmapped_docs = sorted(set(discovered_doc_files) - set(SOURCE_FILE_TO_BUNDLE.keys()))
    if unmapped_docs:
        raise ValueError(f"Unmapped KB source pack(s) — add to SOURCE_FILE_TO_BUNDLE: {unmapped_docs}")
    missing_docs = sorted(set(SOURCE_FILE_TO_BUNDLE.keys()) - set(discovered_doc_files))
    if missing_docs:
        raise ValueError(f"Mapped KB source pack(s) missing from {kb_src_dir}: {missing_docs}")

    # Validate every mapped bundle name is one of the 5 canonical bundles.
    bad_bundles = {b for b in SOURCE_FILE_TO_BUNDLE.values() if b not in BUNDLE_META}
    if bad_bundles:
        raise ValueError(f"Invalid bundle name(s) in SOURCE_FILE_TO_BUNDLE: {sorted(bad_bundles)}")

    # 2. Discover and strictly validate all skillpacks.
    discovered_skillpacks = sorted(
        d.name
        for d in skillpacks_src_dir.iterdir()
        if d.is_dir() and not d.is_symlink() and (d / "manifest.json").is_file()
    )
    unmapped_sp = sorted(set(discovered_skillpacks) - set(SKILLPACK_TO_BUNDLE.keys()))
    if unmapped_sp:
        raise ValueError(f"Unmapped skillpack(s) — add to SKILLPACK_TO_BUNDLE: {unmapped_sp}")
    missing_sp = sorted(set(SKILLPACK_TO_BUNDLE.keys()) - set(discovered_skillpacks))
    if missing_sp:
        raise ValueError(f"Mapped skillpack(s) missing from {skillpacks_src_dir}: {missing_sp}")
    bad_sp_bundles = {b for b in SKILLPACK_TO_BUNDLE.values() if b not in BUNDLE_META}
    if bad_sp_bundles:
        raise ValueError(f"Invalid bundle name(s) in SKILLPACK_TO_BUNDLE: {sorted(bad_sp_bundles)}")

    # 3. Load all docs, stamp preserved pack/domain + bundle/lang/region, check zero collisions.
    bundle_docs: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BUNDLE_ORDER}
    bundle_source_packs: Dict[str, List[str]] = {b: [] for b in BUNDLE_ORDER}
    doc_id_to_bundle: Dict[str, str] = {}
    region_counts: Dict[str, Counter[str]] = {b: Counter() for b in BUNDLE_ORDER}
    lang_counts: Dict[str, Counter[str]] = {b: Counter() for b in BUNDLE_ORDER}
    total_region_counts: Counter[str] = Counter()
    total_lang_counts: Counter[str] = Counter()

    for rel_path in discovered_doc_files:
        bundle = SOURCE_FILE_TO_BUNDLE[rel_path]
        src_path = kb_src_dir / rel_path
        file_stem = src_path.stem.lower()
        bundle_source_packs[bundle].append(file_stem)
        with src_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                line = raw_line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                if not isinstance(doc, dict):
                    raise ValueError(f"Non-object JSON at {rel_path}:{line_no}")
                doc_id = str(doc.get("id") or "").strip()
                if not doc_id:
                    raise ValueError(f"Missing doc id at {rel_path}:{line_no}")
                if doc_id in doc_id_to_bundle:
                    raise ValueError(
                        f"Duplicate doc id {doc_id!r} in {rel_path}:{line_no} "
                        f"(already seen in bundle {doc_id_to_bundle[doc_id]!r})"
                    )
                doc_id_to_bundle[doc_id] = bundle

                # Preserve original pack & domain explicitly before folding into bundle file!
                if not str(doc.get("pack") or "").strip():
                    doc["pack"] = file_stem
                if not str(doc.get("domain") or "").strip():
                    doc["domain"] = file_stem
                lang = infer_doc_lang(doc, rel_path)
                region = classify_doc_region(doc)
                doc["bundle"] = bundle
                doc["lang"] = lang
                doc["region"] = region

                bundle_docs[bundle].append(doc)
                lang_counts[bundle][lang] += 1
                region_counts[bundle][region] += 1
                total_lang_counts[lang] += 1
                total_region_counts[region] += 1

    # 4. Consolidate all overlay link files (supporting both src/dst and source/target).
    intra_edges: Dict[str, Set[Tuple[str, str, str]]] = {b: set() for b in BUNDLE_ORDER}
    cross_edges: Set[Tuple[str, str, str]] = set()
    raw_link_lines = 0
    dangling_links: List[Tuple[str, str, str]] = []
    self_links: List[Tuple[str, str]] = []

    for rel_path in discovered_link_files:
        src_path = kb_src_dir / rel_path
        with src_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                src = str(obj.get("src") or obj.get("source") or "").strip()
                dst = str(obj.get("dst") or obj.get("target") or "").strip()
                rel = str(obj.get("rel") or "see_also").strip().lower() or "see_also"
                if not src or not dst:
                    raise ValueError(f"Malformed link at {rel_path}:{line_no}: {obj!r}")
                raw_link_lines += 1
                if src == dst:
                    self_links.append((rel_path, src))
                    continue
                sb = doc_id_to_bundle.get(src)
                db = doc_id_to_bundle.get(dst)
                if sb is None or db is None:
                    dangling_links.append((rel_path, src, dst))
                    continue
                edge = (src, dst, rel)
                if sb == db:
                    intra_edges[sb].add(edge)
                else:
                    cross_edges.add(edge)

    if self_links:
        raise ValueError(f"Found {len(self_links)} self-link(s): {self_links[:5]}")
    if dangling_links:
        raise ValueError(f"Found {len(dangling_links)} dangling link(s): {dangling_links[:5]}")

    # 5. Write compiled output tree cleanly.
    out_kb_en = out_dir / "coproc_kb" / "en"
    out_sp = out_dir / "skillpacks"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_kb_en.mkdir(parents=True, exist_ok=True)
    out_sp.mkdir(parents=True, exist_ok=True)

    for b in BUNDLE_ORDER:
        doc_out = out_kb_en / f"{b}.jsonl"
        with doc_out.open("w", encoding="utf-8", newline="\n") as fh:
            for doc in bundle_docs[b]:
                fh.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")

        lnk_out = out_kb_en / f"{b}.links.jsonl"
        with lnk_out.open("w", encoding="utf-8", newline="\n") as fh:
            for src, dst, rel in sorted(intra_edges[b]):
                fh.write(
                    json.dumps({"src": src, "dst": dst, "rel": rel}, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )

    global_lnk_out = out_kb_en / "global_crosspack.links.jsonl"
    with global_lnk_out.open("w", encoding="utf-8", newline="\n") as fh:
        for src, dst, rel in sorted(cross_edges):
            fh.write(
                json.dumps({"src": src, "dst": dst, "rel": rel}, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )

    # 6. Copy lightweight skillpacks with `bundle` metadata injected into compiled manifests.
    bundle_skillpacks: Dict[str, List[str]] = {b: [] for b in BUNDLE_ORDER}
    for sp_name in discovered_skillpacks:
        bundle = SKILLPACK_TO_BUNDLE[sp_name]
        bundle_skillpacks[bundle].append(sp_name)
        src_sp_dir = skillpacks_src_dir / sp_name
        dst_sp_dir = out_sp / sp_name
        shutil.copytree(src_sp_dir, dst_sp_dir, symlinks=False)
        mf_path = dst_sp_dir / "manifest.json"
        mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
        mf_data["bundle"] = bundle
        mf_path.write_text(json.dumps(mf_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. Write skillpacks/bundle_manifest.json catalog.
    total_docs = sum(len(bundle_docs[b]) for b in BUNDLE_ORDER)
    total_intra_edges = sum(len(intra_edges[b]) for b in BUNDLE_ORDER)
    total_edges = total_intra_edges + len(cross_edges)
    kb_files_written = sorted(p.relative_to(out_dir).as_posix() for p in (out_dir / "coproc_kb").rglob("*.*"))

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "layout": "5-bundle",
        "total_docs": total_docs,
        "total_edges": total_edges,
        "intra_bundle_edges": total_intra_edges,
        "cross_bundle_edges": len(cross_edges),
        "raw_overlay_link_lines": raw_link_lines,
        "source_pack_count": len(discovered_doc_files),
        "skillpack_count": len(discovered_skillpacks),
        "kb_file_count": len(kb_files_written),
        "kb_files": kb_files_written,
        "langs": dict(sorted(total_lang_counts.items())),
        "regions": dict(sorted(total_region_counts.items())),
        "bundles": [
            {
                "id": b,
                "title": BUNDLE_META[b]["title"],
                "description": BUNDLE_META[b]["description"],
                "doc_file": f"en/{b}.jsonl",
                "links_file": f"en/{b}.links.jsonl",
                "doc_count": len(bundle_docs[b]),
                "intra_edge_count": len(intra_edges[b]),
                "source_packs": sorted(bundle_source_packs[b]),
                "skillpacks": sorted(bundle_skillpacks[b]),
                "langs": dict(sorted(lang_counts[b].items())),
                "regions": dict(sorted(region_counts[b].items())),
            }
            for b in BUNDLE_ORDER
        ],
    }

    (out_sp / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 8. Optional deterministic tar.gz packaging.
    if output_tar is not None:
        output_tar = Path(output_tar).resolve()
        output_tar.parent.mkdir(parents=True, exist_ok=True)
        files_to_pack: List[Path] = []
        for sub in ("coproc_kb", "skillpacks"):
            root_sub = out_dir / sub
            for p in sorted(root_sub.rglob("*")):
                if p.is_file() and not p.is_symlink():
                    files_to_pack.append(p)
        tmp_tar = output_tar.with_suffix(".tmp.gz")
        with tmp_tar.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=9, mtime=0) as gz_fh:
                with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.GNU_FORMAT) as tf:
                    for p in files_to_pack:
                        arcname = p.relative_to(out_dir).as_posix()
                        data = p.read_bytes()
                        ti = tarfile.TarInfo(name=arcname)
                        ti.size = len(data)
                        ti.mtime = 0
                        ti.uid = 0
                        ti.gid = 0
                        ti.uname = ""
                        ti.gname = ""
                        ti.mode = 0o644
                        tf.addfile(ti, io.BytesIO(data))
        os.replace(tmp_tar, output_tar)
        manifest["tar_path"] = str(output_tar)
        manifest["tar_bytes"] = output_tar.stat().st_size

    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compile Radiance Omni 85 modular KB packs into 5 cohesive domain bundles.",
    )
    ap.add_argument("--kb-src", type=Path, required=True, help="Source coproc_kb/ directory (85 modular packs).")
    ap.add_argument("--skillpacks-src", type=Path, required=True, help="Source skillpacks/ directory.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory receiving coproc_kb/ and skillpacks/.")
    ap.add_argument("--output-tar", type=Path, default=None, help="Optional deterministic omni_kb_bundle.tar.gz path.")
    ap.add_argument("--expect-docs", type=int, default=38406, help="Fail if total unique docs differs (0 disables).")
    ap.add_argument("--expect-edges", type=int, default=84814, help="Fail if total unique edges differs (0 disables).")
    args = ap.parse_args(argv)

    summary = consolidate_kb(
        args.kb_src,
        args.skillpacks_src,
        args.out_dir,
        output_tar=args.output_tar,
    )

    if args.expect_docs and summary["total_docs"] != args.expect_docs:
        print(
            f"ERROR: doc count mismatch: got {summary['total_docs']}, expected {args.expect_docs}",
            file=sys.stderr,
        )
        return 2
    if args.expect_edges and summary["total_edges"] != args.expect_edges:
        print(
            f"ERROR: edge count mismatch: got {summary['total_edges']}, expected {args.expect_edges}",
            file=sys.stderr,
        )
        return 2

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
