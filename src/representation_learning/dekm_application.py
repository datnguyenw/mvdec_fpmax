"""Train DEKM on an application table and export one study bundle per seed.

The network is the small tabular one (``DEKM_TABULAR_PROTOCOL_ID``) with the modern
deterministic runtime; the input is the application CSV scaled as the study config
says, so DEKM and every study arm see the same table. Application data has no
labels, so training logs ACC/NMI as NaN.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pipeline.public_artifacts import restore_original_order, write_public_frame
from pipeline.study_config import (
    DEFAULT_STUDY_CONFIG_PATH,
    PROJECT_DIR,
    load_study_config,
)
from pipeline.study_data import (
    file_sha256,
    load_application_frame,
    write_application_dekm_bundle,
)
from representation_learning.DEKM_dense import (
    build_model,
    enable_tensorflow_determinism,
    import_tensorflow,
    prepare_run_directory,
    pretrain,
    run_refinement,
    runtime_metadata,
    write_json,
)
from representation_learning.dekm_protocol import (
    DEKM_TABULAR_PROTOCOL_ID,
    NO_INPUT_NORMALIZATION,
    DekmConfig,
    config_hash,
    hidden_units,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="An entry of data.dekm.applications.")
    parser.add_argument("--config", type=Path, default=DEFAULT_STUDY_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pretrain-epochs", type=int, default=200)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs < 1 or args.seed < 0:
        raise ValueError("--runs must be at least 1 and --seed non-negative.")
    study = load_study_config(args.config)
    if args.dataset not in study.dekm.applications:
        msg = f"{args.dataset!r} is not in data.dekm.applications."
        raise ValueError(msg)
    spec = study.applications[args.dataset]
    csv_path = PROJECT_DIR / spec.csv_path
    reference = load_application_frame(csv_path, spec.scaling)
    source_sha256 = file_sha256(csv_path)
    features = reference.to_numpy(dtype=np.float32)
    config = DekmConfig(
        protocol_id=DEKM_TABULAR_PROTOCOL_ID,
        input_normalization=NO_INPUT_NORMALIZATION,
        pretrain_epochs=args.pretrain_epochs,
        latent_dim=study.dekm.application_latent_dim,
    )
    config.validate()

    tf = import_tensorflow()
    enable_tensorflow_determinism(tf)
    runtime = runtime_metadata(tf, config.deterministic_runtime)
    print(json.dumps(runtime, indent=2))
    if args.require_gpu and not runtime["gpu_devices"]:
        raise RuntimeError("--require-gpu was set, but TensorFlow found no GPU.")

    study_name = f"dekm_{args.dataset}"
    run_root = args.output_dir / "dekm_runs" / args.dataset / config_hash(config)[:12]
    bundle_dir = args.output_dir / "dekm_bundles"
    for seed in range(args.seed, args.seed + args.runs):
        run_dir = run_root / f"seed_{seed}"
        if not prepare_run_directory(run_dir, args.force):
            continue
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        started = time.time()
        row_indices = tf.random.shuffle(
            np.arange(len(features), dtype=int), seed=seed
        ).numpy()
        model = build_model(
            tf,
            features.shape[1],
            config.latent_dim,
            config.kernel_initializer,
            hidden_units(config.protocol_id),
        )
        pretrain(
            tf,
            model,
            features[row_indices],
            config,
            seed,
            run_dir / "pretrain.weights.h5",
        )
        result = run_refinement(
            tf, model, features[row_indices], None, spec.n_clusters, config, seed
        )
        embedding = restore_original_order(result.embedding, row_indices)
        labels = restore_original_order(result.labels, row_indices)
        bundle = write_application_dekm_bundle(
            bundle_dir
            / study.dekm.bundle_name(
                study_name, seed - study.dekm.embedding_seed_offset
            ),
            args.dataset,
            embedding,
            reference,
            spec.n_clusters,
            source_sha256,
            seed,
        )
        write_public_frame(result.training_log, run_dir / "training_log.csv")
        cluster_sizes = np.bincount(labels, minlength=spec.n_clusters).astype(int)
        write_json(
            run_dir / "manifest.json",
            {
                "schema_version": 1,
                "status": "complete",
                "dataset": args.dataset,
                "method": "DEKM",
                "protocol_id": config.protocol_id,
                "protocol_contract": config.contract(),
                "config": asdict(config),
                "config_hash": config_hash(config),
                "scaling": spec.scaling,
                "seed": seed,
                "source_sha256": source_sha256,
                "n_samples": len(features),
                "n_features": int(features.shape[1]),
                "n_clusters": spec.n_clusters,
                "cluster_sizes": cluster_sizes.tolist(),
                "steps_completed": result.steps_completed,
                "refreshes_completed": result.refreshes_completed,
                "stop_reason": result.stop_reason,
                "fit_time_seconds": time.time() - started,
                "runtime": runtime,
                "bundle": bundle.name,
                "bundle_sha256": file_sha256(bundle),
            },
        )
        print(
            f"complete dataset={args.dataset} seed={seed} "
            f"sizes={cluster_sizes.tolist()} "
            f"steps={result.steps_completed} stop={result.stop_reason}",
            flush=True,
        )


if __name__ == "__main__":
    main()
