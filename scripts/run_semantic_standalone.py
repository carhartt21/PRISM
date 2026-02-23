#!/usr/bin/env python3
"""
Standalone script to run semantic consistency evaluation for models
that already have FID/SSIM/LPIPS/PSNR but are missing semantic data.

Usage:
    CUDA_VISIBLE_DEVICES=2 python scripts/run_semantic_standalone.py \
        --model TSIT \
        --manifest ${AWARE_DATA_ROOT}/GENERATED_IMAGES/TSIT/manifest.csv \
        --stats-dir ${AWARE_DATA_ROOT}/STATS/TSIT \
        --cache-dir /scratch/${USER}/models \
        --batch-size 16
"""
import sys
import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

# Add parent directory to path so we can import semantic_consistency
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from tqdm import tqdm


def load_manifest_pairs_by_domain(manifest_path: str):
    """Load manifest CSV and group pairs by domain."""
    df = pd.read_csv(manifest_path)
    
    # Determine domain column
    domain_col = None
    for col in ['domain_canonical', 'domain', 'target_domain']:
        if col in df.columns:
            domain_col = col
            break
    
    if domain_col is None:
        raise ValueError(f"No domain column found in manifest. Columns: {list(df.columns)}")
    
    print(f"Using domain column: '{domain_col}'")
    print(f"Total rows: {len(df)}")
    
    domains = {}
    for domain_name, group in df.groupby(domain_col):
        pairs = []
        for _, row in group.iterrows():
            gen_path = Path(row['gen_path'])
            orig_path = Path(row['original_path'])
            pairs.append((orig_path, gen_path))
        domains[domain_name] = pairs
    
    for d, p in domains.items():
        print(f"  {d}: {len(p)} pairs")
    
    return domains


def run_semantic_for_domain(domain_name, pairs, evaluator, batch_size=16, show_progress=True):
    """Run semantic consistency evaluation for a single domain."""
    all_results = []
    per_image_scalars = {}
    
    total_batches = (len(pairs) + batch_size - 1) // batch_size
    iterator = range(0, len(pairs), batch_size)
    
    if show_progress:
        iterator = tqdm(iterator, desc=f"Semantic {domain_name}", total=total_batches, leave=True)
    
    for batch_start in iterator:
        batch_pairs = pairs[batch_start:batch_start + batch_size]
        
        batch_results = evaluator.evaluate_pairs_batched(
            batch_pairs,
            batch_size=len(batch_pairs),
        )
        
        for (orig_path, gen_path), result in zip(batch_pairs, batch_results):
            all_results.append(result)
            name = gen_path.stem
            per_image_scalars[name] = {
                "semantic_pixel_accuracy": float(result.get("pixel_accuracy", 0.0)),
                "semantic_mIoU": float(result.get("mIoU", 0.0)),
                "semantic_fw_IoU": float(result.get("fw_IoU", 0.0)),
            }
    
    # Aggregate
    if all_results:
        pixel_accuracies = [r.get("pixel_accuracy", 0.0) for r in all_results]
        mious = [r.get("mIoU", 0.0) for r in all_results]
        fw_ious = [r.get("fw_IoU", 0.0) for r in all_results]
        
        summary = {
            "mean_pixel_accuracy": float(np.mean(pixel_accuracies)),
            "std_pixel_accuracy": float(np.std(pixel_accuracies)),
            "mean_mIoU": float(np.mean(mious)),
            "std_mIoU": float(np.std(mious)),
            "mean_fw_IoU": float(np.mean(fw_ious)),
            "std_fw_IoU": float(np.std(fw_ious)),
            "count": len(all_results),
        }
    else:
        summary = {}
    
    return summary, per_image_scalars


def update_domain_stats(stats_dir, domain_name, semantic_summary, per_image_scalars):
    """Update the domain stats JSON with semantic consistency data."""
    stats_path = Path(stats_dir) / f"{domain_name}_stats.json"
    per_image_path = Path(stats_dir) / f"{domain_name}_per_image.json"
    
    if stats_path.exists():
        with open(stats_path) as f:
            stats = json.load(f)
    else:
        stats = {"domain": domain_name, "metrics": {}}
    
    # Add semantic consistency to metrics
    stats["metrics"]["semantic_consistency"] = semantic_summary
    
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  Updated {stats_path}")
    
    # Update per-image data
    if per_image_path.exists():
        with open(per_image_path) as f:
            per_image = json.load(f)
    else:
        per_image = {}
    
    # Merge semantic data into per-image
    if isinstance(per_image, dict):
        for name, scalars in per_image_scalars.items():
            if name in per_image:
                per_image[name].update(scalars)
            else:
                per_image[name] = scalars
    
    with open(per_image_path, 'w') as f:
        json.dump(per_image, f, indent=2)
    print(f"  Updated {per_image_path}")


def update_results_json(stats_dir, domains_processed):
    """Update the main results.json with semantic data from domain stats."""
    results_path = Path(stats_dir) / "results.json"
    
    if not results_path.exists():
        print(f"  Warning: {results_path} not found, skipping results.json update")
        return
    
    with open(results_path) as f:
        results = json.load(f)
    
    # Add semantic to aggregate_metrics if not present
    agg = results.get("aggregate_metrics", {})
    
    # Compute aggregate semantic across all domains
    all_pa = []
    all_miou = []
    all_fwiou = []
    
    for domain_name in domains_processed:
        stats_path = Path(stats_dir) / f"{domain_name}_stats.json"
        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)
            sem = stats.get("metrics", {}).get("semantic_consistency", {})
            if sem:
                all_pa.append(sem.get("mean_pixel_accuracy", 0))
                all_miou.append(sem.get("mean_mIoU", 0))
                all_fwiou.append(sem.get("mean_fw_IoU", 0))
    
    if all_pa:
        agg["semantic_consistency"] = {
            "mean_pixel_accuracy": float(np.mean(all_pa)),
            "mean_mIoU": float(np.mean(all_miou)),
            "mean_fw_IoU": float(np.mean(all_fwiou)),
            "num_domains": len(all_pa),
        }
        results["aggregate_metrics"] = agg
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Updated {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Run semantic consistency standalone")
    parser.add_argument("--model", required=True, help="Model name (for display)")
    parser.add_argument("--manifest", required=True, help="Path to manifest CSV")
    parser.add_argument("--stats-dir", required=True, help="Path to stats directory")
    parser.add_argument("--cache-dir", default=None, help="HuggingFace model cache directory")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for inference")
    parser.add_argument("--model-variant", default="segformer-b5", help="SegFormer variant")
    parser.add_argument("--domains", nargs="*", default=None, 
                        help="Specific domains to process (default: all)")
    args = parser.parse_args()
    
    print(f"{'='*60}")
    print(f"Semantic Consistency Evaluation - {args.model}")
    print(f"{'='*60}")
    print(f"Manifest: {args.manifest}")
    print(f"Stats Dir: {args.stats_dir}")
    print(f"Model: {args.model_variant}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Device: cuda (GPU {os.environ.get('CUDA_VISIBLE_DEVICES', 'auto')})")
    print()
    
    # Load manifest and group by domain
    domain_pairs = load_manifest_pairs_by_domain(args.manifest)
    
    # Filter domains if specified
    if args.domains:
        domain_pairs = {d: p for d, p in domain_pairs.items() if d in args.domains}
        print(f"Filtered to domains: {list(domain_pairs.keys())}")
    
    # Initialize SegFormer evaluator
    from semantic_consistency import SegFormerEvaluator
    
    SEGFORMER_MODEL_MAP = {
        'segformer-b0': 'nvidia/segformer-b0-finetuned-cityscapes-768-768',
        'segformer-b1': 'nvidia/segformer-b1-finetuned-cityscapes-1024-1024',
        'segformer-b2': 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024',
        'segformer-b3': 'nvidia/segformer-b3-finetuned-cityscapes-1024-1024',
        'segformer-b4': 'nvidia/segformer-b4-finetuned-cityscapes-1024-1024',
        'segformer-b5': 'nvidia/segformer-b5-finetuned-cityscapes-1024-1024',
    }
    
    model_name = SEGFORMER_MODEL_MAP[args.model_variant]
    print(f"\nInitializing {args.model_variant} ({model_name})...")
    
    evaluator = SegFormerEvaluator(
        model_name=model_name, 
        device="cuda", 
        cache_dir=args.cache_dir
    )
    print("Model loaded!\n")
    
    # Process each domain
    domains_processed = []
    total_start = time.time()
    
    for domain_name, pairs in sorted(domain_pairs.items()):
        print(f"\n{'─'*40}")
        print(f"Processing domain: {domain_name} ({len(pairs)} pairs)")
        print(f"{'─'*40}")
        
        domain_start = time.time()
        
        try:
            summary, per_image = run_semantic_for_domain(
                domain_name, pairs, evaluator, 
                batch_size=args.batch_size
            )
            
            elapsed = time.time() - domain_start
            print(f"\n  Results for {domain_name} ({elapsed:.0f}s):")
            print(f"    pixel_accuracy: {summary.get('mean_pixel_accuracy', 0):.4f} ± {summary.get('std_pixel_accuracy', 0):.4f}")
            print(f"    mIoU:           {summary.get('mean_mIoU', 0):.4f} ± {summary.get('std_mIoU', 0):.4f}")
            print(f"    fw_IoU:         {summary.get('mean_fw_IoU', 0):.4f} ± {summary.get('std_fw_IoU', 0):.4f}")
            
            # Update stats files
            update_domain_stats(args.stats_dir, domain_name, summary, per_image)
            domains_processed.append(domain_name)
            
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Update main results.json
    print(f"\n{'='*60}")
    print("Updating results.json...")
    update_results_json(args.stats_dir, domains_processed)
    
    total_elapsed = time.time() - total_start
    print(f"\nDone! Processed {len(domains_processed)}/{len(domain_pairs)} domains in {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
    print(f"Completed at: {datetime.now().strftime('%H:%M:%S')}")


if __name__ == "__main__":
    main()
