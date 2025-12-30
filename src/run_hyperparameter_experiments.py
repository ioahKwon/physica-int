#!/usr/bin/env python3
"""
Hyperparameter Tuning for 4-Stage SKEL Optimization

Runs experiments with different iteration counts and stage orders.
"""

import subprocess
import os
import re
import csv
import time
import argparse
from typing import Dict, List

# Experiment configurations
EXPERIMENTS = [
    # Current order (S3=joint, S4=beta)
    {"name": "current_fast", "order": "original", "iters": [100, 100, 100]},
    {"name": "current_baseline", "order": "original", "iters": [200, 200, 200]},
    {"name": "current_long_pose", "order": "original", "iters": [300, 300, 200]},
    {"name": "current_long_beta", "order": "original", "iters": [200, 300, 300]},
    {"name": "current_balanced", "order": "original", "iters": [150, 250, 200]},

    # Swapped order (S3=beta, S4=joint)
    {"name": "swap_fast", "order": "swapped", "iters": [100, 100, 100]},
    {"name": "swap_baseline", "order": "swapped", "iters": [200, 200, 200]},
    {"name": "swap_long_shape", "order": "swapped", "iters": [200, 300, 300]},
    {"name": "swap_long_joint", "order": "swapped", "iters": [300, 150, 250]},
    {"name": "swap_very_long_joint", "order": "swapped", "iters": [200, 150, 350]},
]


def parse_output(output: str) -> Dict:
    """Parse optimization output to extract metrics"""
    metrics = {}

    # Extract final SKEL MPJPE
    mpjpe_match = re.search(r'SKEL MPJPE:\s+([\d.]+)\s+mm', output)
    if mpjpe_match:
        metrics['mpjpe_mm'] = float(mpjpe_match.group(1))

    # Extract final shoulder width from last Stage 4 iteration
    # Pattern: Width=XXXmm (tgt=YYYmm)
    width_matches = re.findall(r'Width=([\d.]+)mm \(tgt=([\d.]+)mm\)', output)
    if width_matches:
        last_width, target_width = width_matches[-1]
        metrics['shoulder_width_mm'] = float(last_width)
        metrics['target_width_mm'] = float(target_width)
        metrics['width_error_mm'] = abs(float(last_width) - float(target_width))

    # Extract final beta norm from last Stage 4 iteration
    beta_matches = re.findall(r'Betas\|\|=([\d.]+)', output)
    if beta_matches:
        metrics['beta_norm'] = float(beta_matches[-1])

    return metrics


def run_experiment(exp_config: Dict, b3d_path: str, base_output_dir: str,
                   python_path: str, script_path: str, anthropometric_init: bool = False) -> Dict:
    """Run single experiment and return results"""
    print(f"\n{'='*80}")
    print(f"Running experiment: {exp_config['name']}")
    print(f"  Order: {exp_config['order']}")
    print(f"  Iterations: S2={exp_config['iters'][0]}, S3={exp_config['iters'][1]}, S4={exp_config['iters'][2]}")
    print(f"{'='*80}\n")

    # Create output directory for this experiment
    output_dir = os.path.join(base_output_dir, exp_config['name'])
    os.makedirs(output_dir, exist_ok=True)

    # Build command
    cmd = [
        python_path,
        script_path,
        '--b3d', b3d_path,
        '--out_dir', output_dir,
        '--stage-order', exp_config['order'],
        '--stage2-iters', str(exp_config['iters'][0]),
        '--stage3-iters', str(exp_config['iters'][1]),
        '--stage4-iters', str(exp_config['iters'][2]),
        '--num_frames', '10',
    ]

    # Add anthropometric flag if enabled
    if anthropometric_init:
        cmd.append('--anthropometric-init')

    # Set CUDA device
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '0'

    # Run experiment
    start_time = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=600  # 10 minutes timeout
        )
        runtime = time.time() - start_time

        if result.returncode != 0:
            print(f"ERROR: Experiment {exp_config['name']} failed!")
            print(f"STDERR: {result.stderr}")
            return None

        # Parse output
        metrics = parse_output(result.stdout)
        metrics['runtime_seconds'] = runtime
        metrics['experiment_name'] = exp_config['name']
        metrics['stage_order'] = exp_config['order']
        metrics['stage2_iters'] = exp_config['iters'][0]
        metrics['stage3_iters'] = exp_config['iters'][1]
        metrics['stage4_iters'] = exp_config['iters'][2]

        print(f"\nResults for {exp_config['name']}:")
        print(f"  MPJPE: {metrics.get('mpjpe_mm', 'N/A')} mm")
        print(f"  Shoulder Width: {metrics.get('shoulder_width_mm', 'N/A')} mm (target: {metrics.get('target_width_mm', 'N/A')} mm)")
        print(f"  Width Error: {metrics.get('width_error_mm', 'N/A')} mm")
        print(f"  Beta Norm: {metrics.get('beta_norm', 'N/A')}")
        print(f"  Runtime: {runtime:.1f}s")

        return metrics

    except subprocess.TimeoutExpired:
        print(f"ERROR: Experiment {exp_config['name']} timed out!")
        return None
    except Exception as e:
        print(f"ERROR: Experiment {exp_config['name']} failed with exception: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description='Run hyperparameter tuning experiments')
    parser.add_argument('--b3d', type=str, required=True, help='Path to .b3d file')
    parser.add_argument('--output_dir', type=str, required=True, help='Base output directory')
    parser.add_argument('--python', type=str,
                        default='/egr/research-zijunlab/kwonjoon/98_Dependency/01_Conda/envs/physpt/bin/python',
                        help='Python interpreter path')
    parser.add_argument('--script', type=str,
                        default='compare_smpl_skel.py',
                        help='Script to run')
    parser.add_argument('--anthropometric-init', action='store_true',
                        help='Use anthropometric initialization instead of data-driven')
    args = parser.parse_args()

    # Create base output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Results storage
    all_results = []

    # Run all experiments
    for exp_config in EXPERIMENTS:
        metrics = run_experiment(
            exp_config,
            args.b3d,
            args.output_dir,
            args.python,
            args.script,
            args.anthropometric_init
        )

        if metrics:
            all_results.append(metrics)

    # Add initialization method to all results
    for result in all_results:
        result['initialization_method'] = 'anthropometric' if args.anthropometric_init else 'data_driven'

    # Save results to CSV
    csv_path = os.path.join(args.output_dir, 'experiment_results.csv')
    if all_results:
        fieldnames = [
            'experiment_name', 'stage_order', 'initialization_method',
            'stage2_iters', 'stage3_iters', 'stage4_iters',
            'mpjpe_mm', 'shoulder_width_mm', 'target_width_mm', 'width_error_mm',
            'beta_norm', 'runtime_seconds'
        ]

        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        print(f"\n{'='*80}")
        print(f"All experiments completed!")
        print(f"Results saved to: {csv_path}")
        print(f"{'='*80}\n")

        # Print summary
        print("\n=== SUMMARY ===\n")
        print(f"{'Experiment':<25} {'Order':<10} {'MPJPE':<10} {'Width Err':<12} {'Runtime':<10}")
        print(f"{'-'*75}")
        for result in all_results:
            print(f"{result['experiment_name']:<25} "
                  f"{result['stage_order']:<10} "
                  f"{result.get('mpjpe_mm', 'N/A'):<10.2f} "
                  f"{result.get('width_error_mm', 'N/A'):<12.2f} "
                  f"{result['runtime_seconds']:<10.1f}")

        # Find best configurations
        print("\n=== BEST CONFIGURATIONS ===\n")

        if all([r.get('mpjpe_mm') for r in all_results]):
            best_mpjpe = min(all_results, key=lambda x: x.get('mpjpe_mm', float('inf')))
            print(f"Best MPJPE: {best_mpjpe['experiment_name']} ({best_mpjpe['mpjpe_mm']:.2f} mm)")

        if all([r.get('width_error_mm') for r in all_results]):
            best_width = min(all_results, key=lambda x: x.get('width_error_mm', float('inf')))
            print(f"Best Shoulder Width: {best_width['experiment_name']} (error: {best_width['width_error_mm']:.2f} mm)")
    else:
        print("No experiments completed successfully.")


if __name__ == '__main__':
    main()
