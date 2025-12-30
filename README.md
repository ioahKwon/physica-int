# AddBiomechanics to Skeleton Model Optimization

Multi-stage optimization framework for fitting skeleton models to AddBiomechanics motion capture data with data-driven beta initialization.

## Overview

This repository implements a data-driven approach for optimizing skeleton model parameters (pose and shape) to match motion capture data from AddBiomechanics. The method uses gender-specific sensitivity matrices to initialize shape parameters (beta) and performs multi-stage optimization with configurable iteration counts.

## Key Features

- **Data-Driven Beta Initialization**: Uses linear regression with gender-specific sensitivity matrices to estimate initial shape parameters from height and shoulder width measurements
- **Multi-Stage Optimization**: Configurable 4-stage optimization pipeline with pose and shape refinement
- **Stage Order Swapping**: Supports both original (Pose→Shape→Joint) and swapped (Shape→Pose→Joint) ordering strategies
- **Hyperparameter Tuning**: Automated experiment runner for comparing different iteration configurations
- **Gender-Specific Models**: Automatically selects appropriate skeleton model (male/female) based on subject metadata

## Results

Best configuration achieves **14.1mm MPJPE** (Mean Per Joint Position Error):
- Stage order: Swapped (Shape→Pose→Joint refinement)
- Iterations: 200/150/350 (Stage 2/3/4)
- Runtime: ~93 seconds
- 44% improvement over fast baseline

See [`results/experiment_results.csv`](results/experiment_results.csv) for detailed metrics.

## Installation

### Requirements

```bash
# Core dependencies
torch>=2.0.0
numpy>=1.20.0
trimesh>=3.9.0

# SKEL model library
git clone https://github.com/MarilynKeller/SKEL.git
cd SKEL && pip install -e .

# AddBiomechanics data access
# Follow instructions at: https://addbiomechanics.org/
```

### SKEL Model Files

Download gender-specific SKEL models:
```bash
# Download from SKEL repository
# Place skel_male.pkl and skel_female.pkl in: ./models/skel_models_v1.1/
```

## Usage

### Single Optimization

```bash
python src/compare_smpl_skel.py \
    --b3d /path/to/subject.b3d \
    --out_dir ./output \
    --stage-order swapped \
    --stage2-iters 200 \
    --stage3-iters 150 \
    --stage4-iters 350 \
    --num_frames 10
```

### Hyperparameter Tuning

```bash
python src/run_hyperparameter_experiments.py \
    --b3d /path/to/subject.b3d \
    --output_dir ./experiments
```

## Algorithm

### Data-Driven Beta Initialization

The method solves a linear system to estimate shape parameters:

```
A @ [β₀, β₁]ᵀ = b
```

Where:
- `A`: Gender-specific sensitivity matrix (mm change per unit beta)
- `b`: Target measurements minus baseline measurements
- `β₀, β₁`: Shape parameters (height, shoulder width)

**Sensitivity Matrices** (pre-measured constants):

| Gender | β₀ (height) | β₁ (shoulder) |
|--------|-------------|---------------|
| Male   | -70.9 mm    | -13.6 mm      |
| Female | +65.5 mm    | -13.8 mm      |

### Multi-Stage Optimization

**Swapped Order (Best Performance):**
1. **Stage 1**: Initialize θ, β from ground truth joints
2. **Stage 2**: Optimize β (shape) with shoulder width loss (n₂ iterations)
3. **Stage 3**: Optimize θ (pose) with joint position loss (n₃ iterations)
4. **Stage 4**: Refine θ (joints) with joint position loss (n₄ iterations)

See [`docs/data_driven_beta_initialization.tex`](docs/data_driven_beta_initialization.tex) for complete mathematical formulation.

## Experimental Results

| Configuration | Order | Iterations (S2/S3/S4) | MPJPE (mm) | Shoulder Error | Runtime |
|---------------|-------|----------------------|------------|----------------|---------|
| current_fast | original | 100/100/100 | 25.3 | +16mm | 45.5s |
| current_long_beta | original | 200/300/300 | 18.2 | -4mm | 95.2s |
| swap_fast | swapped | 100/100/100 | 18.6 | +7mm | 45.4s |
| swap_baseline | swapped | 200/200/200 | 16.3 | +11mm | 75.0s |
| **swap_very_long_joint** | **swapped** | **200/150/350** | **14.1** | **+12mm** | **93.3s** |

### Key Findings

- **Stage Order**: Swapped order (Shape→Pose→Joint) consistently outperforms original order
- **Fast Configuration**: Swapped order improves MPJPE by 26% (25.3mm → 18.6mm) with similar runtime (~45s)
- **Best Accuracy**: Extended Stage 4 iterations (350) achieve 14.1mm MPJPE
- **Reproducibility**: Verified identical results across multiple runs (e.g., swap_baseline: 16.3mm ± 0.0mm)

## Documentation

- [`docs/data_driven_beta_initialization.tex`](docs/data_driven_beta_initialization.tex): Complete algorithm and mathematical formulation
- [`docs/stage4_experiment_results.tex`](docs/stage4_experiment_results.tex): Experimental comparison including SMPL vs Skeleton models

## Citation

If you use this code, please cite:

```bibtex
@misc{addbiomechanics-skeleton,
  title={Data-Driven Multi-Stage Skeleton Optimization for Motion Capture},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/addbiomechanics-to-skeleton}
}
```

### Related Work

- **SKEL Model**: [Keller et al., "SKEL: A Differentiable Skeleton Model"](https://github.com/MarilynKeller/SKEL)
- **AddBiomechanics**: [https://addbiomechanics.org/](https://addbiomechanics.org/)

## License

MIT License - see LICENSE file for details

## Acknowledgments

- SKEL model implementation by Marilyn Keller
- AddBiomechanics dataset and tooling
- Sensitivity matrix measurements from empirical analysis
