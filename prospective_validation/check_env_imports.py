"""Import check for the GPU-stage and assemble-stage environments (no GPU memory is allocated)."""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / 'stage4_time_series'), str(R / 'independent_january_preparation_v1'), str(R / 'independent_validation_design_20261010'), str(Path(__file__).resolve().parent)]
mode = sys.argv[1]
if mode == 'gpu':
    import torch, sequence_models_v2, cofactor_foundation_finalize_v1, portfolio_runner, bnc_runner
    import chronos, timesfm3
    print('gpu-stage imports ok; torch', torch.__version__, 'cuda available', torch.cuda.is_available())
else:
    import history_baselines_v1, confirmatory_fusion_v1, score_kernel_v2, cofactor_foundation_finalize_v1, portfolio_runner, bnc_runner
    print('assemble-stage imports ok')
