"""Paper-only post-exchange worker caller; production activation remains blocked."""
from __future__ import annotations
import math

from src.fedex_paper_exchange import VERSION, _artifact_dir
from src.fedex_paper_handoff import finalize_paper_correction


def complete_paper_received_result(worker, result):
    if (not getattr(worker, "_ntk_paper_objective", False)
            or worker.worker_id != worker._leader_worker_id):
        return None
    from distributed_learning_simulation.message import ParameterMessage
    if (not isinstance(result, ParameterMessage)
            or result.other_data.get("ntk_paper_objective") is not True
            or result.other_data.get("ntk_paper_objective_version") != VERSION
            or result.other_data.get("ntk_phase") != "federated_round"
            or result.other_data.get("ntk_paper_exchange_status") != "leader_correction_pending"
            or result.other_data.get("ntk_paper_correction_pending") is not True
            or result.other_data.get("ntk_surrogate_update_complete") is not False):
        raise ValueError("received server result is not the paper one-shot correction")
    return complete_paper_leader_phase(worker, getattr(worker, "_paper_leader_replay", None))


def complete_paper_leader_phase(worker, replay):
    if not getattr(worker, "_ntk_paper_objective", False):
        return None
    if worker.round_index != 2:
        raise ValueError("paper leader correction requires the single completed gradient phase")
    if worker.worker_id != worker._leader_worker_id:
        return None
    if getattr(worker, "_awaiting_round_result", False):
        raise ValueError("leader correction cannot precede the server result")
    if replay is None or not replay.sealed or not replay.batch_sha256:
        raise ValueError("leader has no verified original batch replay")
    options = worker.config.algorithm_kwargs
    required = ("ntk_paper_leader_step_size", "ntk_paper_leader_max_steps",
                "ntk_paper_leader_tolerance")
    if any(key not in options for key in required):
        raise ValueError("explicit paper optimizer budget/tolerance required")
    step, steps, tol = (options[key] for key in required)
    if (isinstance(step, bool) or not isinstance(step, (float, int))
            or not math.isfinite(step) or step <= 0 or type(steps) is not int or steps <= 0
            or isinstance(tol, bool) or not isinstance(tol, (float, int))
            or not math.isfinite(tol) or tol <= 0):
        raise ValueError("invalid paper optimizer controls")
    pending = getattr(worker, "_pending_adaptor_parameter", None)
    if not pending:
        raise ValueError("received balanced server point required for final leader handoff")
    artifacts = _artifact_dir()
    # Reconstruct only after all gradients have been received; the earlier
    # clear_sft_trainer moved the previous model to CPU for serialized workers.
    try:
        from src.fedex_paper_rng import prepare_paper_trainer
        trainer = prepare_paper_trainer(worker)
        from src.sft import load_perf_model_state_dict
        model = getattr(trainer, "model_wrapped", None) or trainer.model
        load_perf_model_state_dict(model=model, state_dict=pending, device=worker.trainer.device)
        worker._pending_adaptor_parameter = None
        trainer._ntk_worker_id = worker.worker_id
        final = finalize_paper_correction(
            artifacts.parent, trainer, replay,
            step_size=step, max_steps=steps, tolerance=tol)
        worker._paper_final_adapter = str(final)
        return final
    finally:
        worker.clear_sft_trainer()
