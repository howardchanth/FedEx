"""Prepare dynamically supplied validation data before Trainer.evaluate()."""
from __future__ import annotations

def prepare_sft_validation_dataset(trainer, dataset):
    columns = set(getattr(dataset, "column_names", ()))
    if "input_ids" in columns:
        return dataset
    if not {"prompt", "completion"}.issubset(columns):
        raise ValueError("SFT validation requires tokenized inputs or prompt/completion columns")
    prepare = getattr(trainer, "_prepare_dataset", None)
    if not callable(prepare):
        raise RuntimeError("SFTTrainer has no compatible validation preparation API")
    prepared = prepare(
        dataset=dataset,
        processing_class=trainer.processing_class,
        args=trainer.args,
        packing=False,
        formatting_func=None,
        dataset_name="server_validation",
    )
    if "input_ids" not in prepared.column_names:
        raise RuntimeError("SFT validation preprocessing did not produce input_ids")
    return prepared
