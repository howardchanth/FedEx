def _patch_practitioner_dataset_samplers() -> None:
    yale_names = (
        "hugging_face_yale_ner",
        "hugging_face_yale_re",
        "hugging_face_yale_mix",
    )
    fallback_candidates = (
        "hugging_face_text",
        "text",
        "json",
        "hugging_face_dataset",
        "hugging_face_classification",
    )
    try:
        import distributed_learning_simulation.practitioner as dls_practitioner
    except Exception:
        return

    alias_targets = yale_names + fallback_candidates

    def _get_fallback_name(sampler: dict) -> str | None:
        fallback_name = next(
            (name for name in fallback_candidates if name in sampler), None
        )
        if fallback_name is None and sampler:
            fallback_name = next(iter(sampler.keys()))
        return fallback_name

    def _inject_aliases(instance) -> None:
        sampler = getattr(instance, "_dataset_sampler", None)
        if not isinstance(sampler, dict):
            return
        fallback_name = _get_fallback_name(sampler)
        if fallback_name is None:
            return
        for alias_name in alias_targets:
            if alias_name not in sampler:
                sampler[alias_name] = sampler[fallback_name]

    for attr_name in dir(dls_practitioner):
        cls = getattr(dls_practitioner, attr_name, None)
        if not isinstance(cls, type):
            continue
        if getattr(cls, "_yale_sampler_alias_patched", False):
            continue
        create_dataset_collection = getattr(cls, "create_dataset_collection", None)
        if not callable(create_dataset_collection):
            continue

        original_create_dataset_collection = create_dataset_collection

        def _make_patched_create_dataset_collection(fun):
            def _patched_create_dataset_collection(self, *args, **kwargs):
                _inject_aliases(self)
                try:
                    return fun(self, *args, **kwargs)
                except KeyError as e:
                    missing_key = e.args[0] if e.args else None
                    sampler = getattr(self, "_dataset_sampler", None)
                    fallback_name = (
                        _get_fallback_name(sampler) if isinstance(sampler, dict) else None
                    )
                    if (
                        isinstance(missing_key, str)
                        and isinstance(sampler, dict)
                        and missing_key not in sampler
                        and fallback_name is not None
                    ):
                        sampler[missing_key] = sampler[fallback_name]
                        return fun(self, *args, **kwargs)
                    if missing_key in yale_names:
                        _inject_aliases(self)
                        return fun(self, *args, **kwargs)
                    raise

            return _patched_create_dataset_collection

        setattr(
            cls,
            "create_dataset_collection",
            _make_patched_create_dataset_collection(original_create_dataset_collection),
        )
        setattr(cls, "_yale_sampler_alias_patched", True)


_patch_practitioner_dataset_samplers()
