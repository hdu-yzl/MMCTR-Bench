"""Select one auxiliary alignment objective's coefficient on validation; retain the native model."""

from mmctr.analysis.common import ALIGNMENT_WEIGHTS, execute, parser_for

METHODS = ("kl", "infonce", "cosine", "mmd", "adv")


def attach(trainer, setting):
    from mmctr.core import ContractError
    from .features import AlignmentFeatures
    from .objectives import AlignmentObjective
    from .trainer import attach_alignment

    model = trainer.model
    names = getattr(model, "feature_names", ())
    if "id" not in names or len(names) < 2:
        raise ContractError("alignment requires ID and at least one non-ID modality")
    extract = AlignmentFeatures(model, trainer.data_config[trainer.dataset_name])
    method = {"infonce": "contrastive", "adv": "adversarial"}.get(
        setting["method"], setting["method"]
    )
    objective = AlignmentObjective(method, names, model.projection_dim, setting["weight"])
    attach_alignment(trainer, objective, extract)
    return {
        "interface": "candidate-side, ID-anchored",
        "auxiliary_projections": list(extract.projections),
        "native_backbone": "unchanged",
        "infonce_temperature": 0.07,
    }


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument(
        "--weight",
        choices=ALIGNMENT_WEIGHTS,
        type=float,
        help="fix a coefficient; otherwise search the five paper values",
    )
    args = parser.parse_args(argv)
    weights = [args.weight] if args.weight is not None else ALIGNMENT_WEIGHTS
    execute(args, "alignment", [{"method": args.method, "weight": w} for w in weights], attach)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
