"""Compare one model/operator combination against an independently trained native control."""

from mmctr.analysis.common import execute, parser_for
from mmctr.core import ContractError

METHODS = ("cat", "dmf", "dta", "fq-former", "lmf", "maf", "mtfn", "simcen", "src")


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--operator-config", help="optional fusion-only YAML settings")
    args = parser.parse_args(argv)
    from mmctr.config import load_yaml_mapping
    from mmctr.models.common.registry import model_spec
    from .operators import validate_fusion_setting
    from .trainer import attach

    try:
        validate_fusion_setting(model_spec(args.model).name, args.method)
    except ContractError as error:
        parser.error(str(error))
    config = load_yaml_mapping(args.operator_config) if args.operator_config else {}
    execute(args, "fusion", {"method": args.method, "operator_config": config}, attach)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
