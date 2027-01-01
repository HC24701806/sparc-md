import logging
import os
import sys
import uuid
from typing import Mapping, Optional

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs, parse_sys_args

from runner.train import AF3Trainer


def _pop_arg(name: str) -> Optional[str]:
    """Pull --<name> <value> or --<name>=<value> out of sys.argv, returning the value."""
    for i, arg in enumerate(sys.argv[1:], start=1):
        if arg == f"--{name}" and i + 1 < len(sys.argv):
            value = sys.argv.pop(i + 1)
            sys.argv.pop(i)
            return value
        if arg.startswith(f"--{name}="):
            sys.argv.pop(i)
            return arg.split("=", 1)[1]
    return None


def main() -> None:
    raw_eval_limit = _pop_arg("eval_limit")
    eval_limit = int(raw_eval_limit) if raw_eval_limit is not None else None

    log_format = (
        "%(asctime)s,%(msecs)-3d %(levelname)-8s "
        "[%(filename)s:%(lineno)s %(funcName)s] %(message)s"
    )
    logging.basicConfig(
        format=log_format,
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="w",
    )
    configs_base["triangle_attention"] = os.environ.get(
        "TRIANGLE_ATTENTION", "cuequivariance"
    )
    configs_base["triangle_multiplicative"] = os.environ.get(
        "TRIANGLE_MULTIPLICATIVE", "cuequivariance"
    )
    arg_str = parse_sys_args()
    configs = {**configs_base, **{"data": data_configs}}
    configs = parse_configs(configs, arg_str=arg_str, fill_required_with_null=True)
    model_name = configs.model_name

    base_configs = {**configs_base, **{"data": data_configs}}
    model_specific_configs = model_configs[model_name]

    def deep_update(d, u):
        for k, v in u.items():
            if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
                deep_update(d[k], v)
            else:
                d[k] = v
        return d

    deep_update(base_configs, model_specific_configs)
    configs = parse_configs(
        configs=base_configs, arg_str=arg_str, fill_required_with_null=True
    )

    with configs.unlocked():
        configs.eval_only = True

    trainer = AF3Trainer(configs)

    trainer.model.eval()
    df = trainer.evaluate(eval_limit=eval_limit)
    if df is not None:
        out_csv = os.path.join(trainer.run_dir, "eval_metrics.csv")
        if os.path.exists(out_csv):
            out_csv = os.path.join(trainer.run_dir, f"eval_metrics_{uuid.uuid4().hex}.csv")
        with open(out_csv, "x") as output:
            df.to_csv(output)
        print(f"Saved eval metrics to {out_csv}")


if __name__ == "__main__":
    main()
