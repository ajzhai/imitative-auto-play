"""Task registry for policy deployment and delivered replay."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SimTaskSpec:
    """Canonical definition of a deployable sim task."""

    name: str
    env_task: str
    prompt: str
    prompt_zh: str = ""
    scene: str = "hybrid"
    max_chunks: int = 10
    randomize: bool = True
    description: str = ""
    aliases: tuple[str, ...] = ()
    evaluator_name: str | None = None
    evaluator_options: tuple[tuple[str, object], ...] = ()

    def evaluator_kwargs(self) -> dict[str, object]:
        """Return evaluator options as a plain kwargs dict."""

        return dict(self.evaluator_options)


def _normalize_key(value: str) -> str:
    text = value.strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


_TASK_SPECS: tuple[SimTaskSpec, ...] = (
    # Vendored release: only the specs for the bottles / mugs / sweep task families
    # (whose evaluators are included) are kept.
    SimTaskSpec(
        name="throw_plastic_bottles_in_bin",
        env_task="bottles",
        prompt="throw plastic bottles in bin",
        prompt_zh="把塑料瓶扔进垃圾桶",
        description="Throw plastic bottles into the bin.",
        evaluator_name="bottles_in_bin",
        evaluator_options=(("success_count", 2),),
        aliases=(
            "bottles",
            "sim_throw_plastic_bottles_in_bin",
        ),
    ),
    SimTaskSpec(
        name="put_plastic_bottles_in_bin",
        env_task="put_bottles",
        prompt="put the plastic bottles in the bin",
        prompt_zh="把塑料瓶放进垃圾桶",
        description="Put plastic bottles into the bin.",
        evaluator_name="put_bottles_in_bin",
        aliases=(
            "put_bottles",
            "water_bottles",
            "put plastic bottles in bin",
            "put the plastic bottles in the bin",
            "sim_put the plastic bottles in the bin",
            "sim_put_the_plastic_bottles_in_the_bin",
            "sim_put_the_plastic_bottles_in_bin",
        ),
    ),
    SimTaskSpec(
        name="single_bottle_play",
        env_task="single_bottle_play",
        prompt="play with the bottle",
        prompt_zh="玩瓶子",
        description="Open-ended play in the put_bottles scene with one fixed bottle and a fixed green bin.",
        aliases=(
            "sim_single_bottle_play",
            "single_bottle_play",
        ),
    ),
    SimTaskSpec(
        name="single_sweep_play",
        env_task="single_sweep_play",
        prompt="play with the brush and dustpan",
        prompt_zh="玩扫把和簸箕",
        description="Open-ended play in the sweep scene with one paper scrap, a brush and a dustpan, and no bin.",
        aliases=(
            "sim_single_sweep_play",
            "single_sweep_play",
        ),
    ),
    SimTaskSpec(
        name="turn_mug_right_side_up",
        env_task="mug_flip",
        prompt="turn mug right side up",
        prompt_zh="把马克杯翻正",
        evaluator_name="mug_flip_upright",
        aliases=(
            "sim_turn_mug_right_side_up",
            "sim_turn_the_mug_right_side_up",
            "mug_flip",
        ),
    ),
    SimTaskSpec(
        name="turn_one_mug_right_side_up",
        env_task="mug_flip_one",
        prompt="turn the mug right side up",
        # Not the same string as turn_mug_right_side_up's: the VR panel is Chinese-first and
        # identical prompts left operators unable to tell the two mug-flip families apart. Only
        # this one is reworded — the other is in production.
        prompt_zh="把托盘上的那只马克杯翻正",
        evaluator_name="mug_flip_upright",
        description="Single-mug version of turn_mug_right_side_up: the scene is rebuilt with exactly "
                    "one mug, drawn at random from 15 of the 19 variants, on the same randomized tray.",
        aliases=(
            "sim_turn_one_mug_right_side_up",
            "turn one mug right side up",
            # The env task name, as `mug_flip` is one for the four-mug task. Every other spec has
            # name == env_task; without this, make_env(task="mug_flip_one") got no spec at all.
            "mug_flip_one",
        ),
    ),
    SimTaskSpec(
        name="single_mug_play",
        env_task="single_mug_play",
        prompt="play with the mug",
        prompt_zh="玩马克杯",
        randomize=True,
        description="Open-ended play in a single mug_flip scene; only the mug's start position varies.",
        aliases=(
            "sim_single_mug_play",
            "single_mug_play",
        ),
    ),
    SimTaskSpec(
        name="sweep_away_paper_scraps_from_table",
        env_task="sweep",
        prompt="sweep away paper scraps from the table",
        prompt_zh="把桌上的纸屑扫走",
        evaluator_name="sweep_away",
        aliases=("sim_sweep_away_paper_scraps_from_the_table", "sweep"),
    ),
)


_LOOKUP: dict[str, SimTaskSpec] = {}
for _spec in _TASK_SPECS:
    for _alias in {_spec.name, _spec.prompt, *_spec.aliases}:
        _LOOKUP[_normalize_key(_alias)] = _spec


def list_task_specs() -> tuple[SimTaskSpec, ...]:
    """Return all known sim task specs."""

    return _TASK_SPECS


def get_task_spec(name: str) -> SimTaskSpec:
    """Resolve a task spec from a canonical name, alias, or prompt text."""

    key = _normalize_key(name)
    try:
        return _LOOKUP[key]
    except KeyError as exc:
        available = ", ".join(spec.name for spec in _TASK_SPECS)
        raise KeyError(f"Unknown sim task '{name}'. Available: {available}") from exc


def maybe_get_task_spec(name: str | None) -> SimTaskSpec | None:
    """Resolve a task spec if present, otherwise return ``None``."""

    if not name:
        return None
    return _LOOKUP.get(_normalize_key(name))
