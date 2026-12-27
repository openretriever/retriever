"""
06_rule_live_and_recorded.py - One rule, live and on a recording

Write a limit on the grip force once. Sample it while readings arrive, then
check it on three recorded episodes. Two of them have a lost reading.

Run:
  pixi run python -m examples.tutorial.i_stream_programs.06_rule_live_and_recorded
"""

from math import nan

from retriever import Behavior
from retriever.temporal import always, evaluate_batch, input_signal

TIMES = [0.0, 0.1, 0.2]


def gentle(force):
    return always(force <= 5.0)


def main() -> None:
    print("=== Live: the verdict so far ===")
    readings = [3.0, 4.0, 8.0]
    rule = gentle(Behavior.sampled(TIMES, readings))
    for t, force in zip(TIMES, readings, strict=True):
        print(f"  t={t:.1f}s force={force:.1f} N gentle={rule.at(t)}")

    print("=== Recorded: one verdict for each episode ===")
    episodes = [
        [3.0, 4.0, 4.5],
        [3.0, nan, 4.5],  # The lost reading could be above 5 N.
        [3.0, nan, 8.0],  # The last reading breaks the rule in any case.
    ]
    result = evaluate_batch(gentle(input_signal("force")), {"force": episodes}, TIMES)
    names = {True: "pass", False: "fail", None: "unknown"}
    for episode, verdict in zip(episodes, result.overall_verdict.tolist(), strict=True):
        print(f"  {episode} -> {names[verdict]}")


if __name__ == "__main__":
    main()
