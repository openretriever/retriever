"""
01_behaviors_and_events.py - Behaviors and events

Sample a robot speed at any time and read the discrete events it produces.

Run:
  pixi run python -m examples.tutorial.i_stream_programs.01_behaviors_and_events
"""

from retriever import Behavior, EventStream, event_stream


def main() -> None:
    speed = Behavior.sampled([0.0, 1.0, 2.0], [0.2, 0.8, 0.4])
    limit = Behavior.constant(0.5)
    margin = limit - speed
    over_limit = speed > limit

    print("=== Eager behavior samples ===")
    # Between readings, sampled() keeps the last value.
    for t in (0.5, 1.5, 2.5):
        print(
            f"  t={t:.1f}s speed={speed.at(t):.1f} m/s "
            f"margin={margin.at(t):+.1f} m/s over_limit={over_limit.at(t)}"
        )

    commands: EventStream[str] = event_stream(
        [(0.5, "start"), (1.5, "pause"), (2.0, "resume")]
    )
    pauses = commands.filter(lambda command: command == "pause")
    # hold() turns discrete updates into a value we can sample at any time.
    mode = commands.hold(initial="idle")
    crossings = over_limit.rising()

    print("=== Discrete events ===")
    print(f"  Pauses: {list(pauses.events())}")
    for t, _ in crossings.events():
        print(f"  Upward limit crossing at {t:.1f}s")
    print(f"  Mode at 1.75s: {mode.at(1.75)}")


if __name__ == "__main__":
    main()
