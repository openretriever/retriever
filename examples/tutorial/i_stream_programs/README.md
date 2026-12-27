# I. Stream Programs

Define a rule over timestamped robot readings, then evaluate it live or on a
recording. Run the examples from the repository root in this order.

| Example | What it shows | Expected output |
| --- | --- | --- |
| [Behaviors and events](01_behaviors_and_events.py) | Sample a value at any time and compose timestamped events. | [Console](../expected_outputs/041_behaviors_and_events.md) |
| [Live step program](02_step_program_live.py) | Compile a rule once, advance it one tick at a time, and read first-tick diagnostics with Torch. | [Console](../expected_outputs/042_step_program_live.md) |
| [Replay and parity](03_replay_and_parity.py) | Replay recorded readings and compare with eager sampling. | [Console](../expected_outputs/043_replay_and_parity.md) |
| [StepFlow in a pipeline](04_step_flow_in_pipeline.py) | Run a safety monitor alongside a simulated robot. | [Console](../expected_outputs/044_step_flow_in_pipeline.md) |
| [Torch batch rows](05_torch_batch_rows.py) | Keep per-robot state as batch rows move, leave, and join. | [Console](../expected_outputs/045_torch_batch_rows.md) |
| [Rule live and recorded](06_rule_live_and_recorded.py) | Write a rule once, sample it live, and check it on recordings with a lost reading. | [Console](../expected_outputs/047_rule_live_and_recorded.md) |

The batch example and the optional first-tick diagnostics use PyTorch on the CPU.
