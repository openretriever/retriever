# Retriever Design Principles: Conciseness & Simplicity

> *“Make Retriever concise, easy to use, elegant, and simple.”* — Linfeng Zhao

## Core Goals

1. **Zero Unnecessary Abstraction:** Keep APIs direct, readable, and focused on robot control timing, stream composition, and replay. Avoid over-engineering, verbose wrapper layers, or hidden complexity.
2. **Ergonomic Composition:** Stream expressions and simulator bindings should read like natural dataflow declarations.
3. **Slim & Transparent Core:** Keep core dependencies minimal (`packaging>=23`) and optional integrations (Arrow, Dora, JAX, Vision) cleanly lazy-loaded.
4. **Informative, High-Signal Tests:** Ensure tests are concise, parametrized, and verify real runtime invariants with clear assertion failure messages.
