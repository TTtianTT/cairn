# CAIRN

**C**ontext-window **A**gent with **I**terative **R**ewrite and **N**otes

Long-horizon agent using a narrow (4K) context window + sliding-window memory + self-generated skills + outcome-reward RL on Qwen2.5-7B-Instruct.

## Quick start

```bash
pip install uv
uv pip install -e ".[dev]"

# Download ALFWorld data
alfworld-download

# Run smoke test (random policy, 10 episodes)
python scripts/smoke_test.py --n-episodes 10
```

## Phase status

- [x] Phase 0: Infrastructure (env, logger, model loader, skill store)
- [ ] Phase 1: Sliding-window agent
- [ ] Phase 2: SFT on teacher trajectories
- [ ] Phase 3: RLOO training
- [ ] Phase 4: Evaluation suite
