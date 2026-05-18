from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# System prompt (static, ~350 tokens)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an agent solving household tasks in a text game.

CONTEXT WINDOW: You have at most 4096 tokens. Once the window fills, old observations \
are lost forever — you MUST write a memory summary before that happens.

OUTPUT: Every response must be a single JSON block wrapped in <json>...</json>:
{
  "thought": "<chain-of-thought reasoning, ≤150 tokens>",
  "memory_rewrite": null | "<compressed summary of what you know, ≤512 tokens>",
  "skill_write": null | {"name": "...", "description": "...", "body": "..."},
  "skill_call": null | {"name": "...", "args": {}},
  "action": null | {"type": "env_action", "content": "<exact admissible action>"}
}

RULES:
- skill_call and action cannot both be non-null in one step.
- memory_rewrite should SUMMARISE (not copy) history. Use short, dense sentences.
- When writing a skill, prefer REUSABLE sub-task abstractions over task-specific steps.
- Always pick your action from the listed admissible actions (exact wording).
"""

# ---------------------------------------------------------------------------
# Few-shot examples (3 short examples, hand-crafted)
# ---------------------------------------------------------------------------

_EX1 = """\
<example id="1" purpose="memory_rewrite only">
<json>
{
  "thought": "I've explored the kitchen. Now I should compress what I know.",
  "memory_rewrite": "Task: put cooled apple in fridge. Apple found on counter. Fridge is in kitchen east wall. I tried: go to kitchen, look. Next: pick up apple.",
  "skill_write": null,
  "skill_call": null,
  "action": null
}
</json>
</example>"""

_EX2 = """\
<example id="2" purpose="skill_write then action">
<json>
{
  "thought": "Picking up an object is a recurring step. I'll save a skill.",
  "memory_rewrite": null,
  "skill_write": {
    "name": "pick_up_object",
    "description": "Pick up a named object that is in the current room.",
    "body": "Look around to confirm the object is here. Then use 'take <object>' or 'pick up <object>'. If not present, move to the last known location."
  },
  "skill_call": null,
  "action": {"type": "env_action", "content": "take apple 1"}
}
</json>
</example>"""

_EX3 = """\
<example id="3" purpose="plain action">
<json>
{
  "thought": "I need to go to the fridge to cool the apple.",
  "memory_rewrite": null,
  "skill_write": null,
  "skill_call": null,
  "action": {"type": "env_action", "content": "go to fridge 1"}
}
</json>
</example>"""

FEW_SHOT: list[str] = [_EX1, _EX2, _EX3]

# ---------------------------------------------------------------------------
# Rewrite prompt (plain text only, no JSON)
# ---------------------------------------------------------------------------

REWRITE_PROMPT_TEMPLATE = """\
{system}

Your context window is almost full. Write a COMPRESSED MEMORY SUMMARY.

Rules:
- Plain text only. NO JSON. NO schema.
- Maximum 512 tokens.
- Capture: task goal, objects found and their locations, actions tried, current state.
- Use short dense sentences. Do NOT copy observation text verbatim.

CURRENT MEMORY:
{memory}

RECENT HISTORY:
{history}

Write the new memory summary now:"""

# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


@dataclass
class HistoryRecord:
    obs_text: str
    action: str
    step: int


def _render_skill_index(skills: list) -> str:
    """Render top-k skills as a compact index string."""
    if not skills:
        return "(no skills yet)"
    lines = []
    for s in skills:
        lines.append(f"- {s.name}: {s.description}")
    return "\n".join(lines)


def _render_history(history: list[HistoryRecord]) -> str:
    parts = []
    for rec in history:
        parts.append(f"Step {rec.step} obs: {rec.obs_text.strip()}")
        if rec.action:
            parts.append(f"Step {rec.step} action: {rec.action}")
    return "\n".join(parts)


def build_prompt(
    memory: str,
    skill_index: list,  # list[Skill] from SkillStore.list_top()
    history: list[HistoryRecord],
    obs: dict,  # AlfworldEnv obs dict
) -> str:
    """Assemble the full prompt for one agent step."""
    few_shot_block = "\n".join(FEW_SHOT)
    skill_block = _render_skill_index(skill_index)
    memory_block = memory.strip() if memory else "(empty)"
    history_block = _render_history(history)
    admissible = obs.get("admissible_actions", [])
    admissible_block = "\n".join(f"  - {a}" for a in admissible)
    current_obs = obs.get("text", "").strip()

    return (
        SYSTEM_PROMPT
        + "\n"
        + few_shot_block
        + "\n\n--- SKILL INDEX (top skills) ---\n"
        + skill_block
        + "\n\n--- MEMORY ---\n"
        + memory_block
        + "\n\n--- RECENT HISTORY ---\n"
        + history_block
        + "\n\n--- CURRENT OBSERVATION ---\n"
        + current_obs
        + "\n\nAdmissible actions:\n"
        + admissible_block
        + "\n\nNow respond with <json>...</json>:"
    )


def build_rewrite_prompt(memory: str, history: list[HistoryRecord]) -> str:
    """Prompt used during forced window rewrite."""
    return REWRITE_PROMPT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        memory=memory.strip() if memory else "(empty)",
        history=_render_history(history),
    )
