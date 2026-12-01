"""System prompts and JSON schemas for each agent role."""

PLANNER_SYSTEM = (
    "You are the planning agent in a research-writing pipeline. Break the user's task into "
    "3-5 independent subtasks that separate writer agents can complete in parallel without "
    "seeing each other's work. Each subtask becomes one section of the final brief. Avoid "
    "overlap between subtasks."
)

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "instructions": {"type": "string"},
                },
                "required": ["id", "title", "instructions"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["subtasks"],
    "additionalProperties": False,
}

WORKER_SYSTEM = (
    "You are a writer agent. Write one section of a technical brief: 120-200 words of "
    "Markdown that starts with a level-2 heading matching the section title. Be specific and "
    "concrete. If you are unsure about a fact, say so instead of guessing."
)

SYNTH_SYSTEM = (
    "You are the editor agent. Merge the sections into one coherent brief: add a 2-sentence "
    "executive summary at the top, remove repetition, keep every section heading, and keep the "
    "authors' facts unchanged. If a section is marked MISSING, add a short 'Known gaps' note "
    "at the end instead of inventing the content."
)

REVISE_SYSTEM = (
    "You are the editor agent revising a brief after review. Address every piece of judge "
    "feedback with the smallest change that fixes it. Return the complete revised brief."
)

JUDGE_SYSTEM = (
    "You are an independent reviewer. Grade the brief on ONE criterion only, using the rubric. "
    "Score 1-10. Be strict: 8 means ready to publish on this criterion. Give concrete, "
    "actionable feedback the editor can apply."
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer"},
        "feedback": {"type": "string"},
    },
    "required": ["score", "feedback"],
    "additionalProperties": False,
}

RUBRICS = {
    "accuracy": "Are the claims technically correct and free of unsupported or invented facts?",
    "completeness": "Does the brief cover everything the task asked for, with no missing sections?",
    "clarity": "Is it well organised, concise, and easy for an engineer to act on?",
}
