# Mandatory Execution Policy — No Unilateral Scope Reduction

The frozen production architecture limits implementation changes only.  It does
not permit reducing experimental coverage.  Every requested experiment family
and every checkpoint in the supervisor-approved final nine-checkpoint matrix is
an execution target.

- Attempt Qwen2.5 0.5B, 1.5B, 3B, 7B, 14B, and 32B plus Llama 3.2 1B,
  Llama 3.2 3B, and Llama 3.1 8B; context through 8192 tokens, generation
  through 256 tokens, concurrency through 16, token budget through 2048,
  exposed outstanding limits through 32, all requested transaction sizes, and
  the Single versus Split R/W comparison.
- Qwen2.5 72B and Llama 3.1 70B are supervisor-approved scope exclusions.
  They are not experimental failures and must not be downloaded, converted,
  configured, or executed.
- A runner default, prior absence of testing, cost, expected outcome, or a
  missing local checkpoint is not an unsupported condition.
- For each unexecuted target, retain either its execution/preflight evidence or
  a concrete semantic incompatibility, reproducible resource failure, or
  documented interface restriction.
- Missing checkpoints are acquisition dependencies.  Their download requires
  explicit supervisor approval; while awaiting that approval, continue every
  feasible independent experiment.
- Production source remains frozen.  Experiment runners may configure existing
  supported APIs, streamline logging, checkpoint results incrementally, and
  choose execution order, but may not change the research objectives.
- No major target may be permanently dropped without reporting the exact
  configuration, evidence, blocker, alternatives attempted, proposed reduction,
  and scientific consequence for supervisor approval.

This policy applies to every STEP 11g artifact and completion table.
