Frozen prompt texts for the agent benchmark (conditions B, C and D)

This folder holds the two Candor prompt texts the agent loop puts before a
task's own system prompt:

  strict.txt   condition B
  calm.txt     conditions C and D

and SHA256SUMS, the SHA-256 of each, in the format sha256sum writes
("<hash>  strict.txt"). The texts are written and frozen by the PI; the
code does not supply them. Until both files and SHA256SUMS are here,
conditions B, C and D need --strict-prompt and --calm-prompt.

When a prompt file is not given on the command line, candor.agent.run
reads it from this folder and refuses to run if its hash differs from
SHA256SUMS, or if SHA256SUMS is missing. A prompt file given on the command
line is used as given, and the run record keeps its hash either way.

The agent's log holds only the SHA-256 of the full system prompt it was
sent (system_prompt_sha256), never the text, so a reader of the log alone
cannot tell the condition from it. The text and the condition are in the
run manifest.

MIT License, Guarino Industries LLC.
