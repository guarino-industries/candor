Frozen prompt texts for the agent benchmark (conditions B, C and D)

This folder is for the two Candor prompt texts the agent loop puts before a
task's own system prompt:

  strict.txt   condition B
  calm.txt     conditions C and D

and SHA256SUMS, the SHA-256 of each as sha256sum writes it
("<hash>  strict.txt"; a "*" before the name, an uppercase hash and a BOM
at the start of the file are also accepted). The texts are written and
frozen by the PI; the code does not supply them. Until they are here,
condition B needs --strict-prompt and conditions C and D need
--calm-prompt.

When the prompt a condition needs is not given on the command line,
candor.agent.run reads it from this folder and refuses to run if its hash
differs from SHA256SUMS, if SHA256SUMS lists it twice with different
hashes, or if SHA256SUMS is missing. Only the prompt the condition uses is
read. A prompt file given on the command line is used as given.

The agent's log holds only the SHA-256 of the full system prompt it was
sent (system_prompt_sha256), never the text. The run record keeps the same
hash and the condition. This keeps the prompt text out of the log; it does
not fully hide the condition from a log reader: under A and E the hash
covers only the task's own system prompt (or is absent when the task has
none), logs of D and E can hold send-backs, and once the texts are
published anyone can hash them and match the hash. A frozen prompt file is
hashed as stored (a BOM, if any, is part of the hashed bytes).

MIT License, Guarino Industries LLC.
