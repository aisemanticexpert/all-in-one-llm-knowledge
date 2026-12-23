# Review checklist

Work through the sections in order. Each line is a question; a "no" or "not
sure" becomes a finding or a question to the author.

## 1. Purpose
- Can you say in one sentence what the change is for?
- Does the diff contain only that? Unrelated edits belong in another change.

## 2. Correctness
- Do the tests cover the new behaviour and at least one failure case?
- Edge inputs: empty, one item, very large, missing field, wrong type.
- Are errors handled where they happen, with a message that names the cause?
- Any change to shared state, ordering or concurrency?

## 3. Security
- Any secret, key or password in code, config or test data?
- Is input from users, files or the network validated before use?
- Any new shell command, dynamic code execution or file path built from input?
- Do new dependencies come from a known source, pinned to a version?

## 4. Design
- Is the new code in the place a reader would look for it?
- Does it duplicate something that already exists?
- Are names specific (what it is, not `data`, `helper`, `tmp`)?
- Could it be smaller and still do the job?

## 5. Operations
- Will a failure be visible in logs or metrics?
- Is there a migration, a flag, or a rollback path if this goes wrong?
- Does documentation or the changelog need a line?

## Flags from the script and what to do with them

| Flag | Confirm when | Dismiss when |
|---|---|---|
| no test file touched | behaviour changed | pure rename, comment or config change |
| possible hard-coded secret | the value looks real or is used against a live service | obvious placeholder in a test fixture |
| debug output left in | it prints at runtime in production code | it is the program's intended output |
| TODO or FIXME added | it hides unfinished behaviour | it tracks a follow-up with an owner |
| broad exception handler | it swallows the error | it logs and re-raises |
| large change | the parts can ship separately | generated code or a mechanical rename |
