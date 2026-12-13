# Security policy

Please report security problems privately through GitHub's
[private vulnerability reporting](https://github.com/spwn-gg/re/security/advisories/new),
not in a public issue.

Things we especially want to hear about:

- a way for a model file, repository or commit message to make respwn run code or write outside
  its working folder;
- respwn sending code or data anywhere other than the configured LLM endpoint;
- any path where an API key could be logged or stored.

Notes for users:

- Only load `.json` model files from others. `.pkl` files are Python pickles and can run code
  when loaded; use them only for models you trained yourself.
- `respwn score` sends the commit message and diff to OpenRouter unless you pass `--no-llm`.
