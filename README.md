# Gemma 3 Chat template implementation

## Background

[llama.cpp PR #18675](https://github.com/ggml-org/llama.cpp/pull/18675) introduced a complete refactoring of the chat template parser architecture ("Autoparser"). As part of this change, **all Minja polyfills were removed** — a functional Jinja template is now required for tool calling and multimodal (image) input to work. Models that relied on built-in polyfills for function calling no longer work out of the box.

To adapt to this change, `gemma-3-fn-call-template.jinja` was added to this project. It extends the base Gemma 3 chat template with proper support for:

- **Function calling** — renders tool definitions and tool call/result messages in the format expected by the Autoparser.
- **Image input** — handles multimodal message content containing image or `media_marker` items via the `<start_of_image>` token.

Use `gemma-3-fn-call-template.jinja` when running Gemma 3 with a llama.cpp build that includes PR #18675 or later (merged March 2026).

---

## Integration test: OpenAI client

Default endpoint:

- `http://localhost:8000/v1`

- If your compose service is on 8080:
  `LLM_BASE_URL=http://localhost:8080/v1 pytest -m integration -v`
