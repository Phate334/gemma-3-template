# Test Coverage and Results Report

Updated: 2026-03-18

## 1. How to Run

```bash
LLM_BASE_URL=http://localhost:8080/v1 pytest -m integration -v
```

## 2. Latest Result Summary

- Total tests: 14
- Passed: 14
- Failed: 0
- Errors: 0
- Skipped: 0
- Total time: 3.47s

## 3. Current Test Scope

### A. General QA (Chat Completions + Responses)

Source file: `tests/test_general_qa_integration.py`

| Test case | API | Coverage | Result |
| --- | --- | --- | --- |
| `test_chat_completions_short_factual_answer` | Chat Completions | Asks for the capital of France and verifies concise output containing Paris | PASS |
| `test_chat_completions_rewrite_to_positive` | Chat Completions | Rewrites a negative sentence into a short positive sentence | PASS |
| `test_chat_completions_streaming` | Chat Completions | Uses streaming for a factual question and validates accumulated chunks | PASS |
| `test_responses_short_factual_answer` | Responses | Asks for the capital of France and validates `output_text` | PASS |
| `test_responses_rewrite_to_positive` | Responses | Uses `instructions + input` to perform positive rewriting | PASS |
| `test_responses_streaming` | Responses | Accumulates text via `response.output_text.delta` streaming events | PASS |

### B. Function Calling (Chat Completions + Responses)

Source file: `tests/test_function_calling_integration.py`

| Test case | API | Coverage | Result |
| --- | --- | --- | --- |
| `test_function_calling_add_numbers` | Chat Completions | Triggers `add_numbers`, validates arguments, then verifies final answer in a follow-up turn | PASS |
| `test_function_calling_check_even_odd` | Chat Completions | Triggers `is_even`, validates arguments, then verifies final judgment in a follow-up turn | PASS |
| `test_chat_completions_streaming` | Chat Completions | Collects streamed tool call name/arguments and validates JSON arguments | PASS |
| `test_responses_add_numbers` | Responses | Validates Responses tool-call item and arguments for `add_numbers` | PASS |
| `test_responses_check_even_odd` | Responses | Validates Responses tool-call item and arguments for `is_even`, then verifies final answer | PASS |
| `test_responses_streaming` | Responses | Parses `response.output_item.done` streaming events and validates function call payload | PASS |

### C. Image Understanding (Chat Completions)

Source file: `tests/test_image_integration.py`

| Test case | API | Coverage | Result |
| --- | --- | --- | --- |
| `test_chat_completions_identify_main_subject` | Chat Completions | Sends a base64 image and identifies the main animal (dog/canine) | PASS |
| `test_chat_completions_simple_visual_question` | Chat Completions | Sends an image and answers a one-word visual classification: indoor/outdoor/unsure | PASS |

## 4. Currently Excluded Cases

- Responses image tests
- Responses image + function calling tests
- Chat Completions image + function calling tests

## 5. Notes

- Integration tests are executed with the OpenAI Python client.
- The current test model is **gemma 3 4b qat**.
- In `tests/conftest.py`, Chat and Responses use separate call paths:
  - Chat: `chat_client.chat.completions.create(...)`
  - Responses: `responses_client.responses.create(...)`
- Image tests use `tests/test.jpg`, converted to a data URL in the test module.
