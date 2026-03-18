# Gemma 3 Chat template implementation

這個研究專案要不斷反覆地迭代，生成一個穩定可用的 gemma 3 模型 chat template 。

## Integration test: OpenAI client

Default endpoint:

- `http://localhost:8000/v1`

- If your compose service is on 8080:
  `LLM_BASE_URL=http://localhost:8080/v1 pytest -m integration -v`
