# AI assistance in Weight Studio

In Weight Studio, open **Plan with AI** to draft an editable next-token experiment or **Explain with AI** to interpret an existing comparison. The workbench language setting requests explanations and draft notes in English, Korean, Japanese, Simplified Chinese, or Spanish. The literal prompt, tokens, and continuations keep their original text. You can request experiment examples in any language your checkpoint supports.

For a goal such as “Increase the chance of a polite Korean ending and check an unrelated arithmetic prompt,” ask for a draft, review the raw prompt and short continuation, then import them into the experiment fields. Adjust the examples before running the experiment. If the target contains several tokens, Studio scores the first token in this workflow.

For an explanation, run a comparison first. The assistant can summarize changes in target probability and compare them with the other prompts. It can propose a follow-up test for cases where the effect shows up elsewhere. The displayed probabilities and continuations come from the Weight Studio experiment. The assistant writes its interpretation separately.

## Choose where to send a request

| Provider | Default model | Optional server environment variable |
|---|---|---|
| OpenAI | `gpt-5-mini` | `NWL_ASSISTANT_OPENAI_API_KEY` |
| Anthropic | `claude-haiku-5-5` | `NWL_ASSISTANT_ANTHROPIC_API_KEY` |
| Gemini | `gemini-3.5-flash-lite` | `NWL_ASSISTANT_GEMINI_API_KEY` |
| Local OpenAI-compatible | `qwen2.5:3b` | `NWL_ASSISTANT_LOCAL_ORIGIN`, `NWL_ASSISTANT_LOCAL_MODEL` |

Enter your own compatible text model ID if the default is unavailable on your account. Cloud providers use their official endpoints and accept either the dedicated server-side key or a manually supplied key for the current request. Cloud requests may use account quota or incur charges.

To use a local server, start an OpenAI-compatible inference service such as Ollama with the model installed. Select **Local OpenAI-compatible** and enter the installed model ID. The default request goes to `http://127.0.0.1:11434/v1/chat/completions`. To choose a different port, set `NWL_ASSISTANT_LOCAL_ORIGIN` before starting the workbench, for example `http://127.0.0.1:8080`. The allowed origins use a literal IPv4 or IPv6 loopback address and an explicit port. The local option sends no authorization header. Any further handling by the local service depends on its configuration.

## Review what will be sent

**Preview** builds the exact outbound JSON on the workbench. **Send** uses that JSON and the displayed destination. Preview again after changing a setting, after a send attempt, or after five minutes. The workbench submits each approved attempt once and leaves retries to you.

By default, an explanation includes the measurement method, tensor name, coordinates, current and trial values, and per-context metrics. Enable **Include prompt, token and continuation text** to add the target, prompt text, decoded tokens and any measured continuations. For drafting, the goal you type is part of the request. Review the preview before sending. The workbench masks common credentials, including Hugging Face tokens, along with email addresses, URLs and some local paths. Names, custom identifiers and uncommon secrets can still appear. The destination's handling and retention policy applies.

Enter an assistant API key in its dedicated field. The workbench sends it in the selected provider's authentication header and blocks the request if the key still appears in the reviewed content. You can use every Weight Studio tool without an assistant account.

API references [OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create), [Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create), [Gemini generateContent](https://aistudio.google.com/api-reference/generate-content), and [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility).
