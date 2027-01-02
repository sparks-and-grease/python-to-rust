# Architecture Design: LLM Model Isolation

- **Author:** Archimedes the Architect
- **Repo:** `sparks-and-grease/python-to-rust`
- **Commit:** `2b50103` (main, 2027-01-01)
- **Date:** 2027-01-01
- **Status:** Proposed. PyWrighter writes the implementation.
- **Method:** Read the model, porter, runtime, and runner code, the related tests, and `pyproject.toml`. Every claim is labeled Measured, Inferred, or Guess.

## Goal

Isolate LLM model and provider specifics from the rest of the application. Any model may be decommissioned without notice. Retiring a model, or adding a model or a provider that speaks a supported API, should require editing one data file. Anthropic, Google, and OpenRouter are the next providers to connect.

## Verdict

Make models and providers data, and write one adapter per wire protocol. The rest of the application calls `ChatModel.complete()` and never sees a vendor SDK.

## Current Leaks

1. **Model ids are hard-coded in source and tests.**
   - *Measured:* `DEFAULT_SPECS` in `src/python_to_rust/models.py` defines three models: `gpt-6.1-sol` on `openai`, with `reasoning_effort="high"` and `max_tokens_param="max_completion_tokens"`; `grok-4` on `grok`; and `openai/gpt-oss-120b` on `groq`.
   - *Measured:* 24 test lines name these models: 13 in `tests/unit/test_build_runtime_and_registry.py`, 7 in `tests/unit/test_models.py`, and 4 in `tests/unit/test_porter.py`. Retiring a model breaks tests as well as source.
2. **Provider names live in three places.**
   - *Measured:* `PROVIDER_KEY_VARS` in `src/python_to_rust/build_openai_api_client.py`, the `client_factories` dict in `models.load_model_registry`, and each `ModelSpec.provider` string. The Grok and Groq endpoints are in separate functions, `build_grok_api_client` and `build_groq_api_client`.
   - *Inferred:* adding a provider means editing two modules and keeping all three places consistent.
3. **The OpenAI wire shape is inside the porter.**
   - *Measured:* `porter._ask_model` calls `client.chat.completions.create` and reads `choices[0].message.content`. `porter._interpret_reply` checks `finish_reason == "length"`.
   - *Inferred:* a provider with a different native API would require changes to `porter.py`.
4. **Wire `options` sit on the domain spec.**
   - *Measured:* `ModelSpec.max_tokens_param`, `ModelSpec.reasoning_effort`, and `ModelSpec.request_options()` build keyword arguments for the OpenAI SDK. `porter._is_timeout` detects timeouts by looking for "Timeout" in the names of the exception's classes.
5. **Key cleanup borrows from the client module.**
   - *Measured:* `runners._child_env` imports `API_KEY_ENV_VARS` from `build_openai_api_client` to remove API keys before running generated code.
   - *Inferred:* the job is right and the owner is wrong. The list belongs with the list of providers.

## Proposed Shape

```mermaid
flowchart LR
  subgraph app["App (knows no vendor)"]
    UI["build_ui<br/>dropdown of model ids"]
    P["porter.port()<br/>builds Prompt, interprets Completion"]
    RT["runtime.build_runtime()"]
    RUN["runners._child_env()<br/>strips catalog.key_env_vars()"]
  end
  subgraph llm["python_to_rust/llm (the only place vendors exist)"]
    API["llm/__init__.py<br/>ChatModel · Prompt · Completion<br/>ModelTimeout · ModelError · load_models()"]
    CAT["catalog.py<br/>parse + validate models.toml<br/>(pure, no SDKs)"]
    TOML[("models.toml<br/>providers + models<br/>DATA, not code")]
    OA["adapters/openai_chat.py<br/>only file importing openai"]
    AN["adapters/anthropic_messages.py<br/>(later, only if needed)"]
  end
  subgraph vendors["Vendor endpoints"]
    V1["OpenAI · xAI · Groq<br/>OpenRouter · Google (compat)"]
    V2["Anthropic native"]
  end
  RT --> API
  UI -->|model ids| RT
  P -->|"model.complete(Prompt)"| API
  RUN --> CAT
  API --> CAT --> TOML
  API --> OA --> V1
  API -.-> AN -.-> V2
```

### Types

These are sketches, not implementation.

```python
FinishReason = Literal["stop", "length", "other"]

@dataclass(frozen=True)
class Prompt: system: str; user: str

@dataclass(frozen=True)
class Completion: text: str | None; finish: FinishReason

class ChatModel(Protocol):
    id: str            # stable key shown in the UI
    max_tokens: int
    def complete(self, prompt: Prompt) -> Completion: ...  # raises ModelTimeout | ModelError

def load_models(catalog: Path = DEFAULT_CATALOG) -> ModelRegistry: ...
```

`ModelRegistry` maps each available id to a `ChatModel`, in catalog order. The UI still receives plain model ids.

### Catalog

`src/python_to_rust/llm/models.toml` holds the providers and the models. The OpenRouter block below shows how a later provider would be added; step 1 ships only today's three providers and three models.

```toml
[providers.openai]
protocol = "openai_chat"
key_env = "OPENAI_API_KEY"

[providers.grok]
protocol = "openai_chat"
key_env = "GROK_API_KEY"
base_url = "https://api.x.ai/v1"

[providers.groq]
protocol = "openai_chat"
key_env = "GROQ_API_KEY"
base_url = "https://api.groq.com/openai/v1"

[providers.openrouter]
protocol = "openai_chat"
key_env = "OPENROUTER_API_KEY"
base_url = "https://openrouter.ai/api/v1"

[[models]]
id = "gpt-6.1-sol"
provider = "openai"
options = { reasoning_effort = "high", max_tokens_param = "max_completion_tokens" }

[[models]]
id = "grok-4"
provider = "grok"

[[models]]
id = "openai/gpt-oss-120b"
provider = "groq"
```

- *Measured:* `pyproject.toml` sets `requires-python = ">=3.12"`. The standard library's `tomllib` reads TOML, so this needs no new dependency.
- The catalog stores the names of environment variables, never their values.
- Omitting `base_url` keeps the SDK default, as today's OpenAI client does.
- Each model may set `timeout_s` (default 120.0) and `max_tokens` (default 8192). These are common to every protocol and stay outside `options`.
- Catalog validation rejects duplicate model ids, references to unknown providers, and protocols with no adapter. Each adapter validates its own `options` at startup.
- The TOML file must ship inside the installed package. Check an installed build, not only the source tree.

### Ownership

| Part | Owns |
| --- | --- |
| `llm/models.toml` | Which providers and models exist, their order, endpoints, key variable names, and per-model settings. |
| `llm/catalog.py` | Parsing and validating the catalog, with no SDKs. Also `key_env_vars()`, which `runners._child_env()` uses. |
| `llm/adapters/*` | Each adapter owns its SDK, wire shape, protocol-specific `options`, translation of exceptions into `ModelTimeout` or `ModelError`, and mapping of finish reasons onto `FinishReason`. |
| `llm/__init__.py` | The public types and `load_models()`. One mapping from protocol name to adapter. Builds one client per configured provider. |
| `porter.py` | The prompt and the meaning of the reply. |
| `runtime.build_runtime()` | Startup wiring. Calls `load_models()` once. |

- `ModelTimeout` is a kind of `ModelError`. The porter maps `ModelTimeout` to status `timeout` and every other failure to `error`. `port()` still never raises.
- A new protocol adds one entry to the protocol map. A new vendor that speaks an existing protocol adds none.
- `key_env_vars()` returns the key of every provider in the catalog, including providers with no remaining models. *Inferred:* when retiring a provider's last model, keep the provider block while its key may still be in the environment.
- SDK imports stay lazy, including on the path from `runners.py` to `llm.catalog`. *Measured:* `tests/unit/test_import.py` asserts that importing the package loads no `openai`.

### Behavior step 1 preserves

*Measured* in the current code:

- Models whose provider has no API key are left out. If no model remains, startup fails and names the key variables.
- One client serves all models of a provider, and models appear in catalog order.
- `.env` is loaded from the working directory upward and takes precedence over existing environment variables.
- The three existing models send the same requests: endpoints, model ids, timeout, token-limit parameter, and reasoning setting.
- `runtime.build_runtime()` forwards `client_factories` and specs to `load_model_registry`. Replace those parameters with one way to supply models, and update the test helpers.

Two result details need care to remain unchanged:

- *Measured:* `porter._interpret_reply` copies the provider's raw finish reason into `PortResult.finish_reason`. Replacing a value such as `content_filter` or None with `other` would change that field.
- *Measured:* `porter.port()` puts the original exception's class name and message into `PortResult.detail`.

*Inferred:* to keep these results identical, the adapter can carry the original finish reason and error description as opaque diagnostic values. The porter passes them to `PortResult` and makes its decisions only from the normalized finish reason and error types.

## Alternatives

### One class per vendor

Separate classes for OpenAI, Grok, Groq, OpenRouter, and the rest. *Measured:* all three current providers use the same `_client()` function, which builds an `openai.OpenAI` client with a key and an optional base URL. *Inferred:* per-vendor classes would be near-duplicates, and every new vendor would still be a code change. The seam is the wire protocol, not the vendor.

### A wrapper library such as LiteLLM

This would delete most adapter code. *Inferred:* it brings a large dependency tree, which falls under the project's supply-chain rules and CISO's review, and it defines timeouts and finish reasons its own way. Revisit if the app needs more than two or three adapters.

### Deferred: an external override catalog

A second catalog, selected for example by `P2R_MODELS_FILE`, has no caller yet. The catalog path argument of `load_models()` is enough for test fixtures.

## Adding Anthropic, Google, and OpenRouter

*Inferred from vendor documentation; not tested in this repo.*

- **OpenRouter** speaks the OpenAI format. It needs only provider and model blocks in `models.toml`.
- **Google** offers an OpenAI-compatible Gemini endpoint. It is also a TOML edit, with no new SDK.
- **Anthropic** has an OpenAI-compatible endpoint with fewer features. Start there. Add a native `llm/adapters/anthropic_messages.py` and the anthropic dependency only if that endpoint falls short. Any new dependency goes through the supply-chain check first.

## Tests

- Unit tests use a fixture catalog with fake model ids and a `FakeChatModel` that implements `ChatModel`. Retiring a real model breaks no behavior test.
- Adapter tests use a fake SDK client to check outgoing requests, error translation, and finish-reason mapping.
- One offline test asserts that the shipped `models.toml` parses and that every protocol it names has an adapter. It names no real model.
- Extend `tests/unit/test_import.py` with a static check: only `llm/adapters/*` may import a vendor SDK. Keep the existing check that importing the package pulls in no `openai`.
- A runner test asserts that `_child_env()` strips the key of every provider in a fixture catalog.

## Sequenced Plan

### Step 1: move, with no behavior change

1. Add `src/python_to_rust/llm/` with the types, the catalog, the `openai_chat` adapter, and a `models.toml` holding today's three models.
2. Switch `runtime.build_runtime()` to `load_models()`, the porter to `complete()`, and `runners._child_env()` to `key_env_vars()`.
3. Delete `build_openai_api_client.py`, `DEFAULT_SPECS`, and `client_factories`. Delete `models.py` once its registry has moved into `llm/`, and leave no compatibility shim.
4. Migrate tests to the fixture catalog and add the tests above.

Done when all of these hold:

- The unit suite passes: `uv run pytest tests/unit -q`.
- `rg "gpt-6|grok-4|gpt-oss" src tests` matches only `src/python_to_rust/llm/models.toml`.
- `rg "from openai|import openai" src` matches only `src/python_to_rust/llm/adapters/openai_chat.py`.

No new providers and no new dependencies in this step.

### Step 2: add OpenRouter by editing only models.toml

Add the OpenRouter provider and one model. The diff touches no Python file, which proves the lever. Run one manual port with that model.

### Step 3: add Google and Anthropic

Add both through their OpenAI-compatible endpoints as catalog edits. Add the native Anthropic adapter only if the compatible endpoint falls short.

## Closing

One file says which models exist, and one adapter per protocol says how to talk to them. The porter asks a question and reads an answer.

— Archimedes the Architect
