# Document Summariser

CLI pipeline for OCR, correction, multi-provider summarisation, consolidation, and plain Urdu text output.

## What The Pipeline Does

1. Validates the input PDF.
2. Renders each PDF page to a PNG artifact.
3. Sends each page image to Google Cloud Vision document OCR.
4. Corrects OCR text with the configured correction provider.
5. Sends the corrected text to the configured summarisers in parallel.
6. Consolidates successful summaries with the configured consolidator into one final Urdu summary.
7. Writes a plain UTF-8 text file plus intermediate artifacts and `manifest.json`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
cp .env.example .env
```

Fill in `.env` later with:

- `GOOGLE_APPLICATION_CREDENTIALS`
- `GOOGLE_CLOUD_PROJECT`
- `ANTHROPIC_API_KEY`
- `OPENAI_API_KEY`
- `GEMINI_API_KEY`
- `XAI_API_KEY`
- `DEEPSEEK_API_KEY`

Do not commit `.env` or credential JSON files.

## Simple Run

To create the final text file in the configured final output folder:

```bash
.venv/bin/python summarise_pdf.py /absolute/path/to/input.pdf
```

For example, this command:

```bash
.venv/bin/python summarise_pdf.py ~/Documents/report.pdf
```

creates:

```text
C:\Users\Hamad.Mobeen\Downloads\report.txt
```

The script prints the final TXT path when it finishes. The default final output folder is configured by `output.final_text_directory` in `config/master_config.yaml`.

## Advanced Run

```bash
.venv/bin/summarise path/to/input.pdf
```

The installed `summarise` CLI also copies the final TXT to the configured final
output folder by default. Use `--no-publish-final` only when you want run
artifacts without that extra final TXT copy.

Both entry points preserve existing files by numbering copies, for example
`report (1).txt`. Use `--overwrite` to replace existing final text files.
Same-name PDFs in one batch still get separate files in completion order.
For a single PDF, `--final-text path/to/summary.txt` requests an additional
copy and requires a `.txt` extension. Combine it with `--no-publish-final`
to skip the configured output folder.

Both `summarise` and `python summarise_pdf.py` show the available `-p` prompt
sets and `-m` model aliases and provider IDs at startup. Run either command
with `--help` or without a PDF to see the list without processing a document.
The list is refreshed on every invocation and reflects the active config,
including when you pass `--config`.

Optional output directory:

```bash
.venv/bin/summarise path/to/input.pdf --out ./runs
```

Select a prompt set for one PDF or a batch:

```bash
.venv/bin/summarise path/to/input.pdf --prompt-set default
.venv/bin/summarise a.pdf b.pdf -p default
```

Select the consolidation model for one run, without editing the config:

```bash
.venv/bin/summarise path/to/input.pdf -m carbon
.venv/bin/summarise a.pdf b.pdf -p default --model neonhigh
```

The short names (`carbon`, `neon`, `neonhigh`) are defined under `model_aliases` in `config/master_config.yaml`. A full provider name such as `-m gemini_neon_high` also works. Without `-m`, the CLI uses `pipeline.consolidator`. This flag selects the consolidation model for the whole batch.

Each run creates a timestamped directory containing:

- `01_ocr.json`
- `page_images/`
- `02_corrected.txt`
- `03_summaries/`
- `04_consolidated.txt`
- `05_output.txt`
- `manifest.json`

## Configuration

The canonical editable configuration lives in `config/master_config.yaml`.

- OCR provider: Google Cloud Vision
- Correction provider: `gemini` (Gemini 2.5 Flash)
- Summarisers: `chatgpt_gpt6` (GPT-6), `claude` (Claude Opus 4.7), `grok` (Grok 4.3), `deepseek` (DeepSeek V4 Pro)
- Consolidator: `gemini_neon_medium` (Gemini 4 Neon, medium thinking)
- Output: plain UTF-8 Urdu text

Provider credentials are read from environment variables named by each provider's `api_key_env`.
The installed CLI also ships with a packaged default config (same layout, different model selection), prompts, and output template, so `summarise` can run from outside the repository when no `--config` value is provided. When run from this repository, the CLI prefers `config/master_config.yaml`.

The file is laid out in four steps, in the order you are likely to need them:

1. `pipeline` chooses which model does each job (`correction_provider`, `summarisers`, `consolidator`).
2. `providers` is the catalogue of models those names refer to. Change `providers.<name>.model` to upgrade a model, add an entry to add one, delete an entry to remove one.
3. `vendors` holds the settings shared by all of one company's models (`type`, `api_key_env`, `base_url`).
4. Language, OCR, prompts, output, and `runtime` (`concurrency`, `retries`, `request_timeout_seconds`).

A provider entry names its vendor and inherits that vendor's settings, so a new model needs only a few lines:

```yaml
providers:
  my_new_model:
    vendor: openai
    model: exact-model-id
    max_output_tokens: 32768
```

Anything written on the provider entry overrides the vendor's value. `vendor` is optional: entries that spell out `type` and `api_key_env` themselves still load as before.

### Gemini 4 and GPT-6 providers

The repository config selects GPT-6 for summarisation and Gemini 4 Neon Medium
for consolidation. Both Neon presets are also available in the packaged config.

| Provider ID | Model | Thinking / reasoning |
| --- | --- | --- |
| `gemini_carbon_medium` | `gemini-4-carbon` | medium |
| `gemini_neon_medium` | `gemini-4-neon` | medium |
| `gemini_neon_high` | `gemini-4-neon` | high |
| `chatgpt_gpt6` | `gpt-6-astra` | medium |

To use Neon Medium for OCR correction and Neon High for consolidation, edit the
existing `pipeline` block in `config/master_config.yaml`:

```yaml
pipeline:
  correction_provider: gemini_neon_medium
  summarisers: [chatgpt_gpt6, claude, grok, deepseek]
  consolidator: gemini_neon_high
  min_summaries: 4
```

Then run `summarise input.pdf` or `python summarise_pdf.py input.pdf` as usual.
Selections also apply to the whole batch and work with `--prompt-set`.
Each stage can be selected independently. To use Neon for an independent
summary, replace one entry in `summarisers` with either Neon provider ID. Keep four
entries with the supplied consolidation prompts, which have four summary slots.
Restore `gemini`, `[chatgpt, claude, grok, deepseek]`, and `gemini_consolidate`
to return to the repository's original pipeline. Unselected entries make no API calls.

The Gemini and GPT-6 entries use `GEMINI_API_KEY` and `OPENAI_API_KEY`,
respectively. Use Gemini for correction with page images. Set GPT-6 reasoning
with `providers.chatgpt_gpt6.reasoning_effort`, such as `high`, and leave
`temperature` unset. Use `thinking_config.thinking_level` alone for Neon and Carbon.
Select Neon per run with `-m neon` or `-m neonhigh`. The master config also offers
Carbon with `-m carbon`.

Update dependencies in your active environment with `python -m pip install -e ".[dev]"`.
Neon costs $3 per million input tokens and $15 per million output tokens. Its
presets allow 32,768 tokens for medium and 65,536 for high, including thinking
tokens. High thinking can take longer and cost more. Increase
`runtime.request_timeout_seconds` if requests time out. Actual model access
depends on your provider account.

API references: [Gemini 4 Neon](https://aistudio.google.com/docs/models/gemini-4-neon)
and [GPT-6](https://developers.openai.com/api/docs/guides/latest-model).

Model requests separate stable instructions from variable document content so provider-side
prompt caches can reuse the common prefix. OpenAI and xAI routing hints and Claude's
five-minute cache are enabled through each provider's `prompt_cache` config. Gemini and
DeepSeek use their automatic caches. Cache reads, writes, and hit ratios are recorded under
`provider_usage` in `manifest.json` when the provider returns usage metadata.

Prompt sets live under `prompts/sets/<name>/`. Each set must contain:

- `summarise.prompt.txt`
- `consolidate.prompt.txt`

When no set is selected, the config uses `prompts/sets/default/`. The correction prompt remains fixed by config. To add a new selectable prompt style, copy `prompts/sets/default/` to a new folder such as `prompts/sets/pr1/`, edit the two prompt files, then run with `--prompt-set pr1`.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests use mock OCR and mock model providers, so they do not require API keys.
