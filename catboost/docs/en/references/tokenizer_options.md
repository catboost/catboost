# Tokenizer options

Give each tokenizer a unique name.

- In Python, set `tokenizer_id` in each entry of the [`tokenizers` list](training-parameters/text-processing.md#tokenizers). Pass scalar option values as strings.
- On the command line, put the name first, as in `--tokenizers Space:lowercasing=true`. Separate multiple tokenizer descriptions with commas.

The default feature calcers use the tokenizer named `Space`. To use all the tokenizers you define, set `feature_calcers` explicitly, for example `feature_calcers=['BoW']` in Python or `--feature-calcers BoW` on the command line.

## Splitting text

Use `separator_type` to select the splitting method.

### ByDelimiter (default)

| Option | Default | Description |
| --- | --- | --- |
| `delimiter` | A single space | Split the text wherever this string occurs. |
| `split_by_set` | `false` | Set to `true` to treat each character in `delimiter` as a separate delimiter. |
| `skip_empty` | `true` | Skip empty tokens, such as those between consecutive delimiters. |

### BySense

Split text into words, numbers and other token types. On the command line, pass `token_types` as a JSON array in the tokenizer definition within [`--text-processing`](training-parameters/text-processing.md#text_processing).

| Option | Default | Description |
| --- | --- | --- |
| `token_types` | `["Word", "Number", "Unknown"]` | Keep tokens of the listed types. Other possible types are `Punctuation`, `SentenceBreak` and `ParagraphBreak`. |
| `subtokens_policy` | `SingleToken` | Keep a word's subtokens together (`SingleToken`) or emit each separately (`SeveralTokens`). |

The standalone Python [`Tokenizer`](../concepts/python-reference_tokenizer.md) spells `subtokens_policy` as `sub_tokens_policy`.

## Lowercasing and numbers {#lowercasing}

| Option | Default | Description |
| --- | --- | --- |
| `lowercasing` | `false` | Convert words to lowercase. |
| `number_process_policy` | `LeaveAsIs` | Keep numeric tokens (`LeaveAsIs`), discard them (`Skip`) or replace them (`Replace`). |
| `number_token` | `🔢` | Replacement token when `number_process_policy` is `Replace`. |
