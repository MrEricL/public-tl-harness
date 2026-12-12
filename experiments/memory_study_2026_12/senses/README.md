# When a name is also an ordinary word

A bookstore called 松针 has the English name **Needlewick**. In another sentence, the same characters describe wet pine needles on a flight of steps. The translator has to reuse the store name in one passage and leave it out of the other.

Run from the checkout with Python 3.11 or newer. No installation or API key is needed.

```sh
python -I experiments/memory_study_2026_12/senses/verify.py
python -I experiments/memory_study_2026_12/senses/verify.py --case 1
```

Choose any case from 1 through 40. [All 320 translations](cases.json) are included, including the mistakes. Case 3 is the bookstore. Case 1 is a failure involving a photo studio and a film negative.

## Results

Each of 40 invented expressions appears once as an established name and once in another sense. A pair passes when the name occurs in the first English answer and is absent from the second. Both answers must be present. Matching is case-insensitive, with word boundaries.

| DeepSeek Flash setup | Name kept | Name copied into ordinary prose | Both uses passed |
| --- | ---: | ---: | ---: |
| No context (`none`) | 0/40 | 0/40 | 0/40 |
| Existing terminology line (`current`) | 40/40 | 33/40 | 7/40 |
| Revised instruction with the same line (`scope`) | 40/40 | 21/40 | 19/40 |
| Name linked to its earlier use (`linked`) | 40/40 | 8/40 | 32/40 |

The linked version gained 25 pairs and lost zero against the existing instruction. It changed both the wording of the prompt and the evidence provided. The test cannot attribute the difference to either change alone.

## Design and limits

Two separate AI assistants wrote the Chinese development and test examples. Before any test translations ran, the author replaced three collisions with development keys. I tried 14 translation prompt setups and a separate routing approach on 24 development pairs, then selected the highest paired score among setups that kept every fixed name. The 40 test pairs stayed separate until selection. Each sentence went in its own request, without the other half of the pair. The experiment used one live DeepSeek Flash output per condition per sentence. The 320 outputs took 321 provider attempts, including one retry. The scorer replays saved output, with no model calls.

The existing instruction already allowed a different sense. The new version supplies a short earlier Chinese example and its chosen English together. The [writer](../../../agentic_translation/one_call.py) exposes this through `include_term_examples=True`. The isolated experiment used single-passage translation calls with the same wording, without asking the writer to report more names.

This stress test deliberately concentrates ambiguous terms. Its success rate cannot estimate how often these mistakes occur in novels. A missing name can also hide an omission or a partial mistranslation. A masked model review of the two main setups flagged three more term errors in the existing setup than the string check detected. One case had the right ship name in both translations but reversed whether a sailing was canceled. [Real-passage and chapter checks](../../../docs/RESULTS.md#testing-ambiguous-terms) explain why the feature is optional.
