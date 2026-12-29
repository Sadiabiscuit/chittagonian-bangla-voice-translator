# Chittagonian Voice Translator

Speech-to-speech translation between **Chittagonian**, **standard Bangla** and **English**, with multimodal dialect identification from audio and text.

![The top of the translator app, with a language choice and a microphone button](assets/app_banner.png)

**Start here:** [Chittagonian_Voice_Translator_Complete.ipynb](Chittagonian_Voice_Translator_Complete.ipynb) covers the whole project in one notebook, with the main code, saved results and explanations. The [`notebooks/`](notebooks) folder has a longer version of each part, with every step. If GitHub does not preview a notebook, download it or open it in Google Colab.

## How it works

```mermaid
flowchart LR
    A[Chittagonian speech] --> B[Speech recognition<br/>Whisper-medium]
    A --> C[Dialect identification]
    B --> D[Standard Bangla text<br/>BanglaT5]
    D --> E[English text<br/>BanglaT5]
    D --> F[Bangla voice<br/>MMS-TTS]
    E --> G[English voice<br/>MMS-TTS]
```

The app also translates from standard Bangla or English into Chittagonian.

## Results

All scores are on held-out test data.

| Task | Best system | Score |
|---|---|---|
| Dialect identification, 8 districts, 5-fold cross-validation | Late fusion of audio and TF-IDF | Macro F1 **0.848** |
| Chittagonian speech recognition | Fine-tuned regional Whisper-medium | WER **28.0 %**, CER **9.2 %** |
| Chittagonian to standard Bangla | Fine-tuned BanglaT5 | BLEU **72.0**, chrF++ **85.6** |
| Standard Bangla to Chittagonian | Fine-tuned BanglaT5 | BLEU **56.7**, chrF++ **78.0** |
| Chittagonian speech to standard Bangla text, 100 clips | Full pipeline | BLEU **48.7**, chrF++ **73.1** |
| Chittagonian speech to English text, 100 clips | Full pipeline | BLEU **37.2**, chrF++ **57.7** |

**Dialect identification.** Text alone (TF-IDF) reaches 0.843, so adding audio to it gives no clear gain. Fusing audio with BanglaBERT beat both of its parts in all 5 folds, but scored lower overall (0.770).

![Confusion matrices of four dialect identification models over 8 districts](assets/confusion_matrices.png)

**Speech recognition.** Starting from a Whisper-medium already trained on regional Bangla cut the word error rate from 48.3 % (our fine-tuned Whisper-small) to 28.0 %.

![Validation word error rate during fine-tuning, for Whisper-small and Whisper-medium](assets/asr_learning_curves.png)

## Repository

| Path | Content |
|---|---|
| [`Chittagonian_Voice_Translator_Complete.ipynb`](Chittagonian_Voice_Translator_Complete.ipynb) | The whole project in one notebook, short version |
| [`notebooks/`](notebooks) | The full version, one notebook per part |
| [`app/translator_app_colab.ipynb`](app/translator_app_colab.ipynb) | The web app, run from Google Colab |
| [`requirements.txt`](requirements.txt) | Python packages |

| Notebook | What it does |
|---|---|
| [01 Data preparation](notebooks/01_data_preparation.ipynb) | Matches audio with text, removes unsuitable clips, makes the splits |
| [02 Exploratory data analysis](notebooks/02_exploratory_data_analysis.ipynb) | Studies the audio, the text and how they relate |
| [03 Dialect identification](notebooks/03_dialect_identification.ipynb) | Compares audio, text and fusion models, with ablations and error analysis |
| [04 Whisper-small](notebooks/04_speech_recognition_whisper_small.ipynb) | Fine-tunes the first speech recogniser |
| [05 Whisper-medium](notebooks/05_speech_recognition_whisper_medium.ipynb) | Fine-tunes the final speech recogniser |
| [06 Translation](notebooks/06_translation.ipynb) | Fine-tunes BanglaT5 in five directions |
| [07 Translation with retrieval](notebooks/07_translation_with_retrieval.ipynb) | Tests whether similar examples help. They did not |
| [08 Speech output and app](notebooks/08_speech_output_and_app.ipynb) | Joins all models and tests the whole pipeline |
| [Appendix](notebooks/appendix_first_dialect_experiment.ipynb) | The first dialect experiment, on a single split |

## Run it yourself

1. Install [PyTorch](https://pytorch.org/get-started/locally/) for your system, then the other packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the two datasets below into `dialect/raw/ctg/` and `dialect/raw/regional8/`.
3. Set `ROOT` in the setup cell of each notebook to your `dialect` folder.
4. Run the notebooks in this order: 01, 02, 04, 03, 06, 05, 07, 08. Notebook 03 uses the speech recogniser from 04 in one test.

Training needs an NVIDIA GPU. Our runs used an RTX 4080 SUPER with 16 GB. The trained models and the audio are not included in this repository.

## Data

Both datasets are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebooks show short text examples from them, some of them cleaned or shortened.

- D. Saha, M. A. Islam, M. M. Islam, F. Sadaf and H. Altaheri, *A Synchronized Chittagonian Speech Corpus for Dialect ASR and Speech Translation*, Mendeley Data, V2, 2026. [doi:10.17632/n9xttk45df.2](https://doi.org/10.17632/n9xttk45df.2)
- M. M. Rahman, M. I. Islam, M. N. J. Liza, H. Al Banna and I. Jahan, *AI-Based Regional Bangla Speech to Standard Bangla and English Translation System*, Mendeley Data, V1, 2026. [doi:10.17632/wsy7pfjr57.1](https://doi.org/10.17632/wsy7pfjr57.1)

## Pretrained models

| Use | Model |
|---|---|
| Speech recognition | [openai/whisper-small](https://huggingface.co/openai/whisper-small), [bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium](https://huggingface.co/bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium) |
| Text features | [csebuetnlp/banglabert](https://huggingface.co/csebuetnlp/banglabert) |
| Translation | [csebuetnlp/banglat5](https://huggingface.co/csebuetnlp/banglat5), [banglat5_nmt_bn_en](https://huggingface.co/csebuetnlp/banglat5_nmt_bn_en), [banglat5_nmt_en_bn](https://huggingface.co/csebuetnlp/banglat5_nmt_en_bn) |
| Voices | [facebook/mms-tts-ben](https://huggingface.co/facebook/mms-tts-ben), [facebook/mms-tts-eng](https://huggingface.co/facebook/mms-tts-eng) |

The MMS voices are licensed for non-commercial use only (CC BY-NC 4.0).

## Limitations

- The district dataset has no speaker labels, so the same speaker may appear in training and test.
- The dialect scores use correct transcripts. With automatic transcripts the best fusion falls to 0.505, and audio alone gives 0.642.
- On 100 short Chittagonian clips, the app's audio model answered Chittagong for only 45.
- The regional Whisper-medium was trained by others on data that we cannot fully check for overlap with our test clips.
- Chittagonian text is read by a standard Bangla voice, because we found no open Chittagonian voice.
- Translation quality was measured with automatic scores, not by human judges.

## Acknowledgement

Claude (Anthropic) was used to help write the code and the explanations.
