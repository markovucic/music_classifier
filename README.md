# Music Classifier


## Team Members

- **Marko Vučić (06/2022)**
- **David Dedić (48/2022)**

## Project Description

The goal of this project is to develop and compare different approaches for **automatic classical music composer classification** based on musical data.

The project considers two main types of input data:

- **raw audio recordings**,
- **MIDI files**.

Different groups of models are evaluated on both data types:

- classical machine learning models,
- neural networks (fully connected, convolutional, and recurrent neural networks).

Hyperparameter selection is performed using cross-validation, while final model evaluation is conducted using nested cross-validation.

---

## Dataset

The primary dataset used in this project is **MusicNet**.

The dataset contains classical music works by various composers and supports working with audio recordings as well as linking them with symbolic/MIDI information.

In the current dataset setup, there are approximately **113 works**, with a highly uneven number of works per composer. Smaller classes pose a particular challenge, for example:

- Brahms — 8 works,
- Schubert — 9 works,
- Mozart — 11 works.

This imbalance makes training and evaluating models difficult, especially for neural networks. Brahms, for example, is frequently confused with Beethoven, which may also be a result of stylistic similarities.

The project also includes a notebook examining model results when Brahms is excluded.

As a potential extension, a richer dataset with more compositions and composers is being considered to investigate whether a larger volume of data significantly improves neural network performance.

---

## Approaches and Models

### 1. Classical Models on Audio Recordings

Handcrafted features are extracted from the audio signal, including:

- MFCC coefficients (13 coefficients, mean and standard deviation),
- delta-MFCC (standard deviation of the first 8 coefficients),
- spectral contrast (7 bands, mean and standard deviation),
- spectral centroid,
- spectral bandwidth,
- RMS energy,
- tempo and onset features,
- harmonic/percussive features.

The initial feature set contained **147 features** (including 20 MFCCs, full delta-MFCCs, chroma, tonnetz, spectral rolloff, spectral flatness, and zero-crossing rate). Based on feature importance analysis and collinearity reduction for the small dataset size, it was pruned down to **59 features**.

Models evaluated on these representations include:

- Random Forest,
- Support Vector Machine,
- XGBoost.

In addition to performance itself, the importance of individual features and feature groups is analyzed to determine whether certain features mostly introduce noise and can be removed.

---

### 2. Classical Models on MIDI Data

Features describing various musical characteristics are extracted from MIDI data:

- note density,
- pitch statistics,
- melodic contour and intervals,
- inter-onset intervals,
- note duration,
- chords and texture,
- pitch-class histogram,
- instrument histogram,
- on-beat note ratio,
- register,
- velocity and dynamics.

The current MIDI representation contains approximately **56 features**.

SVM, Random Forest, and XGBoost models are also evaluated on these features.

---

### 3. Neural Networks on Audio Data

Two main approaches are investigated:

1. **mel-spectrogram → CRNN**,  
2. **handcrafted audio features → fully connected neural network**.

The main issue with these models is overfitting due to the small number of independent compositions.

---

### 4. Neural Networks on MIDI Data

In addition to neural networks trained on handcrafted MIDI features, a more direct approach is also being considered in which MIDI is represented as a **piano-roll** tensor.

Such a representation can include:

- note activation,
- note onset and offset,
- velocity,
- potentially additional channels with other musical information.

The goal of this approach is to preserve the temporal and melodic structure that aggregated statistical features partially lose.

---

## Evaluation

Model evaluation uses metrics such as:

- accuracy,
- macro F1-score,
- confusion matrix,
- per-class results.

**Macro F1** is especially important in our experiments precisely because of class imbalance.

Because compositions do not all have the same length—and primarily because they are very long—we decided to split each composition into segments. In that case, segments from the same composition must stay in the same split, i.e., one segment of a composition cannot be placed in the training set while another is in the test set.

For final results, nested cross-validation is planned so that hyperparameter selection is separated from the final model evaluation.

---

## Project Structure

The planned final organization of the project includes separate notebooks for the main experiments:

- raw audio + classical models,
- MIDI + classical models,
- raw audio + neural networks,
- MIDI + neural networks.

Shared functionality is extracted into modules for:

- dataset preparation and filtering,
- feature extraction,
- training and evaluation of neural networks,
- training and evaluation of classical models,
- evaluation,
- plotting,
- running experimental pipelines.

---

## Limitations

The main limitation of the project is the small number of independent compositions.

Although a large number of segments can be extracted from a single work, those segments are not completely independent samples. Because of this, the number of distinct works is much more important than the number of segments itself.

This particularly affects:

- stability of cross-validation results,
- minority classes,
- high-capacity neural networks,
- hyperparameter selection.

Results should therefore be interpreted together with per-class results and variation across folds, rather than relying on a single overall metric.

## References

- https://dorienherremans.com/sites/default/files/Chapter_HerremansEtAl_preprint.pdf
- https://arxiv.org/pdf/2010.14805
