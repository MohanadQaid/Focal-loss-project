
# COMP3620 - Focal Loss vs Cross-Entropy

## 1. Project Overview

This project investigates the performance of Focal Loss compared with
class-weighted Cross-Entropy Loss on imbalanced datasets.

We aim to investigate how the focusing parameter (gamma) affects
minority-class classification and whether Focal Loss remains effective
when training data contains incorrect labels.

### Research Question

How does the focusing parameter in Focal Loss affect minority-class
classification performance compared with class-weighted Cross-Entropy,
and how robust are these effects to label noise?

### Research Objectives

- Understand the theoretical differences between Cross-Entropy and Focal Loss.
- Investigate the effect of different gamma values.
- Evaluate minority-class classification performance.
- Investigate the effect of incorrect training labels.
- Explain why Focal Loss performs better or worse under different conditions.

Gamma is our main experimental variable, while label noise is our
sensitivity check.

---

## 2. Dataset

We use two classes from the CIFAR-10 dataset:

- Deer (original class 4, remapped to 0)
- Horse (original class 7, remapped to 1)

These classes were selected because they share some visual similarities,
making the classification task potentially more challenging.

### Dataset Distribution


| Split | Deer | Horse | Total | Class Ratio |
| --- | ---: | ---: | ---: | ---: |
| Training | 4,000 | 400 | 4,400 | 10:1 |
| Validation | 1,000 | 100 | 1,100 | 10:1 |
| Test | 1,000 | 1,000 | 2,000 | 1:1 |

Both the training and validation datasets have a 10:1 class imbalance. Validation is taken from the original training portion, while testing uses the official CIFAR-10 test portion.

Following formative feedback, the validation dataset was changed to match the training class distribution, ensuring that hyperparameter selection is performed under imbalanced conditions.

The validation and test datasets remain clean across all label-noise experiments.

The original split selection seed and the validation subsampling seed are both 2026.


### Label Noise

Three versions of the training dataset have been created.

| Noise Level | Deer to Horse | Horse to Deer | Incorrect Labels |
|-------------|---------------|---------------|------------------|
| 0% | 0 | 0 | 0 |
| 2% | 44 | 44 | 88 |
| 5% | 110 | 110 | 220 |

The same images are used in all three datasets.
Only the training labels are modified.

Equal numbers of labels are swapped between the two classes to maintain
the original 10:1 class distribution.

However, this means that a larger proportion of minority-class labels
are corrupted. This should be considered when analysing the results.

Validation and testing labels remain unchanged.

---

## 3. Project Setup

### Step 1 - Clone the Repository

```bash
git clone https://github.com/MohanadQaid/Focal-loss-project.git
cd Focal-loss-project
```

For normal notebook use, keep the prepared data, results, utilities and checkpoints in their existing relative locations. Run the notebooks from the repository root in the university's `dl2026` environment. Steps 2, 4 and 5 are for regenerating the prepared datasets.

### Step 2 - Download CIFAR-10

Download the CIFAR-10 Python version from:

https://www.cs.toronto.edu/~kriz/cifar.html

Extract the `cifar-10-batches-py` folder into the project directory.

### Step 3 - Install Dependencies

```bash
pip install numpy matplotlib torch scikit-learn jupyter
```

Use the university's dl2026 environment when working on the lab machines. The pip command is for setting up a separate local environment.

### Step 4 - Prepare the Dataset

```bash
python prepare_deer_horse.py
```

### Step 5 - Generate Noisy Datasets

```bash
python create_noisy_datasets.py
```

### Step 6 - Verify the Datasets

```bash
python check_noise.py
```

Expected output:

```text
Same images (2%): True
Same images (5%): True
Wrong labels (2%): 88
Wrong labels (5%): 220
```


The original CIFAR-10 files should not be uploaded to GitHub.
Some prepared dataset files are already tracked in the repository.

All datasets can be reproduced locally using the provided scripts.
Members should avoid committing unnecessary large or duplicate files.

---

## 4. Research Plan

### Stage 1 - Research Design

- Finalise the research question.
- Understand the theory behind Cross-Entropy and Focal Loss.
- Review relevant literature.
- Establish our hypotheses before running the main experiments.
- Complete the challenge statement.
- Agree on the CNN architecture and experimental settings.

### Stage 2 - NB1: Cross-Entropy Baseline

- Load the clean imbalanced training dataset.
- Implement a simple Convolutional Neural Network (CNN).
- Implement class-weighted Cross-Entropy Loss.
- Select suitable hyperparameters using the validation dataset.
- Train the model using at least three different random seeds.
- Evaluate the baseline model.
- Calculate the mean and standard deviation of the results.
- Save the results and any required model checkpoints.

### Stage 3 - NB2: Focal Loss Experiments

- Implement Focal Loss.
- Verify that Focal Loss with gamma = 0 is equivalent to
  class-weighted Cross-Entropy using the same weights and reduction.
- Investigate different gamma values.
- Use the same CNN architecture and dataset as NB1.
- Tune nuisance hyperparameters fairly for each experimental condition.
- Train each condition using at least three random seeds.
- Compare the results against the baseline.
- Investigate and explain the differences in performance.

### Stage 4 - NB2: Label Noise Sensitivity Check

- Load the prepared datasets containing 2% and 5% label noise.
- Train selected gamma conditions on each noisy dataset.
- Keep validation and testing datasets unchanged.
- Compare performance against the clean-data experiments.
- Investigate whether increasing gamma makes the model more
  sensitive to incorrect labels.
- Analyse the behaviour of correctly and incorrectly labelled examples.
- Discuss limitations and alternative explanations.

### Stage 5 - NB3: Educational Notebook

- Explain Cross-Entropy and Focal Loss.
- Explain the focusing parameter and class weights.
- Demonstrate the problem of class imbalance.
- Present and explain our experimental results.
- Explain the effect of label noise.
- Include at least one interactive exercise or prediction.
- Create a notebook suitable for approximately 30 minutes of learning.

### Stage 6 - Final Submission

- Finalise all three notebooks.
- Complete the challenge statement.
- Complete the meeting log and AI-use log.
- Test the notebooks on the university lab environment.
- Record the group presentation.
- Submit all required files.

---

## 5. Proposed CNN Architecture

The same CNN architecture will be used across all experimental
conditions.

| Layer | Output Shape |
|-------|--------------|
| Input | 3 x 32 x 32 |
| Convolution + ReLU | 32 x 32 x 32 |
| Max Pooling | 32 x 16 x 16 |
| Convolution + ReLU | 64 x 16 x 16 |
| Max Pooling | 64 x 8 x 8 |
| Flatten | 4096 |
| Fully Connected + ReLU | 128 |
| Output Layer | 2 |

The convolutional layers will initially use a kernel size of 3,
stride of 1 and padding of 1.

The pooling layers will use a kernel size and stride of 2.

The output layer produces two logits representing Deer and Horse.

The architecture is provisional and should be confirmed through
a pilot experiment before running the main experiments.

---

## 6. Proposed Experimental Settings

| Parameter | Proposed Value |
|-----------|----------------|
| Framework | PyTorch |
| Model | CNN |
| Optimiser | Adam |
| Batch Size | 64 |
| Epochs | 30 |
| Learning Rates | 0.0001, 0.001, 0.01 |
| Random Seeds | 42, 123, 456 |
| Deer Class Weight | 0.55 |
| Horse Class Weight | 5.50 |
| Gamma Values | 0, 1, 2, 4 |
| Noise Levels | 0%, 2%, 5% |
| Primary Metric | Minority-Class F1-score |
| Training class ratio | 10:1 |
| Validation class ratio | 10:1 |
| Test class ratio | 1:1 |
| Hyperparameter selection | Final validation Horse F1 |
| Tuning seed | 2026 |

These settings are proposed starting points and are subject to
group discussion and validation-based hyperparameter tuning.

The same architecture, data splits, class weights and evaluation
procedure must be used throughout the experiments.

The test dataset must not be used for hyperparameter tuning.

---

## 7. Experimental Matrix

### Main Experiment and Sensitivity Check

| Loss Function | Gamma | 0% Noise | 2% Noise | 5% Noise |
|---------------|-------|----------|----------|----------|
| Weighted Cross-Entropy | 0 | 3 runs | 3 runs | 3 runs |
| Focal Loss | 1 | 3 runs | - | - |
| Focal Loss | 2 | 3 runs | 3 runs | 3 runs |
| Focal Loss | 4 | 3 runs | 3 runs | 3 runs |

### Total Training Runs

- Clean-data experiments: 12 runs.
- Label-noise experiments: 18 runs.
- Total: 30 final training runs.

Additional pilot and hyperparameter tuning runs are not included
in this total.

The clean weighted Cross-Entropy results from NB1 will be reused
in NB2.

---

## 8. Evaluation Metrics

We will evaluate the models using:

- Overall Accuracy
- Balanced Accuracy
- Minority-Class Precision
- Minority-Class Recall
- Minority-Class F1-score
- Confusion Matrix
- Training Loss
- Validation Loss
- Mean and Standard Deviation across random seeds

Our primary evaluation metric will be the Horse F1-score because
Horse is the minority class.

### Planned Visualisations

- Gamma vs Minority-Class F1-score.
- Gamma vs Minority-Class Recall.
- Gamma vs Minority-Class Precision.
- Label Noise vs Minority-Class F1-score.
- Training and validation curves.
- Confusion matrices.
- Loss contributions of correctly and incorrectly labelled examples.

The results should include variability across random seeds.

We should explain the results rather than simply report which
model achieved the highest accuracy.

---

## 9. Work Allocation

The project will be divided between five members.

### Member 1 - Dataset Preparation and Research Design

Responsibilities:

- Download and prepare the CIFAR-10 dataset.
- Extract Deer and Horse classes.
- Create the imbalanced training dataset.
- Create validation and testing datasets.
- Generate datasets containing different levels of label noise.
- Verify the generated datasets.
- Document the dataset preparation process.
- Coordinate the research design and challenge statement.
- Maintain the shared repository and support project integration.

Deliverables:

- prepare_deer_horse.py
- create_noisy_datasets.py
- check_noise.py
- Dataset documentation
- Challenge statement coordination

Status: Dataset preparation and verification completed.

### Member 2 - CNN and Cross-Entropy Baseline

Responsibilities:

- Implement the CNN architecture.
- Implement the dataset loading process for PyTorch.
- Implement the training and evaluation functions.
- Implement class-weighted Cross-Entropy.
- Perform hyperparameter tuning.
- Train the baseline using three random seeds.
- Evaluate and analyse baseline performance.
- Save the results and required checkpoints.

Deliverables:

- nb1_baseline.ipynb
- Shared CNN and training functions
- Baseline experimental results
- Baseline visualisations

### Member 3 - Focal Loss and Gamma Experiments

Responsibilities:

- Research the mathematical formulation of Focal Loss.
- Implement Focal Loss.
- Verify the implementation against Cross-Entropy when gamma = 0.
- Investigate gamma values of 1, 2 and 4.
- Tune hyperparameters fairly for each condition.
- Train each condition using three random seeds.
- Compare the results against the baseline.
- Explain the effect of changing gamma.

Deliverables:

- NB2 main experimental section
- Focal Loss implementation
- Gamma experimental results
- Comparison graphs

### Member 4 - Label Noise and Results Analysis

Responsibilities:

- Use the prepared noisy datasets.
- Investigate the effect of 2% and 5% label noise.
- Train selected gamma conditions using three random seeds.
- Compare clean-data and noisy-data performance.
- Calculate mean and standard deviation.
- Investigate the effect of incorrectly labelled examples.
- Analyse and explain the experimental findings.
- Discuss limitations and alternative explanations.

Deliverables:

- NB2 sensitivity check section
- Label noise experimental results
- Statistical analysis
- Noise comparison graphs

### Member 5 - Educational Notebook and Theory

Responsibilities:

- Research the theoretical foundations of both loss functions.
- Review relevant research papers.
- Explain class imbalance and label noise.
- Develop the educational notebook.
- Create interactive examples and exercises.
- Explain the experimental findings.
- Coordinate the video presentation.
- Support final notebook integration and testing.

Deliverables:

- nb3_educational.ipynb
- Educational examples and exercises
- Theoretical explanations
- Final reproducibility checks

### Shared Responsibilities

All group members must:

- Attend group meetings.
- Contribute to the project discussion.
- Review each other's work.
- Maintain their own AI-use records.
- Understand the experimental results.
- Contribute to the final report and conclusions.
- Participate in the video presentation.

---

## 10. GitHub Collaboration

Each member should work on a separate branch.

| Member | Suggested Branch |
|--------|------------------|
| Member 1 | feat/dataset |
| Member 2 | feat/baseline |
| Member 3 | feat/focal-loss |
| Member 4 | feat/label-noise |
| Member 5 | feat/educational |

### Create a Branch

```bash
git switch main
git pull origin main
git switch -c feat/your-branch-name
```

### Save and Push Your Work

```bash
git add .
git commit -m "Description of changes"
git push -u origin feat/your-branch-name
```

Create a pull request on GitHub when your work is ready.

Another group member should review the changes before merging
them into the main branch.

### Collaboration Rules

- Do not push unfinished experimental code directly to main.
- Pull the latest changes regularly.
- Use meaningful commit messages.
- Do not upload large datasets unnecessarily.
- Document important changes.
- Agree on shared function names and interfaces.
- Avoid editing the same notebook simultaneously.
- Keep experimental results reproducible.

Members 2, 3 and 4 should agree on shared model, training and
evaluation functions before starting their experiments.

---

## 11. Project Structure

```text
Focal-loss-project/
|
|-- cifar-10-batches-py/
|
|-- deer_horse_data/
|   |-- train.npz
|   |-- validation.npz
|   |-- test.npz
|   |-- split_indices.npz
|   |
|   |-- noisy_datasets/
|       |-- train_noise_0pct.npz
|       |-- train_noise_2pct.npz
|       |-- train_noise_5pct.npz
|
|-- utils/
|   |-- model.py
|   |-- data_loader.py
|   |-- training.py
|   |-- evaluation.py
|   |-- tracking.py
|
|-- results/
|-- checkpoints/
|
|-- prepare_deer_horse.py
|-- create_noisy_datasets.py
|-- check_noise.py
|
|-- nb1_baseline.ipynb
|-- nb2_experiments.ipynb
|-- nb3_educational.ipynb
|
|-- README.md
|-- .gitignore
```

The challenge statement and project log are separate submission documents.

The main experimental code and explanations should remain in the
notebooks, as required by the coursework.

Utility files should contain reusable supporting functions.

---

## 12. Project Timeline

| Date | Task |
|------|------|
| 25-26 November | Finalise research design, dataset and responsibilities |
| 27-29 November | Baseline CNN and Focal Loss implementation |
| 30 November | Initial experiments and formative feedback preparation |
| 1 December | Formative feedback deadline |
| 2-3 December | Feedback sessions |
| 4-6 December | Complete gamma and label noise experiments |
| 7-8 December | Complete analysis and educational notebook |
| 9 December | Notebook testing and project logs |
| 10 December | Record presentation and final checks |
| 11 December | Final submission before 23:59 |

Internal deadlines can be adjusted following group discussions.

---

## 13. Project Progress

### Dataset Preparation

- [x] Download CIFAR-10
- [x] Extract Deer and Horse classes
- [x] Create 10:1 class imbalance
- [x] Create training dataset
- [x] Create validation dataset
- [x] Create testing dataset
- [x] Generate 0% label noise dataset
- [x] Generate 2% label noise dataset
- [x] Generate 5% label noise dataset
- [x] Verify datasets

### Project Management

- [x] Create GitHub repository
- [x] Push dataset preparation scripts
- [ ] Confirm all members have repository access
- [x] Finalise work allocation
- [x] Finalise challenge statement
- [x] Establish research hypotheses


### NB1 - Baseline

- [x] Implement CNN architecture
- [x] Implement PyTorch data loader
- [x] Implement training function
- [x] Implement evaluation function
- [x] Implement class-weighted Cross-Entropy
- [x] Perform hyperparameter tuning
- [x] Train using three random seeds
- [x] Save baseline results
- [x] Analyse baseline performance
- [x] Revise validation methodology following formative feedback
- [x] Verify exact dataset reproducibility
- [x] Repeat hyperparameter tuning and baseline training
- [x] Implement and verify QUICK mode locally
- [x] Review and merge NB1 into main
- [ ] Verify NB1 in the university's dl2026 environment


### NB2 - Experiments

- [x] Implement Focal Loss
- [x] Verify gamma = 0 equivalence
- [x] Perform gamma experiments
- [x] Perform hyperparameter tuning
- [x] Run 2% label noise experiments
- [x] Run 5% label noise experiments
- [x] Generate comparison graphs
- [x] Analyse experimental results
- [x] Discuss limitations
- [x] Write conclusions

### NB3 - Educational Notebook

- [x] Explain Cross-Entropy
- [x] Explain Focal Loss
- [x] Explain gamma and class weights
- [x] Present experimental findings
- [x] Include educational exercises
- [x] Complete educational notebook

### Final Submission

- [ ] Complete meeting log
- [ ] Complete AI-use log
- [x] Implement QUICK mode
- [x] Test all three notebooks in local CPU QUICK mode from the extracted package
- [ ] Verify QUICK execution in the university's dl2026 environment
- [ ] Confirm NB3 full-run expectations and check final ZIP size after adding the project log
- [x] Check submission size
- [ ] Record group video
- [ ] Submit coursework

---

## 14. Coursework Requirements

All three notebooks must run from top to bottom using the
university's dl2026 environment.

Each notebook must include:

```python
QUICK = True
```

All three notebooks default to `QUICK = True`. Run from the repository root
so the relative paths to prepared data, saved results, utilities and
checkpoints resolve. QUICK uses the saved evidence without training or
rewriting caches. The Gradescope limit is 150 seconds per notebook on CPU.
Local CPU runs from the extracted package took 22.33 s for NB1, 34.81 s
for NB2 and 17.61 s for NB3.

For a full rerun, set `QUICK = False` in NB1 and NB2 explicitly. Run NB1
in a separate working copy to protect archived results. NB2 uses the
saved NB1 checkpoints and writes rerun outputs to a new `nb2-full-*`
directory. NB3 is the educational notebook and currently requires
`QUICK = True`. It directs readers to NB1 and NB2 for regeneration
pending clarification of the full-run requirement.

### Required Submissions

- Final challenge statement.
- `nb1_baseline.ipynb`.
- `nb2_experiments.ipynb`.
- `nb3_educational.ipynb`.
- Required utility code and checkpoints.
- Project log containing meeting and AI-use logs.
- Group video lasting 5-8 minutes.

The project log should be approximately 2-3 pages and must not
exceed four pages.

Every group member must speak in the video.

The Gradescope submission limit is 100 MB.

The final video is submitted separately through Minerva.


---

## 15. Meetings, Formative Feedback and Project Updates

### 15.1. Meeting 1 - 19 November 2026

- **Date and time:** Thursday 19 November 2026, about 13:00
- **Attendees:** All members
- **Chair:** Omar Ali
- **Scribe:** Abdulrahman Mohamed
- **Purpose:** Discuss initial candidates for the challenge statement.

Discussion:
- Some members came to the meeting with ideas already prepared, while others were thought of and discussed during the meeting.
- Candidates discussed: weight decay vs dropout, double descent, and whether a model still recognises digits when the background colour changes.

Decisions:
- Choose a question based on material already covered in the module ("going deeper").
- Agreed a feasibility checklist. The question must:
  1. test a specific claim grounded in theory;
  2. be narrow, with one controlled experiment and fair tuning;
  3. have a measurable answer;
  4. investigate why the result happens;
  5. be informative whether the result is positive or negative;
  6. be feasible with at least 3 seeds, tuning, analysis and a sensitivity check;
  7. produce a finding that can be explained and taught, with its limits stated.
- Each member prepares a candidate, checks it against the checklist and understands it fully.
- Next meeting is online: each member presents their candidate, then the group votes.

Actions:
- All members: prepare a candidate question.
- Next meeting: Sunday 22 November, about 14:00, online.

### 15.2. Meeting 2 – Research Topic Selection

- **Date:** Thursday, 26 November 2026
- **Location:** Online
- **Attendees:** All group members

#### 1. Discussion of proposed topics

Each member presented their proposed research topic:

- **Abdulrahman:** Investigating whether experience replay can reduce catastrophic forgetting in neural networks.
- **Omar:** Investigating the impact of rotation-based data augmentation on model performance and generalisation.
- **Amine:** Investigating the effectiveness of focal loss compared with standard cross-entropy loss on imbalanced datasets.

The group discussed the advantages, limitations, feasibility and experimental requirements of each proposal.

#### 2. Voting and final decision

A vote was held in which each group member could vote for one proposal but could not vote for their own.

Based on the outcome of the vote, the group agreed to proceed with Amine's proposal on the effectiveness of focal loss on imbalanced datasets.

#### 3. Next steps

- Select an appropriate dataset and model architecture.
- Establish the experimental methodology and evaluation metrics.
- Allocate responsibilities among group members.

### 15.3. Feedback Meeting - 2 December 2026

Following the formative feedback meeting, the lecturer recommended
using an imbalanced validation dataset rather than a balanced one.

The validation distribution has therefore been changed to match
the training distribution, allowing hyperparameter selection
under imbalanced conditions.

| Dataset | Previous Ratio | Updated Ratio |
|---------|---------------|---------------|
| Training | 10:1 | 10:1 |
| Validation | 1:1 | 10:1 |
| Test | 1:1 | 1:1 |

The validation dataset now contains 1000 deer and 100 horse images.

The training, test and noisy training datasets remain unchanged.

Exact dataset reproducibility has been verified by comparing
all generated images, labels and original indices.

### 15.4. Actions Completed Following Feedback

- Updated the validation dataset.
- Updated the dataset preparation script.
- Verified dataset integrity and reproducibility.
- Repeated baseline hyperparameter tuning.
- Retrained all three baseline models.
- Regenerated model checkpoints and experimental results.
- Updated NB1 documentation and learning curves.
- Verified QUICK mode locally.
- Reviewed and merged NB1 into main through Pull Request #1.

### 15.5. Final NB1 Baseline Results

The revised weighted Cross-Entropy baseline uses the following
experimental configuration:

| Parameter | Value |
|-----------|-------|
| Model | DeerHorseCNN |
| Loss Function | Weighted Cross-Entropy |
| Optimiser | Adam |
| Selected Learning Rate | 0.001 |
| Batch Size | 64 |
| Epochs | 30 |
| Random Seeds | 42, 123, 456 |
| Deer Class Weight | 0.55 |
| Horse Class Weight | 5.50 |
| Label Noise | 0% |

#### Hyperparameter Tuning Results

| Learning Rate | Validation Horse F1 |
|---------------|--------------------:|
| 0.0001 | 0.4615 |
| 0.001 | 0.5864 |
| 0.01 | 0.0000 |

The learning rate of 0.001 was selected because it achieved
the highest final validation Horse F1-score.

#### Final Test Results

| Metric | Mean ± Sample Standard Deviation |
|--------|----------------------------------|
| Accuracy | 0.7660 ± 0.0015 |
| Balanced Accuracy | 0.7660 ± 0.0015 |
| Horse Precision | 0.9505 ± 0.0109 |
| Horse Recall | 0.5613 ± 0.0057 |
| Horse F1 | **0.7058 ± 0.0022** |

These results replace the previous NB1 baseline results and
must be used for comparison in NB2 and NB3.

### 15.6. Important Instructions for All Group Members

All members must update their branches with the latest changes
from main before continuing their experiments.

Members should commit or safely save their existing work before
merging the latest changes.

From your own working branch:

```bash
git fetch origin
git merge origin/main
```

If merge conflicts occur, resolve them carefully before continuing.

Verify that the validation dataset contains 1000 deer and
100 horse images.

If necessary, regenerate the datasets:

```bash
python prepare_deer_horse.py
python create_noisy_datasets.py
python check_noise.py
```

Any experiments performed using the previous balanced validation
dataset must be repeated, including hyperparameter tuning.

### 15.7. Instructions for Members 3 and 4 - NB2

- Use the updated imbalanced validation dataset.
- Reuse the shared CNN architecture.
- Reuse the shared preprocessing and evaluation functions.
- Maintain the same class weights.
- Maintain the same training seeds and epoch budget.
- Tune the learning rate independently for each experimental condition.
- Select the learning rate using final validation Horse F1.
- Do not use the test dataset for hyperparameter selection.
- Use the revised NB1 baseline for comparison.
- Report mean and sample standard deviation across three seeds.
- Discuss overfitting and other limitations where appropriate.

Do not automatically use the NB1 learning rate of 0.001 for
every Focal Loss experiment. Each condition must undergo fair
validation-based hyperparameter tuning.

### 15.8. Instructions for Member 5 - NB3

- Update the dataset distribution explanations.
- Use the revised NB1 baseline results.
- Explain why the validation methodology was changed.
- Use the final NB2 experimental results when available.
- Ensure the educational notebook reflects the final methodology.

### 15.9. Current Status

The baseline, focal-loss experiments, label-noise analyses and educational
notebook are complete. All three final notebooks passed local CPU QUICK
testing. Verification in `dl2026`, clarification of NB3's full-run
requirement, the final project log and submission remain outstanding.
