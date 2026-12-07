# Speech Prosody Projects — CS545 + CS542

Two connected school projects. CS545 builds a forced aligner that finds word boundaries in audio using CTC loss. CS542 takes those boundaries, converts prosody to MIDI notation, and classifies emotion from the resulting sequences.

```
Raw audio + transcript
        |
   [ CS 545 ]  BiLSTM + CTC → word/phoneme boundaries (ms-level)
        |
   Convert to MIDI tokens (pitch → notes, duration → note length)
        |
   [ CS 542 ]  Classifier → emotion label (angry, happy, neutral, sad, surprise)
```

See `plan.md` for strategy and TODOs.

---

## Running

> Instructions will be filled in as the projects are built.

**CS 545**
This notebook requires the use of the TIMIT data set which is not included in this repo, but can be found [here](https://academictorrents.com/details/34e2b78745138186976cbc27939b1b34d18bd5b3). Data (three folders titled DOC, TEST and TRAIN) should be placed in the subfolder 'data' like:

> root  
> |- data  
>     |- DOC  
>     |- TEST  
>     |- TRAIN  

```bash
# cd 545/
# jupyter notebook forced_alignment.ipynb
```

**CS 542**
This notebook requires the Emotional Speech Dataset (ESD), which is not included in this repo. It is available on request from the National University of Singapore (see `542/docs/NUS Licence Agreement-ESD Database.pdf` and the [ESD page](https://hltsingapore.github.io/ESD/)). Only the English speakers (folders 0011-0020) are used. Place the speaker folders in the subfolder 'data' like:

> 542  
> |- data  
>     |- Emotion Speech Dataset  
>         |- 0011  
>         |- ...  
>         |- 0020  

Each speaker folder holds a transcript `00XX.txt` and one sub-folder per emotion (Angry, Happy, Neutral, Sad, Surprise). Install the Python dependencies with `pip install -r requirements.txt`.

```bash
# cd 542/
# jupyter notebook emotion_classification.ipynb
```

---

All Rights Reserved Sky Vercauteren November-December 2026
