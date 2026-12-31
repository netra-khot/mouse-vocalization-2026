# Ziya's Progress Journal

## To-Do List (from like June-ish)
- Review signal processing code + refined based on application performance
- How can we visualize the PCA dimensions? is that even possible?
- Look into fixing rigid form of the spectrograms -> created as a result of the 100 timesteps?
    - Look into some type of blur or something?
- Splitting up spectrograms into their specific vocalizations
- Other features to extract: curviness/complexity proxy (idk like stdev?), max amplitude, frequency rage, slope/rate of change
- Could try other optimizers instead of Adam (SGD, AdamW, RMSprop) (is this worth it?)
- Try dropout
- Could probably add best model saving/tracking @ sm pt

## Dec 30, 2026
**Duration: 2 hrs**
- making those slides is actually next level procrastination on synopsys
- made early stopping epoch training loop
- ran early stopping

## Dec 29, 2026
**Duration: 1.5 hrs**
- Started slides for winter break updates

## Dec 28, 2026
**Duration: 1 hr**
- Updated the model performance tracker (added a Val Loss column, filled in the two Dec 27 rows, old rows are not comparable to these)
- Ran both models on the real test set ONCE, no changes after seeing it
    - Tracked the 2,228 DBA test calls w/ the same tracker (2,251 files found, ~23 dropped by the same too few frames rule as training), trimmed 440 (19.7%, median cut 5 frames), 306 jump calls
    - Left out 21 harmonic flip calls (0.9%) to match training, so 2,207 calls scored
    - Dejumped model got 0.408 kHz on all calls (range 0.398 to 0.418), 0.566 on jump calls (0.533 to 0.599)
    - Raw model got 0.962 on all calls, 3.053 on jump calls
    - Held out slice was 0.399 / 0.544 (dejumped) and 0.917 / 2.864 (raw), so nothing was inflated and the ranking holds on test
    - Harmonic flip calls only (21 calls, extra) were 0.700 dejumped vs 5.120 raw, but their dejumped targets are partly wrong so the 0.700 doesn't mean much
    - Caveat, each model is scored against its own target, so the cost of removing jumps check is still needed
- Checked the 13% low to high jumps on the big set (vs 5% on test)
    - Edge ratios look like the other jumps (median 1.62 vs 1.61), only 22 of 138 are 1.8 or above so it's not mostly missed harmonics
    - Session 3241 has 71 of the 138 (30% of its low starting jumps go to high vs 8% in other sessions)
    - Test only has 6 low to high jumps total so 5% is noisy, 8% outside 3241 is within its range
    - Mostly a session and small sample thing, no action needed
- Ideas for later (nothing done yet)
    - Duration as a model input or padding w/ zeros (Dr. Tripp's idea), need to check call lengths in train, val and test first
    - Dr. Tripp wanted something with amplitude, need to search my call notes for what
    - Train a trimmed only model (jumps kept) to separate trimming from dejumping

## Dec 27 (technically 28 because its like 12:25am), 2026
**Duration: 1.5 hrs**
- Built 3 versions of every training trajectory (raw, trimmed, trimmed + dejumped), 20,107 calls resampled to 100 pts
    - Dejumping is the same rule as Netra's (zero steps over 10 kHz, rebuild from the first frame), checked it matches her output
    - Left out the 160 harmonic flip calls (~0.8%) since their dejumped targets aren't clean, should fix this (divide flipped stretches by 2) before the final test run
- PCA comparison w/ 12 components (held out 20%, 3,989 calls, 518 jump calls)
    - Jump calls went 3.128 (raw) to 2.921 (trimmed) to 0.572 kHz (dejumped)
    - Non jump calls 0.630 to 0.423 to 0.412, so trimming alone helps normal calls too
    - Components needed for 95% variance dropped from 7 to 3
- Retrained the model on dejumped targets, same split and settings as a raw run (55 epochs, ~11.6 min each)
    - Dejumped, held out error 0.399 kHz on all calls (PCA only 0.371), 0.544 on jump calls
    - Raw, 0.917 on all calls and 2.864 on jump calls
    - No overfitting, loss curve flattens by ~epoch 35
    - Caveats, each version is scored against its own target (dejumped is simpler by construction), the gain bundles trimming w/ dejumping, and the dejumped model can't produce jumps at all
- Why the new numbers are SO much better than the old tracker rows
    - They're not comparable, the targets, the calls and the jump subset definition all changed
    - Checked if the old "top 10% biggest step" jump subset explains it, it doesn't (raw model gets 3.10 on that subset vs 2.86 on detected jump calls, old rows were 4 to 5)
    - So treating Dec 27 as a new setup and not comparing to the older rows
- Next
    - Run the cost of removing jumps check (score the dejumped model against the trimmed and raw targets)
    - Try 15 to 20 PCA components
    - Fix the harmonic flips and put those calls back in
    - Dejump + resample the 2,228 test calls and evaluate once at the very end

## Dec 25, 2026
**Duration: 1 hr 10 min**
- Jumps on the big set
    - 4,530 jumps in 2,725 calls (13.6%, test was 13.7%)
    - 3,360 usable (both stretches 10+ frames, step over 3 kHz), 163 harmonic flips (4.9%) taken out, 3,197 left
    - Low/default/high table replicates the test set (low to default 80%, default to low 70%, default to default 11%, high to low 52%, high to default 43%)
    - Low to high is 13% here vs 5% on test, no idea why yet
- Stretch levels on the big set
    - BIC says 2 clusters is a big gain (centers ~48 and ~73) and 3+ barely helps
    - Histogram has a sharp bump at 48 and one broad hump from ~60 to 85, so the upper side still isn't clearly its own mode(s)
- Did a massive mode stats cell (levels, sizes, ratios, positions, amplitude, sessions)
    - Mode number (lower level / jump size) still doesn't cluster on whole numbers (37.9% vs 38.9% by chance, 3,197 jumps)
    - Edge ratio (upper/lower right at the jump) has two peaks, ~1.65 and ~1.2 to 1.3, w/ a valley near 1.45
    - Ratio of stretch medians is one broad bump around 1.45
    - Session explains ~25% of the variance in levels (9857, 3245, 3168 have lower levels ~58 to 67 vs ~43 to 53 for most)
- Tested 19 curve shapes for upper level vs lower level (linear to quintic, log, sqrt, power, exp, logistic, piecewise, etc) w/ cross validation
    - They all land w/in ~0.1 kHz of each other (6.26 to 6.34 kHz error) and a flexible model does no better, so the shape doesn't matter
    - Roughly upper = 40 + 0.67 x lower
    - A constant ratio is worse than just guessing the average and a fixed gap is worse than the line
    - ~6 kHz of spread is left no matter what, and it holds up w/ whole sessions held out
- How calls move
    - 94% start in the upper level (median 74), calls w/ no jumps sit in one hump ~67
    - Down jumps happen ~30% thru the call and up jumps ~67%
    - Lower stretches are flatter and longer than upper ones
    - 97.5% of consecutive jumps reverse direction, but calls don't return to the same level (no better than chance)
    - Amplitude dips at the jump (edges ~26% quieter) and is ~1.6x louder right after an up jump
- Compared baselines of calls w/ and w/o jumps
    - No jump calls median 67.6 kHz (SD 7.1), dejumped calls anchored on the first stretch median 76.6 (SD 11.4), anchoring on the highest stretch gets SD 9.2
    - Decision, no separate mode normalization step. Normalizing to the lower mode would put jump calls ~20 kHz away from the 87% of calls w/ no jumps, and dejumping already puts calls on their first (upper) stretch, so just use the dejumped trajectories as targets
    - Possible fixes for later (divide harmonic flips by 2, anchor on the first stretch of 10+ frames) only touch ~2 to 3% of calls so skipping for now
- Cleaned up noise_cleanup (deleted the old label backups), still need to check whether data_prep/leadin_trim is ours before deleting
- Oops pushed the big all_jumps_tracked csvs to Netra's repo by accident, need to untrack them + add to .gitignore
- Tested the trimmer on 99 fresh random training calls (labeled blind, not used for tuning)
    - Caught 23 of 24 click calls (96%), 23 of 25 trims were needed (92%), handled 97% correctly overall
    - Cut 2 of 75 good calls (3%), both small cuts (8 and 3 frames) that don't create jumps
    - Only miss was DBA_9857_1033 (session 9857, high pitched leading bursts, known weak spot)
    - Only ~24 click calls so the ranges are wide (catch rate 80 to 99%), but nothing suggests the earlier 95% was inflated
    - Noticed the tracker draws straight lines through empty noise at the start of some calls, that's a tracker thing and not the trimmer, maybe ask Netra later

## Dec 24, 2026 (merry christmas eve guys!)
**Duration: 3 hrs**
- Reran the low/default/high table w/ other cutoffs (low 56 to 60, high 74 to 84)
    - Share of jumps involving high falls steadily from ~52% to ~14% as the high cutoff goes up, and where high lands depends on the cutoff
    - So "3 levels fit better than 2" was too strong, walking that back. Lower mode ~48 is solid, upper side is an open question (separate high mode vs default just going higher)
    - Also wrong that high to low jumps would be rare, they're about half of the jumps starting high
- 21 of 400 jumps (5%) look like the tracker flipping to the 2nd harmonic (upper ~2x lower)
    - Checked 12 on spectrograms, all had two ridges at once
    - Mostly in sessions 3171, 3172, 3249, 3247
    - Saved list as harmonic_flip_jumps.csv, will leave them out of the mode stats
- Added a rule that both stretches have to be 10+ frames, which dropped 119 jumps
    - 46 end of call blips, 36 in the middle, 37 at the start (median first stretch ~77 kHz)
    - Looked at spectrograms and some of them could be legit, so not totally sure they're tracker glitches
    - 373 usable jumps left after dropping the flips too
- Transition table on the 373, low to default 86%, default to low 70%, default to default 12%
- Decided not to email Dr. Tripp yet since he's on break
- Decided to go for a way bigger sample (all the training calls) since 2228 calls is too small

## Dec 24, 2026 (merry christmas eve guys!)
**Duration: 3 hrs**
- Decided to expand all the training calls (we're not even close to diminishing returns), so the 2228 test call stay untouched for the final check
- Wrote track_new_calls.py (in jump_analysis) and ran the tracker on all 20,265 DBA training files, ~40 min
- Trimmer transfers, it trimmed 3,859 of 20,107 calls (19.2%, median 5 frames) vs 19.7% on the test calls
- Reran the low/default/high table w/ other cutoffs (low 56 to 60, high 74 to 84)
    - Share of jumps involving high falls steadily from ~52% to ~14% as the high cutoff goes up, and where high lands depends on the cutoff
    - So "3 levels fit better than 2" was too strong, walking that back. Lower mode ~48 is solid, upper side is an open question (separate high mode vs default just going higher)
    - Also wrong that high to low jumps would be rare, they're about half of the jumps starting high
- 21 of 400 jumps (5%) look like the tracker flipping to the 2nd harmonic (upper ~2x lower)
    - Checked 12 on spectrograms, all had two ridges at once
    - Mostly in sessions 3171, 3172, 3249, 3247
    - Saved list as harmonic_flip_jumps.csv, will leave them out of the mode stats
- Added a rule that both stretches have to be 10+ frames, which dropped 119 jumps
    - 46 end of call blips, 36 in the middle, 37 at the start (median first stretch ~77 kHz)
    - Looked at spectrograms and some of them could be legit, so not totally sure they're tracker glitches
    - 373 usable jumps left after dropping the flips too
- Transition table on the 373, low to default 86%, default to low 70%, default to default 12%
- Decided not to email Dr. Tripp yet since he's on break
- Decided to go for a way bigger sample (all the training calls) since 2228 calls is too small

## Dec 23, 2026
**Duration: 3 hrs**
- Goal: Remove the leading background cllick that the tracker kept latching on to at the start of calls (the "p-status" problem) so the jump + mode analysis run on cleaner data
- Labelled 50 more calls, so 350 labelled total, 336 usable after dropping the 'unsure' calls (108 were p-status)
    - Also checked by eye that the trim covers the whole click
- Old hand-made rules topped out at ~76% of p calls resolved, and the lower step threshold made wrong trims that cut real call starts or real jumps
    - Started over w/ stats instead of like a hand-made algorithm
- New method: Find the biggest step in thefirst 25 frames, compute features around it, logistic regression decides if the stretch before it is a click
    - Best clues were low start pitch, click far from where the call's own path would put it, big step, flat + quiet first stretch
    - Cross validated on the random 300 (weighted) it caught ~86%of p calls, trimed when needed 91% of the time, handled 95% of calls correctly
        - uhh a little optimistic bc we handpicked the best features + cutoffs based on the labelled 350 set, but it's the best we can do w/o labelling all 2228 calls lol
- Made trimmer.py (reusable) & saved the model as trimmer-mdoel.json
- Ran it on the 2228 calls, trimmed 440 (~20%), median 5 frames, ~1.2% of all frames removed
- Rebuilt the jump detection + de-jumping from scratch
- Reran jumps on the trimmed data
    - Total jumps went 878 -> 519
    - Calls w/ at least one jump went 610 -> 306
    - No call gained a jump (which is what you'd expect from a trimmer)
    - Saved as jump_removed_trimmed.csv
- Started a new mode analysis on the trimmed data (ole mode_normalization.ipynb is all pre-trim calls)
    - Click was distorting a lot, first jumps going up went 379 -> 61 and the 41 kHz spike is all gone!!!
    - Down jumps barely changed (~77 -> ~50 khz), so those were like real
    - Gapped share of up jumps went 62% -> 26% so the 41 kHz exclusion and gap rule aren't needed anymore
    - Later jumps almost always reverse direction (93% after a down jump go up), so calls bounce btwn levels
- Stretch levels havea clear lower bump near 48 kHz, upper side is a broad, BIC slightly prefers 2 clusters over 3
- mode number idea (lower level / jump size) doesn't cluster on whole numbers (34% vs 40% by chance), upper/lower ratio peaks near 1.65
- Lower/default fits ~74% of jumps overall, 86% when the upper level is under 80 kHz but only ~35% when it's 80+
    - Looked at spectrograms of the high ones, mostly clean steps between ridges, one looked like the tracker switching between harmonics (~47, 70, 94 kHz)
    - Down jumps starting at 80+ land all over 46-72 kHz (not at 48), so 3 levels seems to fit better than 2
    - Working picture is low ~48, default ~55-72, high ~80-95, low <-> default is 57% of jumps, high is involved in 35%
    - Depends on my cutoffs (58 and 78 kHz) so need to rerun w/ other cutoffs before telling Dr. Tripp
- Next
    - Rerun the low/default/high table w/ other cutoffs (high at 76, 80, 82)
    - Check if the harmonic-looking jumps (ratio near 2) are the tracker switching
    - Update Dr. Tripp w/ new jump counts (879 -> 519) + the 3 level picture, and say the earlier direction finding was mostly the click
    - Label ~100 fresh random calls as a test set for the trimmer
    - Clean up noise_cleanup folder + fix the commits in the wrong repo

## Dec 22, 2026
**Duration: 1 hr**
- Labelled 300 spectrograms
- Saved to label_sample.csv
- Performed statistical analysis on the 300 labelled spectrograms

## Dec 19, 2026
**Duration: **
help wait i lwk forgot to do my journal entries from 19-21 and im too lazy to redo them so just pretend like i have some really complicated stuff here ok thanks

## Dec 5, 2026
**Duration: 1 hr**
- wrote notes from the 12/4 call
- starting the 'blob detection' software (yes thats a thing)
- to-do: need to manually label 150 specotrograms (great!)

## Dec 3, 2026
**Duration: 3.5 hrs**
- im so exhausted from writing that email i'm going ot go sleep so i dont want to write this update
- literally js read the email i sent on this date that summarizes everythign

## Dec 2, 2026
**Duration: 1 hr**
- Solved mystery of background noise
- Looks like this might be a bigger issue than we thought, b/c most of the calls have it
- When I filtered out the calls I wasn't confident of, over 60% of the calls were filtered (that's bad!)

## Dec 1, 2026
**Duration: 1 hr**
- Looked into the 41 khz mystery, need to talk to Dr. Tripp during Friday call abt it

## Nov 30, 2026
**Duation: 1 hr**
- Looked into different mode levels based on freq discrepancies
    - Made more graphs to support findings
- To do: reply to Dr. Tripp's email w/ updates

## Nov 29, 2026
**Duration: 1 hr**
- Went thru the Thanksgiving call transcript + made notes
- Made histogram of median level of jump free streteches
    - For calls w/ jumps there were tentative bumps near 48, 59, 68, 78 kHz
    - For all calls together it was one broad hill
- Made a histogram of jump sizes (79 jumps)
    - No clear bumps at multiples of 10 kHz
    - Histograms starts at 10 kHz b/c of the detection threshold, which may hide single mode steps (??)
- Compared starting level by direction of the first jump
    - Calls that jump up start around 45 kHz
    - Calls that jump down start around 76 kHz
- Tried a simple classifier on lowest and highest frequney of the first stretch
    - Found that call length confounds those features (long calls look high js from having more time to wander)
    - Using a fixed window instead drops most low calls, since they jump w/i 10 frames
- Looked at the level before and after the first jump (558 calls)
    - Down jumps land near 48 kHz and up jumps land near 70 kHz, so the middle range isn't like consistent
- To-do: Email Dr. Tripp about inconsistent 'stable' landing frequency, talk to Netra about 40 kHz cutoff

## Nov 27, 2026
**Duration: 30 min**
- Clean up repo + gave up prepping for call

## Nov 25, 2026
**Duration: 1 hr**
- something about jump study idk (added this in late)

## Nov 12, 2026
**Duration: 1 hr 30 min**
- i actually lost my mind writing that email why did that take so long
- made histogram with mode number distribution!

## Nov 11, 2026
**Duration: 1 hr 30 min**
- Reviewed call w/ Dr. Tripp & Dr. Scott + made list of deliverables
- Drafted a short project summary email to Dr. Scott, copying Dr. Tripp
- Estimated mode numbers for 113 jumps by dividing the lower pitch by the jump zies
    - Values formed a hump btwn. 1.0 & 1.75 with almost none at 4 or 5
    - Only 23% were near whole numbers, so the estimate is really rough
- Evaluated the trained model on 2.2k test calls
    - Error was 2.3 kHz overall, and 4.5 kHz on the 220 jump calls
    - 12 num pca compression was already 4.8 kHz RMSE on those calls, so most of the jump error is coming from compression
        - NOT muscle model!!!! --> omg wait we need to tell Dr. Tripp
- Found that the jump calls are 10% of the test set but 54% of the worst 100 calls
- Compared trackers on calls with two visible pitch lines
    - Strongest frequency tracker found a jump in about 39% (275 of 711), while following only the lower line found one in under 2% (10 of 591)
        - much of the jump count on these calls comes from the tracker flipping btwn. lines

## Nov 5, 2026
**Duration: 2.5 hrs**
- Looking more into email from & to Dr. Tripp
- Figuring out the mode number thing
- More jump stats 
    - check jump presence on 400 jump study calls
    - and then on the whole dataset
    - ~80% did not have jumps

## Nov 1, 2026
**Duration: 1.5 hrs**
- Fixed venv issue (idk why this keeps happening again)
- Wrote email for Dr. Tripp
    - Mainly js checking around QMCMouse files and the Hakansson paper
    
## Oct 29, 2026
**Duration: 2.5 hrs**
- stats + email (too tired to write summary will add later at sm point)

## Oct 27, 2026
**Duration: 1 hr**
- Figured out project changes and new direction (ok so this took longer than expected lol)
- Compared my stat methods w/ netra
- Setup jump_study.ipynb using netra's jump detection utilities on the raw WAV files, added edge trimming
- Ran on 400 random calls: 299 candidate jumps, 187 after trimming 5 ms at the call start and end (the removed ones were mostly onset artifacts near 41 kHz)
- Direction depends on starting frequency: low starts jump up, high starts jump down
    - Jump size depends on where the call starts, so it isn't a fixed graph in kHz
- Next: need to check calls by eye, and test the landing band vs fixed ratio
    - Specifically need to check the 6 weird jumps landing near 40 kHz
    - Need to send Dr. Tripp an update (hopefully by Thursday at latest... shooting for Wednesday tho!)

## Oct 23, 2026
**Duration: 1 hr**
- Brief statistical analysis of jumps

## Oct 11, 2026
** Duration: 4 hrs**
- Finished reading paper Dr. Tripp sent
- Got the updated top ridge stuff from Netra + build the target using top ridge
- Refit PCA on the top ridge target (12 comps for 95% variance)
- Made respresentation reconstruction spreadsheet (linked on README for easy access)
- Tried a bunch of different nonlinear representations
    - Actually i literally just tried 2 (sequence autoencoder & MLP autoencoder)
- Tried new bottom ridge baseline (10 dims)
- Need to send Dr. Tripp an update email basically saying I dont think its worth it to switch the representations b/c I dont think they're performing that much better

## Oct 7, 2026
** Duration: 1 hr**
- Got numbers needed for Tripp email (in RMSE units instead of whatever it was before)

## Oct 5, 2026
**Duration: 1 hr 15 min**
- Tested wavelets (haar & db4) as PCA replacement
    - Adaptive top 15 haar beat PCA (1.046 vs 1.720 kHz)
    - 7-8 coeff was much worse (2.9 vs 3.8 kHz) so staying with PCA
- Reorganized model.ipynb like a TON
    - Made 3 helper files to condense the code
    - Actually im scared this was a mistake and it'll be too hard to navigate but we'll see lol

## Oct 4, 2026
**Duration: 1 hr**
- Tried adding a lr scheduler

## Oct 3, 2026
**Duration: 3.5 hrs**

- Tried weight decay, confirmed that it was kind of useless
- Tried running the autoregressive version of the model, also had negligible difference
- The bottom-harmonic extraction lwk broke the old PCA pipeline (and the model) so I spent some time revising it
- Refit PCA on the new bottom-ridge data (no pitch-centering), now needs 15 components for 95% variance explained
- **PCA reconstruction RMSE: 1.720 kHz overall, 2.568 kHz jump subset (WAY better than the old 5.452), 0.630 non-jump**
- Built interactive Plotly 3D PCA scatter + reconstruction viewer to make inspection faster

## Oct 2, 2026
**Duration: 2 hrs**

- Did the PCA inverse transformation reconstruction of max-jumps overall
    - I was completely wrong, the jumps aren't being encoded in the PCs
- Tried autoregressive model
    - Didn't rly do much except make it slower so I got rid of it
- Checked + logged how well model is performing in terms of PCA (how well it matches reconstructed spectrograms)
- Saved normal model + autoregressive models as pkls
- Wait im actually dumb i didn't save the autoregressive changes (will rerun tmrw)

## Oct 1, 2026
**Duration: 1 hr**

- Added real spectograms behind the extracted main freq-traj for the clickable 3d visualization
- Plotted principal components as time series
- Exported 3d model as .html final

## Sep 30, 2026
**Duration: 1 hr 45 min**

- Checked cumulative variance explained by pitch-centered vs pitch kept in
    - 4 principal components explains >90% variance w/ pitch kept in
    - 7 principal components explains >90% variance pitch-centered
    - Graphed results for both methods
- Downloaded new scaler w/ pitch
- Downloaded testing + training contours w/ pitch
    - oops didn't need this actually
- Trained the model w/o removing pitch or manually adding pitch + stdev features(updated the model performance tracker spreadsheet)
    - 75 epochs
    - Final test RMSE ~1.7 kHz
- Worked on isolating types of cases where model performs really badly
    - Adding pitch back in solved the flat-spectrogram hallucinations

## Sep 27, 2026
**Duration: 2.5 hrs** but most of it was the model training in the background as I studied for chem

- Rewrote the scaler-fitting code in pca.ipynb (i think i accidentally delted it), refit for 13 components
    - Trained model w/ 13 principal components instead of 10
- Tried lr = 5e-4 for 75 epochs (all results are on model performance spreadsheet)
- Looked into "hallucinations" on flat trajectories (model like coming up with its own oscillations where the signal is actually flat)
- Started sanity checking the mft extractions themselves
    - I think the issue could be here?
- Added STDev as a feature input

## Sep 26, 2026
**Duration: 15 min**

- Fixed name bug in controller

## Sep 24, 2026
**Duration: 1 hr 30 min**

- Added pca vector visualization diagram
    - Interactive!!
    - Can click on point to see the spectrogram
    - Wait the visualization actually looks somewhat promising
- Redownloaded the training pkl files for amplitude feature (took a while)
- Amplitude does not correlate with any of the top three features
- Duration has 0.461 correlation with PC1
    - More a result of how we resampled the spectrograms
    - Longer spectrograms will have more room for freq. to vary
        - Gets compressed, creates greater derivative at every point on curve
    - Shorter spectrograms have less room to vary
        - When it gets compressed it'll have a comparably smaller deriv @ each pt on avg

## Sep 23, 2026
**Duration: 45 min**

- Setup model performance tracker Google Sheet
    - [spreadsheet here](https://docs.google.com/spreadsheets/d/1Aic5kjMXGCXN6PP5f9w_ca8JSVuLZ6t6upZklDULCsI/edit?gid=0#gid=0)

## Sep 22, 2026
**Duration: 1 hr 43 min**

- Found + fixed the cause of the learning plateau
    - PCA vectors were unnormalized, which saturated the model's sigmoid output layer
    - Added a StandardScaler on the PCA vectors before feeding them into the model
- Full-dataset RMSE dropped from ~9 kHz plateau to <2 kHz w/i 25 epochs
    - Not plateauing early anymore, need to test to see at what point it plateaus
- Checked predicted vs. real trajectories after fixing pca vectors normalization
    - Model tracks rise/fall shape & timed relatively well on curved calls
    - Still imposes similar arc on flat calls for some reason?
- Used the datasets premade 90-10 train-test split
    - Exported test_contours.pkl
    - sep_14_contours.pkl -> renamed to train_contours.pkl
- Consolidated prepare_example into prepare_batch (they were like redundant)
- Added evaluate() funciton to track test-set RMSE w/ the train RMSE for each epoch (to check for overfitting)
- Added to-do list! (its like right above this)

## Sep 21, 2026
**Duration: 45 min**

- Think I diagnosed the full-dataset training plateau (~8.9-9.0 kHz RMSE)
    - Ruled out the missing pitch info -> added mean-pitch feature, didn't change anything
    - Ruled out lr -> tried ablations w/ diff lr values (1e-2, 1e-3, 1e-4 -> 1e-3 was best)
    - Ruled out model capacity -> doubled hidden_dim, plateau stayed the same
- Plotted predicted vs. real trajectories, found the model outputs a near-flat line close to the dataset average
    - Basically ignored input entirely
- Checked PCA vectors directly, confirmed that yes they do vary meaningfully across trajectories, so it's not really a data problem
- Likely cause could be PCA vectors are unnormalized, probably saturates the sigmoid output layer
- Next session: normalize the PCA vectors before training the model on them

## Sep 20, 2026
**Duration: 2 hrs 40 min**

- Drafted email resposne to Dr. Tripp on our availability
- Estimated the full-dataset training loop w/ small amount of spectrograms, ~3.7 min/epoch estimated
    - Added batches (most optimal was batch_size = 128), which cut down the training time to ~0.15 min/epoch, ~15x faster
    - Decided GPU isn't needed for now
        - Looked into GPU options anyways b/c we'll likely need it in the future
            - Researched options beyond Google Colab: Lambda Labs, RunPod, Vast.ai
- Ran the first actual full-dataset training lop (~19.5k trajectories, 10 epochs):
    - Noticed the run was wayy slower than the estimate predicted
        - Traced issue to prepare_batch calling PCA's .transform() 1x per traj, instead of 1x per batch
    - Went from 10.2kHz RMSE to 9.0 kHz RMSE
        - **I think the main issue was with removing the pitch from the spectrograms --> need to look more into this**
- Tried running 50 epochs (idk why i even did this lol)
    - yeah the results were bad it went from 10.5 kHz RMSE to 8.89 kHz RMSE
        - for perspective, a respectable loss would be like >1 kHz RMSE, and really good would be > 0.5 kHz RMSE

## Sep 19, 2026
**Time: 6:30pm - 8:00pm**
**Duration: 1.5 hrs**

- Switched from MSE to RMSE loss (oops i was supposed to do this a long time ago lol)
    - 1e-4 works better with RMSE (compared to 1e-2 for MSE) --> RMSE needs lower loss
        - but, it plateued @ 0.96 kHz RMSE
    - 1e-3 produces the best results -> 0.35kHz RMSE
- Switched from Hz units to kHz on loss (easier to conceptualize)
- Fixed some minor bugs with the training loop

## Sep 18, 2026
**Duration: 1 hr**

- Changed the model architecture to take pca_vector as input instead of syllable_id
    - Still using random values for pca vector for training
    - Don't look at the actual loss values, b/c i js used random data to check that the pipeline works
- Started a spreadsheet documenting changes in model performance
    - Need to organize this + make it beautiful and stuff
-  Reloaded the PCA model (kernel had restarted, re-ran the fast resample + fit steps from the saved trajectory pickle) 
    - Saved it + a few sample trajectories so model.ipynb can use them without re-running the full extraction
- Ran the first real training loop: pca_vector projected from an actual trajectory, target = that same real (uncentered) trajectory
    - Loss dropped 194M -> ~101.6K over 300 epochs, steep early then a slower tail, still trending down at the end
    - Higher final loss than the synthetic runs, makes sense since a real trajectory is noisier/more complex than a clean synthetic ramp
- Next: plot predicted vs. real trajectory directly to check the model's actually tracking the real shape, and not just minimizing the loss number

## Sep 14, 2026
**Duration: 1 hr**

- Took few week hiatus for school starting + SAT prep
- Downloaded the data on my side
    - Used flag_mfg_dataset() to flag problem files
    - Decided to use the pkl export function instead of the normal one b/c parsing thru. the pkl will be faster than a big csv sheet
        - Fixed bug in pkl export function w/ directory path existing (added mkdir line)
        - Also we can more easily move the pkl between us the repo
    - Resampled files to 100 time steps
- Deleted the EDA notebooks from earlier this summer (hopefully that's ok, otherwise you can revert this commit)
- Did PCA analysis on entire dataset
- Added pkl folder where we can add our pkl files as the signal processing code is upated

## Aug 25, 2026
**Duration: 1 hr**

- Made notes from the 8/10 call transcript (on Google Drive)
    - Looked into PCA (principal component analysis) that Dr. Tripp was talking about
- Wasn't able to access the data folder for some reason
    - Fixed issue with path in my config.py file
- Fixed issue with pandas import in the data utils.py
- Made pca.ipynb and started exploring some stuff
    - Used your export_mft() on 50 files, only 38 succeeded (look into this?)
    - Resampled traj to 100 pts to make them comparale for pca
    - Ran pca on raw trajectories: PC1 alone explained ~96% of variance, which was like really suspiciously good
    - Checked if PC1 was just tracking overall pitch level and it was
        - There was a near perfect linear relationship between mean-freq and pc1 score
    - Re-ran PCA after centering each traj (removing its own mean pitch first)
        - Much more reasonable spread: 3 components to reach ~91%, 4-5 to reach ~95%
        - Confirms shape variation is meaningfully more complex than just pitch level alone
- Updated settings.json

## Jul 30, 2026
**Duration: 53 min**

- Built a real training loop (Adam optimizer, started w/ 200 epochs) for the LSTM controller
    - Tested against a synthetic but still kind of plasible mft
- Plotted losses over time
- Ablations on learning rate:
    - `lr=1e-6`: Loss barely moved over 200 epochs (617 million &rarr; 592 million)
        - Model wasn't really learning despite all the gradients flowing correctly
    - `lr=1e-2`: Loss dropped cleanly (897 million &rarr; 231 thousand)
        - Fast improvement early then a more smooth convergence I think
    - `lr=1e-2` & increased epochs to 300: Loss drops from 729 million &rarr; 19.6 thousand
- Validated the trained model directly (not just the loss)
    - Predicted f0 range (30,338-59612 Hz) is close to the data's range (30,000-60,000 Hz)
    - Tracking the beta value for the glottal/tracheal diameter ratio (could be problematic in the future)
- First full confirmation that the entire pipeline can actually learn a target end to end
- Still using synthetic data for now
- use RMSE for error instead of MSE

## Jul 29, 2026
**Duration: 2 hrs 3 min**

- Chained the LSTM controller w/ the ported Hakansson's model
    - Found some bugs in the controller + fixed those
    - Very surprised that this worked lol
    - Confirmed that the tensor shapes are all correct
    - Checked the gradients reach every LSTM parameter -> no broken links in the computation graph
    - Had an issue with giving the a synthetic but like plausible dummy mft at the beginning
- Added utils.py with plot_activations and plot_activations_multi to visualize the 4 muscle activation curves
    - They look like flat lines right now, that's b/c the model is untrained
- Next steps once we have data labelled w/ syllable types: build the real training loop (optimizer + epochs)
    - Could try doing this against like synthetic but learnable data to confirm loss actually decreases to some extent

## Jul 28, 2026
**Duration: 2 hrs 19 min**

- Added the ported Hakannson et al. model files from the QMC_mouseUSV repo
- Spent way too long figuring out why my torch and librosa wasn't installing in this repo
    - Troubleshooted my Python Interpreter not pointing to what was in my .venv
    - Then also created a new environment for the kernels to be run in
    - why did this take me so freaking long omg.
- Made early draft of LSTM controller
    - Kind of ball parked some of the numbers b/c I'm not yet sure on how we're doing the input
        - **Remember to update the num_syllables** &rarr; set to 6 rn
        - **Remember to update seq_len** &rarr; set to 100 rn


## Jul 20-27, 2026
**Duration: ~3 hrs**, unsure b/c it wasn't on VSCode (no WakaTime tracking)

- Updating this late b/c I forgot :(
- Did some research into what building the model will entail
    - LSTM vs GRU deliberation
- Did more research into Nengo
    - Found these useful slides: https://www.cs.put.poznan.pl/ibladek/students/mpsip/nengo_intro.pdf 
        - References Dr. Chris Eliasmith's (from Waterloo) book
- Went through the backpropogation lecture slides Dr. Tripp sent
    - Was honestly pretty technical, needed to do further research to understand the slides
    - Really confused on the math but hopefully we don't need to know that
- Made a beautiful pipeline flowchart! will upload on our Google Drive when I remember
- Still need to understand what 'freezing' means
- Made notes on backpropogation steps (they're in my notebook, will put pic on Google Drive)
    - May have issues with the sqrt() part of the model
        - I think we'd need to limit what the controller can output to not completely break the physics
    - Confirmed that the Hakansson's model is differentiable
        - Means that it can be backpropogated through

## Jul 20, 2026
**Duration: 1h 45m**

- Ported 3 more files
    - airflow, USVfreq, jet_speed
- made two separate functions for jet_speed
    - source code had like completely separate logic depending on if it was pressure or airflow based
- replaced redundant code w/ function calls
- fixed bug relating to elementwise ops vs matrix ops
    - I did edit the Hakanssons MATLAB code for this but nothing that would change the actual values

## Jul 19, 2026
**Duration: 1h 45m**

- Oopsies I have not updated this in a while
- Ported 3 files in the QMC_mouseUSV repo
    - subglottal_pressure, glottal_area, and impingement_length
- Installed Octave to run the MATLAB files
    - Took me a while to figure out how to use + navigate this
- Organized the repo w/ folders
    - Turned the pytorch folder into an importable package
- Took notes on the purpose + processes of each the three ported files on google docs
- Verified all the ported files against their MATLAB counterparts

## Jul 1, 2026
**Duration: 1h**

- Worked with the forked QMC_ratUSV repo
- Trying to go from MATLAB -> PyTorch
    - Started off with the subglottal_pressure.m file
    - I think I now have a decent enough grasp of the math going on to move forward
        - Made notes on a Google Doc
        - In short, they're using linear interpolation to calculate the subglottal pressure from the RM_activity
- Ran into an issue: all of the physiological constants are for rats, not mice!!
    - Identified six variables which we'd need to find the values for in terms of mice
        - pressure_max, area_cart_max, area_memb_max, length_max, length_min, tracheal_area
        - (also have these on Google Doc w/ better description + notes)
    - I think I found the values for mice for three of these? -> Most were in the Mahrt et al. 2016 paper
        - Still need to triple check this, b/c these values are really important for the model
    - Not sure where I'm going to find the other values
        - Will email Dr. Tripp by tmrw if it looks like a dead end

## June 29, 2026
**Duration: 3 h**

- More breakdown of contents in Dryad dataset
    - USV recordings: 65
    - Pleth files: 44
    - Opto files: 3
    - EMG files: 4
    - Other: 1
- Organized repo w/ folders for each model
- Added utils.py
    - Added get_spectrogram -> Use to return the stats (times, freqs, magnitudes) needed to create spectrgram
    - Added get_main_freq_traj
- Tested the get_main_freq_traj() method in model.ipynb (in freq-to-usv model)
    - Next step: need to improve function
        - If there's no sound in a certain area of the spectrogram, it should be balnk on the main-freq traj graph
            - Currently, I think it's hallucinating a pattern when there's really just no vocalization in the clip

## June 27, 2026
**Duration: 1 h**

- Downloaded the dryad dataset
    - Added it to this folder (+ sent ZIP to netra)
    - Replaced old dryad files (the ones I got from the API) which fixed some of the issues I had opening them
- Opened up some of the Dryad files
    - Made some metadata (file type splits)
    - Found out there's no syllable annotations

## June 22, 2026
**Time:** 4:30pm-5:30pm

**Duration: 1 h**

- Verified that we're working with the audio files (not LFS pointers)
- Played around with more EDA stuff
    - Generated random training data file's spectrogram & waveform
        - Load w/ librosa & plots an STFT spectrogram
    - Analyzed data @ TRAIN_PATH to write eda_train_inventory.csv w/ path, size_bytes, duration, and sr
    - Analyzed CSV w/ stats for size_bytes, duration, sr
    - Plotted duration & sr histograms w/ seaborn & matplotlib
    - Generated 4x4 grid of random usv's spectrograms

## June 18, 2026
**Time:** 2:00pm–4:45pm

**Duration: 2h 45m**
 
- Set up Git/GitHub workflow (cloning, gitignore, branches, tried working w/ LFS for large files)
- Resolved dataset access by pulling real audio from BiWaveGAN GitLab repo via Git LFS
- Set up local config file system so each collaborator can use their own data path without pushing it to GitHub
- Began EDA: confirmed sample rate (250kHz) and call duration (~40ms) on a single file
- Computed dataset-wide call duration distribution
- Checked RMS energy across files to screen for bad detections
- Confirmed train/test split is 90/10 and well-stratified by strain
- Identified strain imbalance (DBA: 20,265 train files vs. C57: 8,064 train files)
- Decided to filter dataset to DBA only for training + testing